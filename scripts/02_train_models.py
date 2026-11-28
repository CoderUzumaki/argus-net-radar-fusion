"""Train ST-GAT on archived civil-radar episodes."""

import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch
from torch.utils.data import DataLoader, Sampler, Subset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attacks.base_attack import EpisodeClass
from src.graph.dataset import GraphWindowDataset, collate_windows, split_episodes
from src.graph.graph_builder import load_train_config
from src.models.losses import STGATLoss
from src.models.st_gat import STGAT


class _TrainingOrder(Sampler[int]):
    """Shuffle episodes and short blocks while reusing graphs from overlapping windows."""

    def __init__(self, window_bounds, seed, block_size, group_size):
        self.window_bounds = window_bounds
        self.rng = np.random.default_rng(seed)
        self.block_size = block_size
        self.group_size = group_size

    def __len__(self):
        return self.window_bounds[-1]

    def __iter__(self):
        indices = self.rng.permutation(len(self.window_bounds) - 1)
        for group in range(0, len(indices), self.group_size):
            blocks = []
            for index in indices[group:group + self.group_size]:
                first, stop = self.window_bounds[index:index + 2]
                blocks.extend(range(i, min(i + self.block_size, stop)) for i in range(first, stop, self.block_size))
            for block in self.rng.permutation(len(blocks)):
                yield from blocks[block]


def _train_epoch(model, loader, objective, optimizer, device, gradient_clip, *, description):
    model.train()
    total_loss = 0.0
    with tqdm(loader, desc=description, unit="batch", mininterval=1.0, miniters=1, leave=False) as batches:
        for batch, labels in batches:
            batch, labels = batch.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(batch), labels, batch.detection_pairs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            batch_loss = loss.item()
            total_loss += batch_loss * labels.episode_class.numel()
            batches.set_postfix(loss=f"{batch_loss:.4f}", refresh=False)
    return total_loss / len(loader.dataset)


@torch.inference_mode()
def _validate(model, loader, objective, device):
    model.eval()
    totals = torch.zeros(4, device=device)
    norms = torch.zeros_like(totals)
    classes, predictions, trust, trust_predictions = [], [], [], []
    for batch, labels in loader:
        batch, labels = batch.to(device), labels.to(device)
        output = model(batch)
        losses, counts = objective.statistics(output, labels, batch.detection_pairs)
        totals += losses
        norms += counts
        active = labels.in_evaluation_window
        classes.append(labels.episode_class[active].cpu())
        predictions.append(output.attack_logits[active].argmax(dim=-1).cpu())
        trust.append(torch.cat((labels.detection_trust, labels.radar_trust)).cpu())
        trust_predictions.append(torch.cat((output.detection_trust, output.radar_trust)).cpu())
    classes = torch.cat(classes).numpy()
    macro_f1 = f1_score(classes, torch.cat(predictions).numpy(), average="macro",
                        labels=list(EpisodeClass), zero_division=0) if len(classes) else float("nan")
    target_trust = torch.cat(trust).numpy()
    auroc = (roc_auc_score(target_trust, torch.cat(trust_predictions).numpy())
             if len(np.unique(target_trust)) == 2 else float("nan"))
    return objective.reduce(totals, norms).item(), macro_f1, auroc


def _save_checkpoint(path, model, optimizer, config, epoch, loss, macro_f1, auroc):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                    "config": config, "epoch": epoch, "val_loss": float(loss), "val_macro_f1": float(macro_f1),
                    "val_trust_auroc": float(auroc)}, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    config = load_train_config()
    settings = config["training"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw_episodes"))
    parser.add_argument("--epochs", type=int, default=settings["epochs"])
    parser.add_argument("--batch-size", type=int, default=settings["batch_size"])
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("data/checkpoints"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    try:
        split = split_episodes(args.data_dir, config["dataset"], args.max_episodes)
    except ValueError as error:
        parser.error(str(error))
    train_episodes, val_episodes = split["train"], split["val"]
    window_size = config["model"]["temporal_window"]
    if not all(any(episode.scan_count >= window_size for episode in group) for group in (train_episodes, val_episodes)):
        parser.error("The archive subset must supply at least one complete window for both train and validation")
    print(f"Prebuilding scan graphs | train episodes={len(train_episodes)}, val episodes={len(val_episodes)}", flush=True)
    dataset = GraphWindowDataset(train_episodes + val_episodes, config=config)
    train_bounds = dataset.window_bounds[:len(train_episodes) + 1]
    train_end = train_bounds[-1]
    train = Subset(dataset, range(train_end))
    val = Subset(dataset, range(train_end, len(dataset)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(settings["cpu_threads"])
    seed = config["dataset"]["seed"]
    torch.manual_seed(seed)
    sampler = _TrainingOrder(train_bounds, seed, settings["window_block_size"], settings["episode_group_size"])
    train_loader = DataLoader(train, batch_size=args.batch_size, sampler=sampler, collate_fn=collate_windows)
    val_loader = DataLoader(val, batch_size=args.batch_size, collate_fn=collate_windows)
    model = STGAT(config["model"]).to(device)
    objective = STGATLoss(config["loss"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint_dir / "stgat_best.pt"
    counts = ", ".join(f"{name}={len(episodes)}" for name, episodes in split.items())
    print(f"Training ST-GAT on {device} | episodes {counts} | windows train={len(train)}, val={len(val)}", flush=True)

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = _train_epoch(model, train_loader, objective, optimizer, device, settings["gradient_clip"],
                                  description=f"Epoch {epoch}/{args.epochs}")
        val_loss, macro_f1, auroc = _validate(model, val_loader, objective, device)
        if not np.isfinite(val_loss):
            raise FloatingPointError("Non-finite validation loss")
        print(f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
              f"Attack Macro-F1 {macro_f1:.4f} | Trust AUROC {auroc:.4f}", flush=True)
        if val_loss < best:
            _save_checkpoint(checkpoint, model, optimizer, config, epoch, val_loss, macro_f1, auroc)
            best = val_loss
            print(f"Saved {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
