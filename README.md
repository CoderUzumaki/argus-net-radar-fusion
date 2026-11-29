# ARGUS-Net

ARGUS-Net is an academic simulation for civil airspace surveillance and defensive multi-sensor fusion cybersecurity. It evaluates how well six radars can track aircraft when some telemetry becomes unreliable. On 150 held-out anomaly episodes, ST-GAT Trust Fusion reduced mean anomaly-window OSPA from **220.57 m to 11.40 m** and the false track rate from **31.35% to 0.40%**. Its matched position RMSE rose from **5.89 m to 115.43 m**. The metrics measure different aspects of tracking quality.

![Mean OSPA across the held-out anomaly episodes, with scans 16–45 shaded](results/figures/fig4_ospa_over_time.png)

## How an episode runs

1. **Observe.** Stone Soup motion models generate three to five civil aircraft in a 100 × 100 × 15 km sector. Four fixed and two moving stations report range, azimuth, elevation and radial Doppler once per second for 60 scans. The observation model uses line-of-sight relative velocity, Swerling-I radar cross sections, fourth-power range attenuation, measurement variance and clutter.
2. **Build a scan graph.** Radar and detection nodes carry observable measurements and causal EKF diagnostics. Edges connect stations to their reports, nearby reports from different stations, and kinematically compatible reports across scans. Scenario labels, station trust labels and aircraft identities stay outside graph features.
3. **Estimate trust.** Heterogeneous GATv2 layers encode spatial relations. A GRU reads a five-scan window and predicts a scenario distribution, one trust score per station and one per current report. Online inference pads startup history with the first scan.
4. **Fuse and evaluate.** A centralized FilterPy EKF predicts before each scan, associates spherical reports, then updates with report-specific covariance `R / (τ² + 0.001)`. Trust also controls track confirmation and maintenance. The next scan uses this filter’s own diagnostics. All benchmark methods share the four-channel gate and likelihood-based assignment. Reference trajectories are used for evaluation.

Radar geometry, noise and filter settings live in [sim_scenario.yaml](configs/sim_scenario.yaml). The four scenarios and evaluation interval are defined in [attacks.yaml](configs/attacks.yaml). Graph settings, model dimensions, training, splits and comparison settings are in [train_stgat.yaml](configs/train_stgat.yaml).

## Install

Use Python 3.11 or newer. The verified Windows CPU environment used Python 3.13.5. Run these PowerShell commands from the repository root. The project selects CUDA when available and otherwise uses CPU.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

On Linux or macOS use `python3 -m venv .venv` and replace `.venv\Scripts\` with `.venv/bin/` in the commands. The archive and trained weights are generated locally and excluded from Git. With the 1,200 archives, trained checkpoint and benchmark CSVs already present, start at Phase 5.

## Reproduce the five phases

**1. Verify the simulator and clean tracking.** The episode runner prints the default clean-episode tracking result.

```powershell
.venv\Scripts\python -m pytest tests/test_radar_physics.py -v
.venv\Scripts\python -m src.simulator.episode_runner
```

**2. Generate the archive.** Use a separate destination for the balanced 16-episode smoke run. The full run writes 300 episodes per class under `data/raw_episodes/`.

```powershell
.venv\Scripts\python -m pytest tests/test_attacks.py -v
.venv\Scripts\python scripts/01_generate_dataset.py --n-episodes 16 --out-dir data/raw_episodes/smoke
.venv\Scripts\python scripts/01_generate_dataset.py --n-episodes 1200
```

**3. Train ST-GAT.** The split is stratified by episode and seeded, with 800 training, 200 validation and 200 test episodes. The split function determines membership for training, benchmarking and publication. The lowest validation loss selects the checkpoint. The two-epoch smoke run writes its own checkpoint directory.

```powershell
.venv\Scripts\python -m pytest tests/test_graph_and_model.py -v
.venv\Scripts\python scripts/02_train_models.py --epochs 2 --max-episodes 40 --checkpoint-dir data/checkpoints/smoke
.venv\Scripts\python scripts/02_train_models.py
```

**4. Benchmark closed-loop tracking.** The script trains or reloads the single-radar CNN and static GAT using training episodes, evaluates all five methods on the same reports and produces CSV and LaTeX tables in `results/`. The shorter run uses a separate results directory.

```powershell
.venv\Scripts\python -m pytest tests/test_trust_fusion.py -v
.venv\Scripts\python scripts/03_run_benchmarks.py --max-test-episodes 20 --out-dir results/smoke
.venv\Scripts\python scripts/03_run_benchmarks.py
```

**5. Export the figures and explore a replay.** The export reads `data/checkpoints/stgat_best.pt`, the held-out archive and both benchmark CSVs. The dashboard loads the checkpoint once and caches each scenario/severity replay. Scrubbing a scan or switching trackers reuses the computed tracks, scores and probabilities.

```powershell
.venv\Scripts\python -m src.evaluation.plot_paper_figs
.venv\Scripts\python -m pytest tests/ -v
.venv\Scripts\streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit. Select a scenario, severity, tracker and scan. The airspace view shows accumulated confirmed tracks, current detections and station positions in kilometres. The graph shows predicted station and report trust. OSPA follows the selected tracker while both modes display the same ST-GAT telemetry. Nominal runs read archived reports. Other severities use the benchmark’s paired simulation with the same episode seed. Normal controls have no severity variation.

## Held-out benchmark

The test partition contains 50 episodes of each class. OSPA, position and velocity RMSE, and FTR below cover scans 16–45 in the 150 anomaly episodes (4,500 scans). OSPA uses order 2 and a 500 m cutoff and penalizes missed and extra tracks. Matched RMSE uses uncapped one-to-one errors. FTR is the fraction of confirmed track-scans without a distinct reference aircraft within 500 m. Scenario Macro-F1 includes Normal controls. Trust AP and anomaly AP use honest and anomalous observations as the positive class, respectively, pooling station and report scores across the evaluation windows. Mean detection delay covers detected episodes only.

| Method | OSPA (m) | Position RMSE (m) | Velocity RMSE (m/s) | FTR (%) | Macro-F1 | Trust AP | Anomaly AP | Detected (%) | Delay (scans) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unprotected EKF | 220.57 | 5.89 | 2.45 | 31.35 | — | 0.87485 | 0.12515 | — | — |
| Geometric Consensus | 180.40 | 4006.63 | 24.41 | 7.56 | — | 0.91607 | 0.13842 | — | — |
| Single-Radar 1D-CNN | 182.12 | 5.46 | 1.85 | 27.71 | 0.1301 | 0.90751 | 0.14562 | 34 | 6.59 |
| Static GAT | 45.56 | 2799.78 | 12.05 | 1.83 | 0.8321 | 0.99351 | 0.71427 | 100 | 1.39 |
| ST-GAT Trust Fusion | 11.40 | 115.43 | 6.62 | 0.40 | 0.9711 | 0.99965 | 0.99055 | 100 | 1.15 |

ST-GAT suppressed confirmed phantom tracks in 50/50 GhostInjection episodes. Its paired OSPA reductions were 68.02% at 0.25×, 90.10% at 0.50× and 94.83% at 1.00× severity. The CSVs also contain trust ranking metrics, full-episode OSPA and suppression rates. [Nominal results](results/benchmark_summary.csv) · [Severity sweep](results/severity_sweep.csv) · [LaTeX table](results/benchmark_table.tex)

## Reading the figures

Each figure has a 300-DPI PNG and a vector PDF at IEEE double-column width. The first three use the first NodeCollusion episode in the deterministic held-out order, `episode_01051.npz` in the verified archive.

| Figure | Interpretation |
| --- | --- |
| [1 · Trajectory comparison](results/figures/fig1_trajectory_comparison.pdf) | Dashed reference trajectories and solid confirmed-track histories on shared 3D axes. Gaps indicate missing confirmed estimates. |
| [2 · Station trust](results/figures/fig2_trust_timeline.pdf) | The mobile SW and NE stations drop below 0.00001 at scan 16 and recover above 0.9999 at scan 46. The raw predictions also show startup uncertainty on the first clean scan. Shading marks the anomaly interval. |
| [3 · Graph explanation](results/figures/fig3_gnn_attention.pdf) | Squares represent stations and circles their reports at scan 30. Color encodes predicted trust. Each report has one observing station, so its incoming observation coefficient is one. The second panel shows final-layer, head-averaged coefficients for cross-station association edges grouped by source station. Low trust can coexist with substantial attention. |
| [4 · Temporal OSPA](results/figures/fig4_ospa_over_time.pdf) | Each point is a mean over all 150 held-out anomaly episodes, aligned by scan. ST-GAT starts at the OSPA cutoff while its confirmation window fills. |
| [5 · Benchmark and severity](results/figures/fig5_benchmark_and_severity.pdf) | The nominal panel uses metres on the left axis and false track percentage on the right. The second panel compares the three measured severity levels for all five methods. |

The [engineering plan](project_implementation_plan.md) describes the design. The [build tracker](PROGRESS.md) records phase-level verification.
