# ARGUS-Net Build Tracker
- [x] Phase 1: Simulator & Unprotected EKF (`pytest tests/test_radar_physics.py -v`)
  - `python -m src.simulator.episode_runner` measured **4.48 m 3D position RMSE** on the default clean episode (seed 0). All five aircraft retained a confirmed track across all 60 scans at 1 s intervals, with no extra confirmed tracks.
  - The RMSE includes the first scan and uses a single aircraft-to-track assignment for the whole episode. A smoke run over seeds 0–15 yielded 2.92–5.95 m RMSE.
  - All 22 tests pass, including the original 16 physics and motion cases.
- [ ] Phase 2: Attack Suite & Dataset (`1,200 episodes in data/raw_episodes/`)
- [ ] Phase 3: Graph Builder & ST-GAT (`Val Macro-F1 > 0.94, Trust AUROC > 0.96`)
- [ ] Phase 4: Trust-Weighted EKF & Baselines (`results/benchmark_summary.csv`)
- [ ] Phase 5: 300-DPI Figures & Streamlit Dashboard (`results/figures/` + `dashboard/app.py`)
