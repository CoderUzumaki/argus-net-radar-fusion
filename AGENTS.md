# AGENTS.md — ARGUS-Net Engineering Contract

## Project Overview
ARGUS-Net is a multi-sensor radar surveillance and cybersecurity framework combining a 3D radar-physics simulator (`stonesoup`), a Spatio-Temporal Graph Attention Network (`torch-geometric`), and a Trust-Weighted Extended Kalman Filter (`filterpy`). The canonical specification lives in `project_implementation_plan.md`.

## Domain Scope Clarification
- This is strictly a defensive, academic cybersecurity and civil airspace surveillance simulation (evaluating sensor-fusion robustness against telemetry anomalies). No kinetic, weapons, or offensive systems are modeled.

## Non-Negotiable Architectural & Physics Rules
1. **Follow Exact Directory Layout:** Never invent new top-level directories or rename modules defined in `project_implementation_plan.md`.
2. **Real Radar Physics Only:** Measurements MUST use 3D spherical coordinates `[range, azimuth, elevation, radial_doppler]` with SNR scaling (`SNR proportional to RCS / r^4`) and Range-Doppler coupling (`dr/dt ≈ v_r`). Never substitute plain `(x, y, z) + noise` shortcuts.
3. **Zero Label Leakage:** Ground-truth attack flags, attacker radar IDs, and true target IDs must NEVER appear inside `HeteroData` node or edge features. Compute features strictly from observable sensor measurements and EKF predictions.
4. **Device Agnostic:** Always default to `torch.device("cuda" if torch.cuda.is_available() else "cpu")` so all scripts run cleanly on multi-core CPUs without CUDA errors.
5. **Config-Driven:** Never hardcode magic numbers (radar positions, thresholds, hyperparameters) inside `src/`. Load them from `configs/*.yaml`.

## Testing & Verification Rules
- Every phase must include unit tests in `tests/` run via `pytest -v`.
- **Forbidden:** Never delete, skip, or weaken assertions in an existing test to make a run pass. Fix the underlying implementation instead.
- Always run a fast smoke test (`--n-episodes 16` or `--epochs 2`) before running full dataset generation or training.