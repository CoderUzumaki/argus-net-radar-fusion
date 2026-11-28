# Coordinated Attack Detection and Mitigation Framework for Multi-Sensor Radar Systems Using Graph Neural Networks and Trust-Aware Sensor Fusion

**Document Type:** Comprehensive Research & Engineering Implementation Plan

**Target Application:** Academic Airspace Surveillance & Multi-Sensor Fusion Cybersecurity Networks

**Domain Scope:** Defensive, academic sensor-fusion cybersecurity simulation evaluating multi-radar tracking robustness against coordinated telemetry spoofing in a civil/cooperative airspace surveillance context (no kinetic, weapons, or offensive systems are modeled).

## 1. Executive Overview & Architectural Rationale

### 1.1 Research Positioning

Existing radar anti-deception methods rely heavily on single-sensor signal processing (e.g., 2D Range-Doppler CNNs) or static optimization rules that struggle to scale across dynamic, networked multi-radar surveillance topologies. Single-sensor classifiers cannot detect **coordinated multi-radar deception**—such as synchronized Digital Radio Frequency Memory (DRFM) ghost injections or colluding compromised radar nodes—because individual sensors lack cross-spatial and cross-kinematic consensus.

To address every component of the research title with both engineering rigor and practical tractability, this framework operates at the **Radar-Physics Measurement & Track Level** and connects four tightly coupled stages:

1. **Physics-Grounded Multi-Radar Simulation:** Models spherical radar measurements ($r, \theta, \phi, v_r$), fourth-power Signal-to-Noise Ratio ($\text{SNR}$) attenuation, Radar Cross-Section ($\text{RCS}$) constraints, and Range-Doppler kinematic coupling without the prohibitive overhead of raw radio-frequency IQ waveform synthesis.

2. **Dynamic Heterogeneous Graph Representation:** Models spatially distributed radar stations and their local target detections as a time-varying heterogeneous graph $\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t)$, capturing geometric, Doppler, and temporal consistency across overlapping fields of view.

3. **Spatio-Temporal Graph Attention Network (ST-GAT):** Combines Heterogeneous `GATv2Conv` layers with a temporal `GRU` to classify coordinated attack modes and assign continuous, fine-grained **trust scores** $\hat{\tau}_{i,k}(t) \in [0, 1]$ to individual radar-target reports rather than binary node removal.

4. **Trust-Aware Sensor Fusion (TW-EKF):** Dynamically modulates measurement noise covariance matrices ($R_{i,k}^{\text{eff}}$) inside a centralized Extended Kalman Filter (EKF) and enforces trust-weighted track initiation, mathematically neutralizing ghost targets and range-gate pull-offs in real time.

## 2. Technology Stack & Environment Setup

The software stack is optimized for fast local execution on multi-core CPUs while scaling seamlessly to GPU acceleration (e.g., CUDA on local workstations or Google Colab/Kaggle) for model training.

| Layer                       | Tool / Library                                 | Version                  | Role in Framework                                                                                                           |
| :-------------------------- | :--------------------------------------------- | :----------------------- | :-------------------------------------------------------------------------------------------------------------------------- |
| **Core Runtime**            | Python                                         | `3.11+`                  | Primary implementation language; isolated via `conda` or `uv`                                                               |
| **Radar & Tracking Engine** | `stonesoup` (UK DSTL)                          | `1.9.1`                  | 3D radar sensor physics, Swerling-1 RCS modeling, EKF predictors/updaters, and OSPA metrics                                 |
| **Numerical Computing**     | `numpy`, `scipy`                               | `2.x`, `1.14+`           | Vectorized spherical-Cartesian transforms, Hungarian assignment, and Monte Carlo generation                                 |
| **Graph Deep Learning**     | `torch`, `torch-geometric`                     | `2.10+`, `2.8.1`         | Heterogeneous `GATv2Conv` layers, temporal `GRU`, and `AttentionExplainer` interpretability                                 |
| **Baseline Tracking**       | `filterpy`                                     | `1.4.5`                  | Lightweight custom Trust-Weighted Extended Kalman Filter (TW-EKF) and baseline trackers                                     |
| **Experiment Configs**      | `pyyaml`, `pydantic`                           | `6.0+`, `2.x`            | Reproducible YAML configurations for radar layouts, attack severities, and hyperparameters                                  |
| **Visuals & Live Demo**     | `streamlit`, `plotly`, `matplotlib`, `seaborn` | `1.40+`, `5.24+`, `3.9+` | Publication-grade static IEEE figures ($300\text{ DPI}$) and interactive airspace surveillance & trust-monitoring dashboard |

### Environment Setup Commands

```bash
conda create -n radar-gnn python=3.11 -y && conda activate radar-gnn
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)  # or cu126/cu128 for GPU
pip install torch-geometric==2.8.1 stonesoup==1.9.1 filterpy==1.4.5
pip install numpy scipy scikit-learn pyyaml pydantic tqdm matplotlib seaborn plotly streamlit
```

## 3. Complete Project Folder Structure

```text
multi-radar-gnn-defense/
├── configs/
│   ├── sim_scenario.yaml          # Airspace bounds, 6-8 radar coordinates, FOV, SNR thresholds
│   ├── attacks.yaml               # Parameters for Ghost Injection, Sync-RGPO, and Node Collusion
│   └── train_stgat.yaml           # GNN hidden dims, attention heads, GRU window, loss weights
├── data/
│   ├── raw_episodes/              # Generated .npz Monte Carlo simulation episodes
│   ├── processed_graphs/          # Cached PyG HeteroData sequences (.pt)
│   └── checkpoints/               # Best trained ST-GAT & baseline model weights
├── src/
│   ├── __init__.py
│   ├── simulator/
│   │   ├── airspace.py            # 3D aircraft trajectory generators (constant velocity, coordinated turn, multi-aircraft)
│   │   ├── radar_network.py       # Stone Soup 3D Radar sensors, Swerling RCS, SNR & clutter model
│   │   └── episode_runner.py      # Runs 60-scan episodes and logs clean ground truth + local detections
│   ├── attacks/
│   │   ├── base_attack.py         # Abstract attack interface
│   │   ├── ghost_injection.py     # Coordinated external DRFM ghost target projection
│   │   ├── sync_rgpo.py           # Synchronized Range-Gate & Velocity Pull-Off (RGPO/VGPO)
│   │   └── node_collusion.py      # Byzantine radar collusion & honest-node framing
│   ├── graph/
│   │   ├── feature_extractor.py   # Computes spherical->Cartesian, Range-Doppler residual, EKF innovation
│   │   ├── graph_builder.py       # Converts each scan into PyG HeteroData (radar & detection nodes)
│   │   └── dataset.py             # Sliding-window PyTorch Dataset returning [G_{t-W+1}, ..., G_t]
│   ├── models/
│   │   ├── st_gat.py              # HeteroGATv2 + Temporal GRU + Dual Heads (Attack Class + Trust Score)
│   │   ├── losses.py              # Multi-task loss: CrossEntropy + Trust BCE/MSE + Temporal Smoothness
│   │   └── explainer.py           # Extracts GATv2 attention weights & node saliency for visualization
│   ├── fusion/
│   │   ├── associator.py          # Mahalanobis gating + Hungarian (Linear Sum Assignment) association
│   │   ├── trust_ekf.py           # Trust-Weighted EKF: scales measurement noise R_eff = R / (tau^gamma + eps)
│   │   └── track_manager.py       # M-of-N track initiation/deletion (prevents ghost tracks from spawning)
│   ├── baselines/
│   │   ├── unprotected_ekf.py     # Standard multi-radar EKF without trust weighting
│   │   ├── geometric_consensus.py # Classical 3D geometric residual voting (non-ML UAV-paper baseline)
│   │   ├── single_radar_cnn.py    # Isolated per-radar 1D-CNN detector (survey-paper baseline)
│   │   └── static_gat.py          # GATv2 without GRU memory (ablation baseline)
│   └── evaluation/
│       ├── metrics.py             # OSPA distance, Position/Velocity RMSE, FTR, Macro-F1, Time-to-Detect
│       └── plot_paper_figs.py     # Generates high-DPI (300 DPI) IEEE-style PDF/PNG figures
├── dashboard/
│   └── app.py                     # Interactive Streamlit + Plotly live airspace surveillance & trust demo
├── scripts/
│   ├── 01_generate_dataset.py     # Generates 1,200 labeled episodes (train/val/test splits)
│   ├── 02_train_models.py         # Trains ST-GAT and all ML baselines with early stopping
│   └── 03_run_benchmarks.py       # Runs closed-loop tracking evaluation & outputs summary CSV/LaTeX
├── tests/
│   ├── test_radar_physics.py      # Verifies spherical-Cartesian transforms & Range-Doppler coupling
│   ├── test_attacks.py            # Verifies attack injection signatures and labels
│   └── test_trust_fusion.py       # Verifies covariance inflation suppresses spoofed measurements
└── README.md
```

## 4. Module-by-Module Technical Design

### 4.1 Radar-Physics Airspace Simulator (`src/simulator/`)

- **Airspace & Targets (`airspace.py`):** Define a $100\text{ km} \times 100\text{ km} \times 15\text{ km}$ civil airspace surveillance sector over $T = 60$ discrete radar scans ($\Delta t = 1.0\text{ s}$). Simulate $3$ to $5$ airborne targets per episode using **Stone Soup** transition models (`CombinedLinearGaussianTransitionModel` with Constant Velocity and Coordinated Turn dynamics) representing:
    - Regional commercial jets ($\sigma_{\text{RCS}} \approx 5\text{ m}^2$)
    - Wide-body commercial transport aircraft ($\sigma_{\text{RCS}} \approx 20\text{ m}^2$)
    - Small civil/inspection UAVs ($\sigma_{\text{RCS}} \approx 0.1\text{ m}^2$)

- **Multi-Radar Topology (`radar_network.py`):** Deploy $N = 6$ radars ($4$ fixed perimeter ATC/surveillance radar stations and $2$ mobile gap-filler radar units) with overlapping 3D coverage cones ($R_{\max} = 75\text{ km}$). Each radar $i$ at $\mathbf{p}_i = [x_i, y_i, z_i]^\top$ outputs noisy spherical measurements $\mathbf{z}_{i,k} = [r, \theta, \phi, v_r]^\top$ for each detected target $k$:

    $$
    r = \Vert\mathbf{p}_k - \mathbf{p}_i\Vert_2 + \eta_r, \quad v_r = \frac{(\mathbf{v}_k - \mathbf{v}_i) \cdot (\mathbf{p}_k - \mathbf{p}_i)}{r} + \eta_v
    $$

- **SNR & Clutter Physics:** Model Signal-to-Noise Ratio via the radar range equation:

    $$
    \text{SNR}_{i,k} = \text{SNR}_0 \cdot \left(\frac{\sigma_{\text{RCS}}}{r^4}\right)
    $$

    Scale measurement covariance $\Sigma_{i,k}$ inversely with $\text{SNR}_{i,k}$, drop detections falling below a minimum detection threshold $\text{SNR}_{\min}$, and inject $\lambda_{\text{clutter}} \sim \text{Poisson}(2)$ random false alarms per radar per scan.

### 4.2 Coordinated Adversarial Attack Engine (`src/attacks/`)

Every episode runs clean during $t \in [1, 15]$, undergoes an active coordinated attack during $t \in [16, 45]$, and returns to normal (or transitions attackers) during $t \in [46, 60]$ to evaluate both **Time-to-Detect (TTD)** and **post-attack track recovery**.

1. **Coordinated Ghost Injection (`ghost_injection.py`):** An external DRFM repeater/spoofer projects a synchronized phantom aircraft trajectory $\mathbf{p}_{\text{ghost}}(t)$ into a subset of $2$ to $3$ geographically adjacent radars simultaneously. Those radars report consistent spherical coordinates for the phantom target, while the remaining $3$ to $4$ radars covering the same 3D airspace report zero detections in that sector.

2. **Synchronized RGPO / VGPO (`sync_rgpo.py`):** Two radars tracking real target $k^*$ have their measurements smoothly pulled away via quadratic range drag:

    $$
    \Delta r(t) = \frac{1}{2} a_{\text{drag}} (t - t_0)^2
    $$

    while keeping reported Doppler velocity $v_r$ partially decoupled from $\dot{r}$. Because two radars agree on the false trajectory drift, naive majority voting fails, forcing the GNN to exploit **Range-Doppler kinematic coupling** and network-wide geometric residuals.

3. **Byzantine Radar Collusion (`node_collusion.py`):** Two compromised radar nodes collude to inject a coordinated spatial bias vector $\mathbf{b}(t)$ onto all shared targets while maintaining internally consistent kinematics, attempting to frame an honest neighboring radar as an outlier.

### 4.3 Dynamic Heterogeneous Graph Builder (`src/graph/`)

At each scan $t$, construct a `torch_geometric.data.HeteroData` graph $\mathcal{G}_t$:

- **Node Type 1 — `radar` ($N$ nodes):**
    - Feature vector $\mathbf{x}_i^{\text{rad}} \in \mathbb{R}^6$: normalized 3D coordinates $(x_i, y_i, z_i)$, active detection count, mean EKF innovation residual from scan $t-1$, and estimated local clutter density.

- **Node Type 2 — `detection` ($M_t$ nodes across all radars):**
    - Feature vector $\mathbf{x}_{i,k}^{\text{det}} \in \mathbb{R}^{10}$: converted 3D Cartesian coordinates $(x, y, z)$, radial Doppler velocity $v_r$, line-of-sight unit vector $(u_x, u_y, u_z)$, measured $\text{SNR}$, estimated $\text{RCS}$, and the **Range-Doppler Kinematic Residual**:

        $$
        \delta_{i,k}^{\text{RD}} = \left| \frac{r_{i,k}(t) - r_{i,k}(t-1)}{\Delta t} - v_{r,i,k}(t) \right|
        $$

- **Three Relational Edge Sets:**
    1. `('radar', 'observes', 'detection')`: Connects radar $i$ to each of its local detections; edge attributes encode measurement covariance trace and $\text{SNR}$.
    2. `('detection', 'associates', 'detection')`: Connects detections from _distinct_ radars within a $5\text{ km}$ gating radius; edge attributes $\mathbf{e}_{uv}^{\text{assoc}} \in \mathbb{R}^4$ encode 3D Euclidean distance $\Vert\hat{\mathbf{p}}_u - \hat{\mathbf{p}}_v\Vert_2$, Mahalanobis distance, and radial velocity projection discrepancy.
    3. `('detection', 'temporal', 'detection')`: Connects detections from the same radar across $t-1 \to t$ within kinematic gating; edge attributes encode implied acceleration and heading rate.

### 4.4 Spatio-Temporal Graph Attention Network (`src/models/st_gat.py`)

Feed a sliding window of $W = 5$ consecutive graphs $[\mathcal{G}_{t-4}, \dots, \mathcal{G}_t]$ into a two-stage neural architecture:

1. **Spatial Encoder (`HeteroConv` + `GATv2Conv`):** Two heterogeneous message-passing layers with $4$ attention heads and residual skip connections (`residual=True`). `GATv2Conv` computes dynamic edge-conditioned attention weights $\alpha_{uv}$, automatically attenuating edges attached to geometrically or kinematically inconsistent detections.

2. **Temporal Aggregator (`GRU`):** Passes node embeddings across the $W = 5$ time steps through a 2-layer `nn.GRU` (hidden dimension $64$) to capture gradual RGPO drift and persistent node collusion.

3. **Dual Prediction Heads:**
    - **Graph-Level Attack Classifier:** Global attention pooling over `radar` and `detection` embeddings $\to$ MLP $\to$ $4$-class logits (`Normal`, `Ghost Injection`, `Sync-RGPO`, `Node Collusion`).
    - **Detection & Radar Trust Regressor:** Sigmoid output head predicting per-detection trust $\hat{\tau}_{i,k}(t) \in [0, 1]$, aggregated via attention pooling over `observes` edges to yield per-radar trust $\hat{\tau}_i(t) \in [0, 1]$.

4. **Multi-Task Objective Function (`losses.py`):**

    $$
    \mathcal{L} = \mathcal{L}_{\text{CE}}(\hat{y}_{\text{attack}}, y_{\text{attack}}) + \lambda_1 \mathcal{L}_{\text{BCE}}(\hat{\tau}, \tau_{\text{gt}}) + \lambda_2 \frac{1}{|\mathcal{V}|}\sum_{v} \Vert\hat{\tau}_v(t) - \hat{\tau}_v(t-1)\Vert_2^2
    $$

    with $\lambda_1 = 2.0$ and $\lambda_2 = 0.1$ to enforce smooth, non-oscillatory trust trajectories.

### 4.5 Trust-Aware Sensor Fusion Engine (`src/fusion/`)

- **Measurement Covariance Modulation (`trust_ekf.py`):** During the centralized EKF update step, transform each associated radar measurement into state space via Jacobian $H_{i,k}$ and scale its measurement noise covariance matrix $R_{i,k}$ inversely by the GNN's predicted trust score:

    $$
    R_{i,k}^{\text{eff}}(t) = \frac{R_{i,k}}{\left(\hat{\tau}_{i,k}(t)\right)^\gamma + \epsilon}, \quad \gamma = 2.0, \; \epsilon = 10^{-3}
    $$

    _Mathematical Mechanism:_ In the Kalman Gain $K = P H^\top (H P H^\top + R^{\text{eff}})^{-1}$, an honest radar ($\hat{\tau}_{i,k} \approx 0.95$) retains $R^{\text{eff}} \approx R$ and updates the state normally. When an attack drives $\hat{\tau}_{i,k} \to 0.05$, $R^{\text{eff}}$ inflates by $400\times$, driving $K \to 0$ so spoofed readings are suppressed without dropping target lock.

- **Trust-Weighted Track Initiation (`track_manager.py`):** Require cumulative trust $\sum \hat{\tau}_{i,k} \ge 2.2$ across at least $2$ distinct radars over $3$ consecutive scans before confirming a new global track—preventing coordinated ghost injections from spawning false tracks.

### 4.6 Comparative Baselines (`src/baselines/`)

To demonstrate clear academic superiority over prior literature, evaluate against four baselines:

1. **Unprotected Multi-Radar EKF (`unprotected_ekf.py`):** Standard centralized EKF with equal trust ($\tau = 1.0$) across all radars.
2. **Classical Geometric Consensus (`geometric_consensus.py`):** Non-ML 3D spatial residual voting adapted from UAV swarm position-spoofing defenses.
3. **Isolated Single-Radar 1D-CNN (`single_radar_cnn.py`):** Per-radar temporal CNN operating without cross-sensor graph message passing (representing single-radar survey approaches).
4. **Static GAT Ablation (`static_gat.py`):** `HeteroGATv2` without the temporal `GRU` layer to quantify the contribution of spatio-temporal memory.

## 5. Evaluation Metrics & Publication-Grade Visuals

Generate $1,200$ episodes ($800\text{ train} / 200\text{ val} / 200\text{ test}$) balanced across Normal, Ghost Injection, Sync-RGPO, and Node Collusion scenarios.

### 5.1 Quantitative Metrics (`src/evaluation/metrics.py`)

| Metric Category           | Exact Metric                                  | Research Significance                                                                        |
| :------------------------ | :-------------------------------------------- | :------------------------------------------------------------------------------------------- |
| **Multi-Target Tracking** | **OSPA Distance** ($p = 2, c = 500\text{ m}$) | Gold-standard radar metric unifying localization error and cardinality (false/missed tracks) |
| **Trajectory Accuracy**   | **3D Position & Velocity RMSE**               | Quantifies lock precision on physical targets during active RGPO and collusion               |
| **Deception Suppression** | **False Track Rate (FTR %)**                  | Measures percentage of phantom ghost targets suppressed before global track confirmation     |
| **Detection Performance** | **Attack Macro-F1 & Trust AUROC**             | Evaluates multi-class attack classification and trust score calibration                      |
| **Responsiveness**        | **Time-to-Detect (TTD in scans)**             | Measures latency (in radar scans) from attack onset ($t = 16$) to detection                  |

### 5.2 Five High-Impact Figures (`src/evaluation/plot_paper_figs.py`)

1. **3D Airspace Trajectory Comparison Map:** Multi-panel plot comparing true aircraft paths, hijacked tracks under _Unprotected EKF_, fragmented tracks under _Geometric Consensus_, and clean tracking under _ST-GAT Trust Fusion_.
2. **Real-Time Radar Trust Score Timeline ($t = 0 \dots 60$):** Time-series plot showing all $6$ radars' trust scores near $\sim 0.96$ during clean flight, dropping sharply below $0.10$ for compromised radars at $t = 16$, and recovering at $t = 46$.
3. **GNN Attention & Explainability Graph:** Network visualization generated via `AttentionExplainer` illustrating high attention weights among honest radars and suppressed edge weights isolating colluding nodes.
4. **OSPA Error Curve Over Time:** Temporal error plot showing _Unprotected EKF_ spiking above $450\text{ m}$ during the attack window while _ST-GAT Trust Fusion_ remains flat near baseline sensor noise ($\sim 35\text{ m}$).
5. **Ablation & Baseline Benchmark Summary:** Comparative performance table and grouped bar chart across all $5$ methods and varying attack intensities.

## 6. Interactive Live Demo (`dashboard/app.py`)

A **Streamlit + Plotly** airspace surveillance & trust-monitoring interface provides an interactive walkthrough for academic evaluation:

- **Control Sidebar:** Scenario selector (`Normal`, `Coordinated Ghost`, `Sync-RGPO`, `Byzantine Collusion`), attack severity slider, number of compromised radars, and fusion toggle (`Unprotected EKF` vs. `ST-GAT Trust Fusion`).

- **Synchronized 3-Panel Main View:**
    1. _Interactive 3D Plotly Airspace:_ Timeline scrubber ($t = 1 \dots 60$) displaying radar positions, coverage volumes, raw detections, ghost blips, and fused tracks.
    2. _Live Graph Topology & Attention Overlay:_ Renders the `radar-detection` bipartite graph at scan $t$, color-coded by predicted trust score $\hat{\tau}$.
    3. _Telemetry & Trust Gauges:_ Live readouts of OSPA error, attack classification probabilities, and per-radar trust bars.

## 7. Phased Execution Roadmap & Verification Checkpoints

| Phase                                     | Timeline   | Key Deliverables                                                                 | Verification Checkpoint                                                                    |
| :---------------------------------------- | :--------- | :------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------- |
| **Phase 1: Physics Simulator & Baseline** | Days 1–4   | `src/simulator/`, `unprotected_ekf.py`, `test_radar_physics.py`                  | Clean multi-radar EKF achieves $< 40\text{ m}$ Position RMSE with $0\%$ False Track Rate   |
| **Phase 2: Coordinated Attack Engine**    | Days 5–7   | `src/attacks/`, `01_generate_dataset.py` ($1,200$ episodes)                      | Unprotected EKF OSPA error degrades by $> 5\times$ during attack window ($t \in [16, 45]$) |
| **Phase 3: Graph Dataset & ST-GAT**       | Days 8–12  | `src/graph/`, `src/models/st_gat.py`, `02_train_models.py`                       | Validation Attack Macro-F1 $> 0.94$ and Trust AUROC $> 0.96$                               |
| **Phase 4: Trust Fusion & Baselines**     | Days 13–17 | `trust_ekf.py`, `track_manager.py`, `src/baselines/`, `03_run_benchmarks.py`     | ST-GAT reduces OSPA error by $> 70\%$ vs. Unprotected EKF and outperforms all baselines    |
| **Phase 5: IEEE Figures & Live Demo**     | Days 18–21 | `plot_paper_figs.py` ($300\text{ DPI}$ exports), `dashboard/app.py`, `README.md` | All 5 publication figures generated and interactive dashboard verified end-to-end          |
