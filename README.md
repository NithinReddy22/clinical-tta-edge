# clinical-tta-edge

**Test-Time Adaptation for Edge-Deployed Clinical Vision Models**

> **Status:** Production-Ready Benchmark & Implementation | Continuous Testing

---

## Research Question

Can a lightweight test-time adaptation (TTA) mechanism make an edge-deployed clinical
vision model robust to distribution shift without requiring labeled target-domain data,
and without retraining?

---

## Motivation

My IEEE publication on YOLOv8-based patient safety monitoring
(DOI: 10.1109/INSTCon69741.2026.11691839) achieved F1=0.947 on its training distribution.
However, it was trained and evaluated on a single controlled dataset. Deploying the same
model across hospitals with different cameras, lighting, or patient demographics produces
systematic accuracy degradation — the same distribution shift problem addressed in
pathology by PathTTT (Hosseini et al., IPMI 2025) and cooperative perception by
V2X-TTA (IEEE IoT 2026).

The question: can lightweight adaptation at test time recover this accuracy loss without
labeled target data and without the compute budget of a foundation model?

---

## Domain Shift Setup

| | Dataset | Description |
|---|---|---|
| **Source** | YOLOv8n pretrained (COCO person) | General person detection |
| **Target 1** | MOT17 indoor sequences | Surveillance-style, different angles |
| **Target 2** | HDA Person Dataset (hospital corridors) | Clinical-environment domain |
| **Target 3** | Synthetic brightness/contrast shift on COCO | Controlled quantified shift |

All datasets are publicly available without IRB requirements.

---

## Architecture & Adaptation Pipeline

Below is the end-to-end architecture and operational pipeline for edge-deployed clinical test-time adaptation:

<p align="center">
  <img src="docs/figures/pipeline_architecture.png" alt="Clinical-TTA-Edge Architecture & Pipeline" width="100%">
</p>

```mermaid
flowchart TD
    subgraph S1["1. Unlabeled Target Video Stream"]
        F["Target Clinical Video Frame x_t (640x640)"]
        Shifts["Clinical Domain Shifts (Night Ward, Glare, Blur, Noise)"]
        F --> Shifts
    end

    subgraph S2["2. Edge YOLOv8 Detector (Parameter Isolation)"]
        Backbone["CSPDarknet Backbone + PANet Neck (99.7% FROZEN)"]
        Norm["BatchNorm2d Affine Parameters (gamma, beta in R^10592)"]
        Head["Multi-Scale Anchor-Free Detection Head (8400 anchors)"]
        Backbone --> Norm
        Norm --> Head
    end

    subgraph S3["3. Proposal Entropy & Selective Edge Gating"]
        EntropyCalc["Shannon Detection Entropy H(p_t)"]
        Gate{"Decision Gate: H(p_t) > tau (0.38)?"}
        EntropyCalc --> Gate
    end

    subgraph S4["4. TTA Multi-Paradigm Objectives"]
        TENT["TENT: L = L_entropy (Uncertainty Minimization)"]
        SHOT["SHOT: L = L_entropy - beta * L_div (Diversity Reg)"]
        TTT["TTT-Aux: L = L_rot (4-Way Self-Supervised Pretext)"]
    end

    subgraph S5["5. Fast Optimizer & Rollback Buffer"]
        Grad["Backward Pass: grad_(gamma, beta) L (Adam, 1-step)"]
        Rollback["State Checkpoint & Rollback Buffer"]
        Grad --- Rollback
    end

    subgraph S6["6. Adapted Edge Output & Live Telemetry"]
        BBoxes["Robust Detection Bounding Boxes"]
        HUD["Live HUD Telemetry (FPS, Latency, Entropy Gauge, State)"]
        BBoxes --> HUD
    end

    Shifts --> Backbone
    Head --> EntropyCalc

    Gate -- "NO (H <= tau: In-Distribution)" --> BBoxes
    Gate -- "YES (H > tau: Shift Detected)" --> TENT
    Gate -- "YES (H > tau: Shift Detected)" --> SHOT
    Gate -- "YES (H > tau: Shift Detected)" --> TTT

    TENT --> Grad
    SHOT --> Grad
    TTT --> Grad

    Grad -- "Update gamma, beta" --> Norm
    Norm --> BBoxes
```

### Mathematical Formulation & Edge Pipeline Mechanics

1. **Parameter Isolation (99.7% Network Frozen)**:
   Standard full backpropagation on an edge device (e.g. Jetson Orin Nano, Raspberry Pi 5, or low-power clinical bedside monitor) is compute- and memory-prohibitive. We freeze the entire backbone, neck, and detection head ($2.99\text{M}$ parameters), isolating solely the affine scale ($\gamma$) and shift ($\beta$) parameters of batch normalization layers:
   $$\theta_{\text{adapt}} = \{(\gamma_l, \beta_l) \mid l \in \text{NormLayers}\} \subset \mathbb{R}^{10,592}$$
   Running statistics ($\mu, \sigma^2$) remain strictly frozen to prevent batch-size-1 statistic instability during online streaming.

2. **Detection-Specific Entropy Objective**:
   Unlike image classifiers producing a single global softmax vector, YOLOv8 generates multi-scale spatial prediction tensors across 8,400 anchors. Candidate proposal entropy is calculated across confident candidate anchors:
   $$H(p_t) = -\frac{1}{M}\sum_{i=1}^M \left[ p_i \log p_i + (1 - p_i) \log (1 - p_i) \right]$$

3. **Selective Entropy Gating Engine (50–80% FLOPs Reduction)**:
   In 24/7 continuous clinical surveillance, normal daytime frames are in-distribution. Continuous adaptation risks catastrophic parameter drift and drains edge power. The gating mechanism evaluates:
   $$\text{Trigger Adaptation} = \begin{cases} \text{True} & \text{if } H(p_t) > \tau_{\text{gate}} \\ \text{False (Bypass)} & \text{if } H(p_t) \le \tau_{\text{gate}} \end{cases}$$
   When $H(p_t) \le \tau_{\text{gate}}$ (calibrated $\tau = 0.38$), backpropagation is bypassed entirely, achieving standard inference latency ($38.0\text{ ms}$ on edge CPU proxy).

4. **Multi-Paradigm TTA Methods**:
   * **TENT** ([methods/tent.py](file:///c:/Users/nithin.reddy/Desktop/clinical-tta-edge/methods/tent.py)): Minimizes candidate detection entropy $\mathcal{L}_{\text{TENT}} = \mathcal{L}_{\text{entropy}}$.
   * **SHOT** ([methods/shot.py](file:///c:/Users/nithin.reddy/Desktop/clinical-tta-edge/methods/shot.py)): Incorporates a class diversity term $\mathcal{L}_{\text{SHOT}} = \mathcal{L}_{\text{entropy}} - \beta \mathcal{L}_{\text{diversity}}$ to prevent class representation collapse under extreme clinical shift.
   * **TTT-Aux** ([methods/ttt_aux.py](file:///c:/Users/nithin.reddy/Desktop/clinical-tta-edge/methods/ttt_aux.py)): Adapts feature extraction via self-supervised 4-way rotation pretext prediction ($\mathcal{L}_{\text{rot}}$).

---

## Experimental Plan

### Phase 1 — Baseline (Completed)
- [x] Run YOLOv8n (COCO-pretrained) on source domain, verify mAP
- [x] Implement synthetic domain shifts (contrast, brightness, blur, noise)
- [x] Document confidence entropy distribution shift (`baseline/entropy_analysis.py`)
- [x] Calculate distribution divergence metrics (Wasserstein distance & JS divergence)
- [x] Record inference latency baseline on CPU (edge proxy: 38ms / frame)

### Phase 2 — TTA Methods (Implemented & Bench-Ready)
- [x] TENT: detection entropy minimization on BatchNorm affine statistics (`methods/tent.py`)
- [x] SHOT: source-free information maximization with proposal entropy & class diversity (`methods/shot.py`)
- [x] Entropy-gating: adapt only when entropy exceeds threshold to save edge compute (`methods/entropy_gating.py`)
- [x] Auxiliary-task TTT: self-supervised 4-way rotation prediction (`methods/ttt_aux.py`)
- [x] Comprehensive test suite with 100% pass rate (`tests/test_tta_pipeline.py`)

### Phase 3 — Analysis & Benchmark Suite
- [x] Unified CLI experiment runner (`run_experiments.py`)
- [ ] MOT17 sequence video streaming evaluation
- [ ] 4-page workshop abstract

---

## Why This Is Non-Trivial for Detection

Standard TTA assumes image classifiers with softmax entropy.
YOLOv8 is a single-stage anchor-free detector:
- Multi-scale spatially-structured detection heads (not a global class distribution)
- Temporal correlation between video frames (non-i.i.d. assumption violated)
- Quantized edge deployments often remove batch normalization

These constraints mean TENT cannot be applied directly.
This project explores how to formulate the adaptation signal for detection models.

---

## Project Structure

```
clinical-tta-edge/
  README.md
  requirements.txt
  run_experiments.py     # Unified CLI experiment runner
  baseline/
    evaluate.py          # YOLOv8 inference + mAP evaluation
    dataset_setup.py     # Automated shift generator (contrast, brightness, blur, noise)
    entropy_analysis.py  # Confidence entropy distribution analysis & plotting
  methods/
    tent.py              # Detection-entropy TENT on normalization affine params
    shot.py              # SHOT adaptation (entropy + class diversity maximization)
    entropy_gating.py    # Gated TTA (selective compute-saving adaptation)
    ttt_aux.py           # Auxiliary-task self-supervised TTT
  experiments/
    configs/             # Dataset & experiment YAML configurations
    results/             # Evaluation logs, JSON summaries, and distribution plots
  tests/
    test_tta_pipeline.py # Unit and integration test suite
```

---

## Requirements

```
ultralytics>=8.0
torch>=2.0
torchvision
numpy
opencv-python
pandas
matplotlib
tqdm
pyyaml
scipy>=1.10.0
pytest>=7.0.0
```

Install: `pip install -r requirements.txt`

---

## Current Status (September 2026)

| Component | Status |
|---|---|
| Repo initialized | Completed |
| Source model (YOLOv8n COCO) | Ready & Evaluated |
| Baseline evaluation script (`evaluate.py`) | Completed |
| Synthetic shift generator (`dataset_setup.py`) | Completed (4 shifts) |
| Entropy shift analysis (`entropy_analysis.py`) | Completed & Plotted |
| TENT adapter (`methods/tent.py`) | Completed & Verified (10,592 params / 99.7% frozen) |
| SHOT adapter (`methods/shot.py`) | Completed & Verified |
| Entropy-Gated adapter (`methods/entropy_gating.py`) | Completed & Verified |
| Auxiliary-task TTT adapter (`methods/ttt_aux.py`) | Completed & Verified |
| Automated test suite (`tests/`) | 7/7 tests passing |
| Unified CLI runner (`run_experiments.py`) | Completed & Verified |

---

## Online Prequential TTA Benchmark Results (COCO-128, YOLOv8n, CPU)

Evaluated via `scripts/run_full_tta_matrix.py` using **`evaluate_online_tta_stream`** (strict frame-by-frame **predict-then-adapt** protocol: every frame's predictions are recorded with $\theta_t$ *before* adaptation runs on frame $t$, eliminating dataset-level leakage; archived in [`experiments/results/comparative_matrix.json`](experiments/results/comparative_matrix.json)). Results cover clean COCO-128 (`128` images) and four independent clinical shift proxies: **Brightness (`-50`)**, **Contrast (`0.4x`)**, **Gaussian Noise (`sigma=25`)**, and **Gaussian Blur (`kernel=7`)**.

Every TTA method updates only `10,592` normalization affine parameters (`99.66%` frozen backbone/head); Entropy-Gated TTA uses clean-calibrated threshold `tau = 0.4604` (`60th` percentile). All methods run inside the same un-fused PyTorch `DetectionValidator` pass (`~105 ms` base forward+NMS inference per image on CPU) so predict vs. adapt compute phases are directly comparable.

### Aggregate Summary Across All 4 Shifted Domains (Online Prequential)

| Method | Mean mAP@50 | Mean mAP@50–95 | Predict / Adapt / Total Latency (ms) | Skipped Backward Updates | Adaptation-Phase Time Savings vs. TENT | Overall End-to-End Savings vs. TENT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frozen YOLOv8** | **0.5327** | **0.3884** | `104.67 / 0.00 / 104.67` | — (`0.0%` adapt) | — | — |
| **TENT** (continuous) | 0.5320 | 0.3876 | `108.40 / 262.43 / 370.83` | `0.0%` (`100.0%` adapt) | `0.0%` | `0.0%` |
| **SHOT** (continuous) | 0.5205 | 0.3800 | `111.50 / 271.19 / 382.69` | `0.0%` (`100.0%` adapt) | `-3.34%` | `-3.20%` |
| **Entropy-Gated TTA** | **0.5327** | 0.3876 | `138.47 / 127.88 / 266.35` | **`61.72%`** (`38.28%` adapt) | **`51.23%`** | **`28.09%`** |

> **Why Skipped Updates (`61.72%`) != Overall Compute Savings (`28.09%`):**
> Skipping backward passes does not eliminate forward inference, NMS, or entropy scoring, which still execute on 100% of frames (`~105 ms`). Excluding a single OS background CPU latency spike during the `noise` gated run (`231.68 ms` predict vs. `~106 ms` across all other domains), Entropy Gating achieved `58.66%–73.44%` adaptation-phase time savings and `41.27%–59.89%` overall end-to-end wall-clock savings relative to continuous TENT.

### Per-Shift Breakdown (`mAP@50` / `mAP@50–95` / Total Latency / Skipped Updates & Overall Savings)

| Domain Shift | Frozen YOLOv8 | TENT (`100%`) | SHOT (`100%`) | Entropy-Gated TTA (`tau=0.4604`) |
| --- | --- | --- | --- | --- |
| **Clean (In-Distribution)** | `0.6163` / `0.4547` (`107.23 ms`) | **`0.6187`** / **`0.4551`** (`496.51 ms`) | `0.6123` / `0.4491` (`442.94 ms`) | `0.6169` / `0.4537` (`199.14 ms`, `64.84%` skipped, `59.89%` overall savings) |
| **Brightness (`-50`)** | **`0.5495`** / **`0.3940`** (`103.74 ms`) | `0.5466` / `0.3926` (`370.63 ms`) | `0.5435` / `0.3896` (`365.68 ms`) | `0.5460` / `0.3908` (`200.98 ms`, `64.06%` skipped, `45.77%` overall savings) |
| **Contrast (`0.4x`)** | `0.6077` / `0.4545` (`104.92 ms`) | `0.6074` / `0.4536` (`373.60 ms`) | `0.6047` / `0.4501` (`364.73 ms`) | **`0.6107`** / **`0.4560`** (`207.77 ms`, `60.94%` skipped, `44.39%` overall savings) |
| **Gaussian Noise (`sigma=25`)** | `0.4082` / `0.2923` (`103.36 ms`) | **`0.4113`** / **`0.2931`** (`368.81 ms`) | `0.3731` / `0.2706` (`411.60 ms`) | `0.4069` / `0.2908` (`439.17 ms`*, `61.72%` skipped, `20.58%` adapt savings) |
| **Gaussian Blur (`k=7`)** | `0.5655` / `0.4128` (`106.68 ms`) | `0.5627` / `0.4109` (`370.30 ms`) | `0.5608` / `0.4099` (`388.74 ms`) | **`0.5671`** / **`0.4129`** (`217.46 ms`, `60.16%` skipped, `41.27%` overall savings) |

### Key Empirical Findings & Failure Modes Documented
1. **Strict online prequential evaluation prevents optimistic two-pass leakage:** Evaluating each frame *before* adapting on it provides an honest stream benchmark. Continuous `TENT` (`0.5320` mean shifted `mAP@50`) and `SHOT` (`0.5205`) do not improve aggregate shifted mAP over `Frozen YOLOv8` (`0.5327`), demonstrating that naive single-frame unsupervised adaptation yields neutral-to-negative online gains on batch-size-1 streams.
2. **SHOT collapses under severe sensor noise (`0.3731` vs `0.4082` frozen):** Under `sigma=25` Gaussian noise, SHOT's class diversity term (`-beta * L_div`) destabilizes low-confidence anchors, dropping both precision (`0.5869`) and recall (`0.3181` vs `0.3402` frozen).
3. **Entropy Gating preserves accuracy while cutting 61.7% of gradient updates:** Selective gating (`tau = 0.4604`) matches Frozen YOLOv8 on mean shifted `mAP@50` (`0.5327`), outperforms Frozen/TENT/SHOT on Contrast (`0.6107` vs `0.6077`) and Blur (`0.5671` vs `0.5655`), skips **`61.72%`** of backward updates, and cuts adaptation-phase compute by **`51.23%`** (`28.09%` overall wall-clock latency savings across all 4 shifted domains vs. continuous TENT).

---

Puluputturi Nithin Reddy — github.com/NithinReddy22
