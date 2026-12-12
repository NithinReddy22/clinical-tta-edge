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
| Automated test suite (`tests/`) | 6/6 tests passing |
| Unified CLI runner (`run_experiments.py`) | Completed & Verified |

---

## Comparative TTA Benchmark Results (COCO-128, YOLOv8n, CPU)

Evaluated via `scripts/run_full_tta_matrix.py` (results archived in `experiments/results/comparative_matrix.json`) across clean COCO-128 (`128` images) and four independent clinical shift proxies: **Brightness (`-50`)**, **Contrast (`0.4x`)**, **Gaussian Noise (`sigma=25`)**, and **Gaussian Blur (`kernel=7`)**. Every TTA method updates only `10,592` normalization affine parameters (`99.66%` frozen backbone/head); Entropy-Gated TTA uses a clean-calibrated threshold `tau = 0.4604` (`60th` percentile).

### Aggregate Summary Across All 4 Shifted Domains

| Method | Mean mAP@50 | Mean mAP@50–95 | Mean Latency (ms/img) | Adaptation Freq |
| --- | ---: | ---: | ---: | ---: |
| **Frozen YOLOv8** | **0.5313** | **0.3860** | **33.95** | — (`0.0%`) |
| **TENT** (continuous) | 0.5209 | 0.3786 | 157.86 | `100.0%` |
| **SHOT** (continuous) | 0.5070 | 0.3646 | 166.69 | `100.0%` |
| **Entropy-Gated TTA** | **0.5297** | **0.3838** | 139.08 | **`38.87%`** (`61.1%` updates skipped) |

### Per-Shift Breakdown (`mAP@50` / `mAP@50–95` / Latency / Adaptation Freq)

| Domain Shift | Frozen YOLOv8 | TENT (`100%`) | SHOT (`100%`) | Entropy-Gated TTA (`tau=0.4604`) |
| --- | --- | --- | --- | --- |
| **Clean (In-Distribution)** | `0.6155` / `0.4484` (`33.48 ms`) | `0.6083` / `0.4440` (`139.06 ms`) | `0.6037` / `0.4420` (`138.33 ms`) | **`0.6198`** / **`0.4521`** (`121.92 ms`, `40.62%`) |
| **Brightness (`-50`)** | **`0.5449`** / **`0.3922`** (`31.56 ms`) | `0.5275` / `0.3843` (`179.14 ms`) | `0.5402` / `0.3873` (`218.51 ms`) | `0.5434` / `0.3888` (`183.18 ms`, `38.28%`) |
| **Contrast (`0.4x`)** | **`0.6019`** / **`0.4457`** (`42.48 ms`) | `0.5974` / `0.4384` (`166.04 ms`) | `0.5953` / `0.4260` (`152.82 ms`) | `0.5999` / `0.4418` (`131.68 ms`, `43.75%`) |
| **Gaussian Noise (`sigma=25`)** | `0.4215` / `0.3004` (`31.13 ms`) | `0.4163` / `0.2958` (`144.72 ms`) | `0.3482` / `0.2527` (`148.75 ms`) | **`0.4227`** / **`0.3019`** (`119.15 ms`, `32.81%`, recall `0.3645` vs `0.3327` frozen) |
| **Gaussian Blur (`k=7`)** | **`0.5569`** / **`0.4055`** (`30.65 ms`) | `0.5423` / `0.3959` (`141.53 ms`) | `0.5442` / `0.3926` (`146.68 ms`) | `0.5528` / `0.4026` (`122.30 ms`, `40.62%`) |

### Key Empirical Findings & Failure Modes Documented
1. **Unconditional single-frame TTA degrades object detection accuracy:** Continuous `TENT` (`-0.0104` mean `mAP@50`) and `SHOT` (`-0.0243` mean `mAP@50`) lose detection precision across sequential batch-size-1 streams due to unregularized BatchNorm affine drift across non-i.i.d. frames.
2. **SHOT collapses under severe sensor noise (`0.3482` vs `0.4215` frozen):** Under `sigma=25` Gaussian noise, SHOT's diversity-maximization term (`-beta * L_div`) over-rewards uniform class activation across noisy low-confidence background anchors, dropping recall from `0.3327` to `0.2826`.
3. **Entropy Gating prevents catastrophic drift while cutting updates by 61.1%:** Selective gating (`tau = 0.4604`) outperforms unconditional `TENT` (`+0.0088` mean `mAP@50`) and `SHOT` (`+0.0227` mean `mAP@50`) on every shifted domain, improves clean `mAP@50` (`0.6198` vs `0.6155`), and beats Frozen YOLOv8 on Gaussian noise (`0.4227` vs `0.4215`).

---

Puluputturi Nithin Reddy — github.com/NithinReddy22
