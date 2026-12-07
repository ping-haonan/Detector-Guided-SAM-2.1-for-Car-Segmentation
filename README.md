# Detector-Guided SAM 2.1 for Car Segmentation in Driving Videos: Dual-Detector Fusion and Multi-Frame Temporal LoRA

**ROB 535: Self-Driving Cars (Fall 2026) — Final Project, Team 22**  
**Authors:** Haonan Ping, Dachuan Liu, Jai Kedia  
**Institution:** Department of Robotics, University of Michigan, Ann Arbor, MI, USA

---

![System Architecture](figures/fig1_architecture.png)

## Overview

Detector-guided video instance segmentation with SAM 2.1 in autonomous driving (KITTI-MOTS) suffers from two coupled failure modes:
1. **Loose frame-0 detector prompts & crowded overlap** seed early mask bleed into adjacent vehicles.
2. **Mid-video hard box restarts** wipe SAM 2.1's accumulated `memory_bank` and `obj_ptr` semantics, while **single-frame Mask Decoder LoRA** creates feature mismatch with frozen `Memory Attention` and degrades after frame 30.

We address both failure modes with a two-stage framework requiring **zero mid-video hard restarts**:
- **Stage 1 (Path 1) — Frame-0 Dual-Detector Hungarian Fusion:** Combines high-recall Faster R-CNN (ResNet50-FPN) with tight-box YOLO11x-1280 via Hungarian matching ($\text{IoU} \ge 0.50$), replacing matched boxes with tighter YOLO11x boxes while retaining unmatched Faster R-CNN boxes for recall.
- **Stage 2 (Path 2) — Multi-Frame Temporal LoRA Rollout:** Jointly adapts `SAM 2.1-Large` over 6-frame autoregressive rollouts (strides $\{1, 2, 4, 6\}$, up to 30-frame span) using LoRA ($r=8, \alpha=16$) on `memory_attention` (40 Linear layers) and `sam_mask_decoder.transformer` (32 Linear layers) plus unfrozen mask-decoding heads and `memory_encoder` (**2.394M / 1.06%** trainable parameters), trained with zero data leakage.

---

## Main Results (KITTI-MOTS Held-Out Validation: 33 Clips, 40 Targets)

| Method | Mean IoU (%) | Δ vs. Tiny A | Init IoU (39 Targets) | Recall | Crowded Neighbor IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Tiny A (FRCNN + SAM 2.1-Tiny Baseline) | 84.41 | — | 86.57 | 39/40 | 86.36 |
| Tiny + Single-Frame LoRA (Decoder Only) | 84.11 | −0.30 | 86.26 | 39/40 | 87.20 |
| FRCNN + Frozen SAM 2.1-Large A | 84.86 | +0.45 | 87.03 | 39/40 | 89.46 |
| Path 1: Dual-Det Fusion + Frozen Large A | 85.08 | +0.67 | 87.26 | 39/40 | 90.02 |
| Path 1 + Band-Gate Hard Restart ($K=5$) | 84.70 | +0.29 | 86.87 | 39/40 | 90.08 |
| Path 2: FRCNN + Temporal LoRA Large A | 85.45 | +1.04 | 87.64 | 39/40 | 89.77 |
| **Path 1+2: Dual-Det + Temporal LoRA (Ours)** | **85.86** | **+1.45** | **88.06** | **39/40** | **90.71** |
| *Optional 1-Det*: Ignore-Masked KITTI-YOLO + Temp. LoRA | 85.25 | +0.84 | 87.44 | 39/40 | 90.74 |
| *Oracle*: GT Box + Frozen SAM 2.1-Large | 87.55 | +3.14 | 87.49* | 40/40 | 89.84 |

*\*On the 39 detector-initialized targets, our Path 1+2 system (**88.06%**) surpasses Frozen SAM 2.1-Large given exact ground-truth frame-0 boxes (**87.49%**, +0.57%). The sole missed target is a $19 \times 32\text{px}$ right-border sliver at $t=0$.*

![Ablation and Horizon Analysis](figures/fig2_ablation_horizon.png)

![Qualitative Comparison](figures/fig3_qual_comparison.png)

---

## Repository Structure

```text
.
├── src/
│   ├── evaluation.py                            # KITTI-MOTS RLE decoding, matching, IoU & subgroup metrics
│   ├── tracking.py                              # SAM 2.1 video predictor wrappers & propagation
│   ├── fetch_kitti.py                           # KITTI-MOTS dataset staging utility
│   ├── run_experiment.py                        # Baseline FRCNN + SAM 2.1-Tiny evaluation & DetectorCache
│   ├── run_band_gate.py                         # Band-Gate mid-video hard-restart evaluation
│   ├── run_yolo1280.py                          # High-resolution YOLO11x-1280 detector cache & eval
│   ├── run_path1_system.py                      # Path 1: Dual-Detector Hungarian Fusion + Frozen Large
│   ├── train_sam2_noise_decoder.py              # Single-frame Mask Decoder LoRA baseline
│   ├── eval_sam2_finetuned.py                   # Single-frame LoRA evaluation
│   ├── train_sam2_large_temporal_lora.py        # Path 2: Multi-Frame Temporal LoRA rollout training
│   ├── eval_path2_temporal_lora.py              # Path 2 & Path 1+2 held-out validation evaluation
│   ├── train_yolo11x_kitti_ignmask.py           # Optional: Neutral-gray ignore-masked YOLO11x KITTI FT
│   └── eval_yolo_kitti_ignmask_temporal_lora.py # Optional: Single-detector KITTI-YOLO + Temp. LoRA eval
├── results_summary/                             # Lightweight CSV/JSON summary tables for verification
├── figures/                                     # Publication-ready architecture & result figures
├── requirements.txt
└── README.md
```

---

## Setup & Reproduction

### 1. Environment Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
# Install SAM 2.1 from the official Meta repository:
pip install git+https://github.com/facebookresearch/sam2.git
```

### 2. Data & Checkpoints
Download the [KITTI-MOTS](https://www.vision.rwth-aachen.de/page/mots) training images + `instances_txt.zip`, and the official SAM 2.1 checkpoints (`sam2.1_hiera_tiny.pt`, `sam2.1_hiera_large.pt`) into `assets/`:
```text
assets/
├── kitti/                  # RGB sequences 0000..0020
├── instances_txt.zip       # KITTI-MOTS RLE annotations
├── sam2.1_hiera_tiny.pt
└── sam2.1_hiera_large.pt
```
Our zero-leakage split uses 9 KITTI-MOTS train sequences (`0000, 0001, 0003, 0004, 0005, 0009, 0011, 0012, 0020`) for training, 2 sequences (`0015, 0019`) for model selection / early stopping, and the 33 held-out validation clips (40 targets) defined in `results_summary/protocol.json` strictly for final evaluation.

### 3. Running Experiments
Run commands from inside `src/`:
```bash
cd src

# Baseline (FRCNN + SAM 2.1-Tiny)
python run_experiment.py

# Path 1: Frame-0 Dual-Detector Hungarian Fusion + Frozen SAM 2.1-Large
python run_path1_system.py

# Path 2: Train Multi-Frame Temporal LoRA on SAM 2.1-Large (5 epochs, 6-frame rollout)
python train_sam2_large_temporal_lora.py

# Evaluate Path 2 (FRCNN) and Path 1+2 (Dual-Det Fusion) on held-out validation
python eval_path2_temporal_lora.py

# Optional: Ignore-Masked KITTI-YOLO11x single-detector domain adaptation
python train_yolo11x_kitti_ignmask.py
python eval_yolo_kitti_ignmask_temporal_lora.py
```

---

## Acknowledgments
Built for **ROB 535 (Self-Driving Cars)** at the University of Michigan using [SAM 2.1](https://github.com/facebookresearch/sam2), [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), TorchVision Faster R-CNN, and the [KITTI-MOTS](https://www.vision.rwth-aachen.de/page/mots) benchmark.
