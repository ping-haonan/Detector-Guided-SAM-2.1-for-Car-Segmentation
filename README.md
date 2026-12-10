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

| Method | Mean IoU (%) | Δ vs. Baseline | Init IoU (39 Targets) | Recall | Crowded Neighbor IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FRCNN + SAM 2.1-Tiny (Baseline) | 84.41 | — | 86.57 | 39/40 | 86.36 |
| Tiny + Single-Frame LoRA (Decoder Only) | 84.11 | −0.30 | 86.26 | 39/40 | 87.20 |
| FRCNN + Frozen SAM 2.1-Large | 84.86 | +0.45 | 87.03 | 39/40 | 89.46 |
| Path 1: Dual-Det Fusion + Frozen Large | 85.08 | +0.67 | 87.26 | 39/40 | 90.02 |
| Path 1 + Band-Gate Hard Restart ($K=5$) | 84.70 | +0.29 | 86.87 | 39/40 | 90.08 |
| Path 2: FRCNN + Temporal LoRA Large | 85.45 | +1.04 | 87.64 | 39/40 | 89.77 |
| **Path 1+2: Dual-Det + Temporal LoRA (Ours)** | **85.86** | **+1.45** | **88.06** | **39/40** | **90.71** |
| *Oracle*: GT Box + Frozen SAM 2.1-Large | 87.55 | +3.14 | 87.49* | 40/40 | 89.84 |

*\*On the 39 detector-initialized targets, our Path 1+2 system (**88.06%**) surpasses Frozen SAM 2.1-Large given exact ground-truth frame-0 boxes (**87.49%**, +0.57%). The sole missed target is a $19 \times 32\text{px}$ right-border sliver at $t=0$.*

![Ablation and Horizon Analysis](figures/fig2_ablation_horizon.png)

![Qualitative Comparison](figures/fig3_qual_comparison.png)

---

## Repository Structure

```text
.
├── src/
│   ├── manifest.json                            # Fixed KITTI-MOTS development and validation targets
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
│   └── eval_path2_temporal_lora.py              # Path 2 & Path 1+2 held-out validation evaluation
├── results_summary/                             # Lightweight CSV/JSON summary tables for verification
├── figures/                                     # Publication-ready architecture & result figures
├── requirements.txt
└── README.md
```

---

## Setup & Reproduction

### 1. Set up the environment

Start from the repository root. Use Python 3.12 and a Linux machine with a CUDA-capable NVIDIA GPU that supports BF16. The experiments used an RTX 4090 with PyTorch 2.8.0 and torchvision 0.23.0 on CUDA 12.9.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements.txt
SAM2_BUILD_CUDA=0 python -m pip install 'git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
python -c 'import torch; from sam2.build_sam import build_sam2_video_predictor; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "A CUDA GPU with BF16 support is required"; print(torch.__version__, torch.cuda.get_device_name())'
```

### 2. Run a one-clip smoke test

Run these commands from the repository root.

```bash
mkdir -p assets src/assets/kitti src/results_smoke
curl -fL https://www.vision.rwth-aachen.de/media/resource_files/instances_txt.zip -o assets/instances_txt.zip
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt -o assets/sam2.1_hiera_tiny.pt
python - <<'PYTHON'
import json
from pathlib import Path

manifest = json.loads(Path("src/manifest.json").read_text())
first_target = manifest["splits"]["train"][0]
smoke_manifest = {"splits": {"train": [first_target], "val": []}}
Path("src/results_smoke/manifest.json").write_text(json.dumps(smoke_manifest))
PYTHON
python src/fetch_kitti.py src/results_smoke/manifest.json src/assets/kitti --workers 4
(cd src && python run_experiment.py --smoke --output results_smoke)
```

The smoke test downloads 37 frames for the first development clip and writes the five Tiny baseline and restart variants to `src/results_smoke/summary_smoke.csv`.

### 3. Stage the full experiment inputs

Run from the repository root.

```bash
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt -o assets/sam2.1_hiera_large.pt
python src/fetch_kitti.py src/manifest.json src/assets/kitti
```

The fetch command downloads the frame ranges listed in [`src/manifest.json`](src/manifest.json), which covers 20 development targets and 40 held-out targets across 33 validation clips. These frames are sufficient for the evaluation scripts. To train LoRA, also extract the complete left-camera training archive from the [KITTI-MOTS downloads](https://www.vision.rwth-aachen.de/page/mots) and place the sequence folders from `training/image_02/` directly under `src/assets/kitti/`. Training uses sequences `0000, 0001, 0003, 0004, 0005, 0009, 0011, 0012, 0020`. Checkpoint selection uses `0015, 0019`.

```text
assets/
├── instances_txt.zip
├── sam2.1_hiera_tiny.pt
└── sam2.1_hiera_large.pt
src/
├── manifest.json
└── assets/
    └── kitti/
        └── 0000/
            └── 000117.png
```

TorchVision and Ultralytics fetch the pretrained detector weights on first use. Faster R-CNN and YOLO11x write their detection caches under `src/assets/`.

### 4. Run the main experiments

Run the Tiny baseline and Path 1 evaluation.

```bash
cd src
python run_experiment.py --main-only
python run_path1_system.py
```

For Path 2 training, also cache Faster R-CNN boxes at eligible rollout start frames. The training script uses a real detector box with 50% probability when a matching cached box is available. From `src/`, run the following after staging the full training sequences.

```bash
python - <<'PYTHON'
from pathlib import Path

import torch

from evaluation import read_annotations
from run_experiment import DetectorCache
from train_sam2_large_temporal_lora import build_clip_pool

sequences = ("0000", "0001", "0003", "0004", "0005", "0009", "0011", "0012", "0020")
rgb = Path("assets/kitti")
cache = Path("assets/detector")
annotations = read_annotations(Path("../assets/instances_txt.zip"))
clips = build_clip_pool(annotations, sequences, rgb, cache)
start_frames = sorted({(clip["seq"], clip["frames"][0]) for clip in clips})
assert start_frames, "No training clips found. Check src/assets/kitti."
with torch.inference_mode():
    detector = DetectorCache(cache, rgb)
    for sequence, frame in start_frames:
        detector.read(sequence, frame)
PYTHON

python train_sam2_large_temporal_lora.py
python eval_path2_temporal_lora.py --ckpt results_temporal_lora/sam2.1_hiera_large_kitti_temporal_lora_best.pt
```

Use the best merged checkpoint for the reported evaluation. If no epoch beats the frozen model on the checkpoint-selection sequences, training saves a `_last.pt` checkpoint instead. The evaluation writes results for Path 2, Path 1+2, and the temporal LoRA oracle to `results_temporal_lora/summary_path2.csv`. Compare mean IoU and initialization recall with the [archived CSV summaries](results_summary/).

---

## Acknowledgments
Built for **ROB 535 (Self-Driving Cars)** at the University of Michigan using [SAM 2.1](https://github.com/facebookresearch/sam2), [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), TorchVision Faster R-CNN, and the [KITTI-MOTS](https://www.vision.rwth-aachen.de/page/mots) benchmark.
