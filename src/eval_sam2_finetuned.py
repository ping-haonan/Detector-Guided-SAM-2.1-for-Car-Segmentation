"""Evaluate the noise-box-prompted fine-tuned SAM2.1-Tiny checkpoint on the 40 held-out val targets."""

import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor

from evaluation import ClipLabels, read_annotations
from run_experiment import DetectorCache, aggregate, compute_clips, summarize, write_summary
from run_band_gate import BandGate, compute_clips_band
from tracking import GATES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, default=Path(".."))
    parser.add_argument("--checkpoint", type=Path, default=Path("results_lora_decoder/sam2.1_hiera_tiny_kitti_noise_lora_best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results_lora_decoder"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    splits = json.loads(Path("manifest.json").read_text())["splits"]
    annotations = read_annotations(args.pilot_root / "assets/instances_txt.zip")
    jpeg_cache = Path(tempfile.mkdtemp(prefix="rob535-lora-eval-"))

    strict_gate = next(g for g in GATES if g.name == "strict")
    band_gate_k5 = BandGate("lora_restart_band_k5", "restart", 0.75, 0.60, 0.80, 0.15)

    with torch.inference_mode():
        detector = DetectorCache(Path("assets/detector"), Path("assets/kitti"))
        predictor = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            str(args.checkpoint),
            device="cuda",
            apply_postprocessing=False,
        )
        context = (annotations, predictor, detector, jpeg_cache)

        # 1. Main K=10 protocol: a, c (strict), oracle_a
        val_dir = args.output / "validation"
        main_variants = [
            ("lora_a", "a", 10, None),
            ("lora_c", "c", 10, strict_gate),
            ("lora_oracle_a", "oracle_a", 10, None),
        ]
        main_records = compute_clips(splits["val"], main_variants, val_dir, *context)
        main_summary = summarize(main_records, 10)
        write_summary(args.output, "summary_validation_k10", main_summary)

        # 2. K=5 protocol: lora_a (re-scored at K=5) + lora_restart_band_k5
        band_records = compute_clips_band(
            splits["val"],
            [("lora_restart_band_k5", band_gate_k5, 5)],
            val_dir,
            *context,
        )
        k5_summary = [
            dict(variant="lora_a_k5", k=5, **aggregate(main_records["lora_a"], 5)),
            dict(variant="lora_restart_band_k5", k=5, **aggregate(band_records["lora_restart_band_k5"], 5)),
        ]
        write_summary(args.output, "summary_validation_k5", k5_summary)

    print("Evaluation complete!", flush=True)


if __name__ == "__main__":
    main()
