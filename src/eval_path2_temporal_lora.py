"""Evaluate Path 2 (Multi-Frame Temporal LoRA on SAM2.1-Large) and Path 1+2 Fusion
on the full 33 held-out validation clips (40 targets), with Early/Mid/Late & subgroup diagnostics.
"""

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor

from evaluation import read_annotations
from run_experiment import DetectorCache, aggregate, compute_clips, write_summary
from run_yolo1280 import YOLO11xHiResCache
from run_path1_system import DualDetectorFusionCache


def load_records(folder: Path):
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def frame_horizon_stats(records):
    buckets = {"f0": [], "f1_5": [], "f6_30": [], "f31_plus": []}
    for clip in records:
        for t in clip["targets"]:
            if not t["initialized"]:
                continue
            for f_str, iou in t["frame_ious"].items():
                f = int(f_str)
                if f == 0:
                    buckets["f0"].append(iou)
                elif 1 <= f <= 5:
                    buckets["f1_5"].append(iou)
                elif 6 <= f <= 30:
                    buckets["f6_30"].append(iou)
                else:
                    buckets["f31_plus"].append(iou)
    return {k: (float(np.mean(v)) if v else 0.0, len(v)) for k, v in buckets.items()}


def per_target_map(records):
    out = {}
    for clip in records:
        key = f"{clip['sequence']}_{clip['start_frame']:06d}_{clip['end_frame']:06d}"
        for t in clip["targets"]:
            ious = list(t["frame_ious"].values())
            out[f"{key}/id={t['id']}"] = (float(np.mean(ious)) if ious else 0.0, t["initialized"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, default=Path(".."))
    parser.add_argument("--ckpt", type=Path, default=Path("results_temporal_lora/sam2.1_hiera_large_kitti_temporal_lora_best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results_temporal_lora"))
    args = parser.parse_args()

    torch.set_num_threads(4)
    splits = json.loads(Path("manifest.json").read_text())["splits"]
    annotations = read_annotations(args.pilot_root / "assets/instances_txt.zip")
    rgb_root = Path("assets/kitti")
    jpeg_cache = Path(tempfile.mkdtemp(prefix="rob535-p2-"))
    val_dir = args.output / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)

    frcnn = DetectorCache(Path("assets/detector"), rgb_root)
    yolo1280 = YOLO11xHiResCache(Path("assets/detector_yolo11x_1280"), rgb_root, imgsz=1280, conf=0.25)
    fusion = DualDetectorFusionCache(frcnn, yolo1280, match_iou=0.50, yolo_unmatched_conf=0.50)
    fusion.rgb = rgb_root

    print(f"Loading Temporal LoRA checkpoint: {args.ckpt}", flush=True)
    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        str(args.ckpt),
        device="cuda",
        apply_postprocessing=False,
    )

    t0 = time.perf_counter()
    print("=== [1/2] Evaluating Temporal LoRA + FRCNN & Oracle (40 val targets) ===", flush=True)
    rec_frcnn = compute_clips(
        splits["val"],
        [
            ("temporal_lora_frcnn_large_a", "a", 10, None),
            ("temporal_lora_oracle_large_a", "oracle_a", 10, None),
        ],
        val_dir, annotations, predictor, frcnn, jpeg_cache,
    )
    print(f"  done in {time.perf_counter()-t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    print("=== [2/2] Evaluating Path 1+2 Fusion (Dual-Detector Fusion + Temporal LoRA, 40 val targets) ===", flush=True)
    rec_fusion = compute_clips(
        splits["val"],
        [
            ("temporal_lora_fusion_large_a", "a", 10, None),
        ],
        val_dir, annotations, predictor, fusion, jpeg_cache,
    )
    print(f"  done in {time.perf_counter()-t1:.1f}s", flush=True)

    all_recs = {
        "temporal_lora_frcnn_large_a": rec_frcnn["temporal_lora_frcnn_large_a"],
        "temporal_lora_fusion_large_a": rec_fusion["temporal_lora_fusion_large_a"],
        "temporal_lora_oracle_large_a": rec_frcnn["temporal_lora_oracle_large_a"],
    }

    summary_rows = []
    for name, recs in all_recs.items():
        agg = aggregate(recs, 10)
        summary_rows.append(dict(variant=name, k=10, **agg))
        print(
            f"SUMMARY {name}: mean_iou={agg['mean_target_iou']:.4f} "
            f"init_iou={agg['mean_iou_initialized']:.4f} "
            f"recall={agg['initialization_recall']:.4f} "
            f"small={agg['small_target_iou']:.4f} "
            f"neighbor={agg['crowded_neighbor_iou']:.4f} "
            f"visgap={agg['visibility_gap_iou']:.4f} "
            f"fp={agg['false_positive_tracks']} "
            f"ms/f={agg['end_to_end_ms_per_frame']:.1f}",
            flush=True,
        )
    write_summary(args.output, "summary_path2", summary_rows)

    # Diagnostic comparison vs Frozen Large baselines
    pairs = [
        ("FRCNN + Large A", Path("results_scheme_b/validation/frcnn_large_a"), "temporal_lora_frcnn_large_a"),
        ("Fusion + Large A", Path("results_path1/validation/fusion_large_a"), "temporal_lora_fusion_large_a"),
        ("Oracle + Large A", Path("results_scheme_b/validation/oracle_large_a"), "temporal_lora_oracle_large_a"),
    ]
    print("\n=== EARLY / MID / LATE HORIZON COMPARISON (Initialized Targets) ===", flush=True)
    for label, base_dir, new_name in pairs:
        if not base_dir.exists():
            continue
        base_recs = load_records(base_dir)
        new_recs = all_recs[new_name]
        bs = frame_horizon_stats(base_recs)
        ns = frame_horizon_stats(new_recs)
        print(f"[{label}]", flush=True)
        for bk in ("f0", "f1_5", "f6_30", "f31_plus"):
            bval, ncnt = bs[bk]
            nval, _ = ns[bk]
            print(f"  {bk:8s} (n={ncnt:4d}): frozen={bval:.4f} -> temporal_lora={nval:.4f} (delta={nval-bval:+.4f})", flush=True)

        bm = per_target_map(base_recs)
        nm = per_target_map(new_recs)
        deltas = []
        for k in bm:
            if bm[k][1] and nm[k][1]:
                deltas.append((nm[k][0] - bm[k][0], k, bm[k][0], nm[k][0]))
        deltas.sort(reverse=True)
        print("  Top 5 gains:", flush=True)
        for d, k, bv, nv in deltas[:5]:
            print(f"    {k}: {bv:.4f} -> {nv:.4f} ({d:+.4f})", flush=True)
        print("  Top 5 drops:", flush=True)
        for d, k, bv, nv in deltas[-5:]:
            print(f"    {k}: {bv:.4f} -> {nv:.4f} ({d:+.4f})", flush=True)

    print(f"\n=== ALL PATH 2 EVALUATIONS COMPLETE in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
