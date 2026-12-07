"""Band-gated (upper-bound + drift-triggered) and memory-preserving SAM2 correction experiments."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image
import torch
from sam2.build_sam import build_sam2_video_predictor

from evaluation import ClipLabels, box_for_mask, box_overlaps, label_detections, mask_iou, read_annotations
from run_experiment import DetectorCache, aggregate, group_tracks, stage_clip, write_json, write_summary
from tracking import apply_restarts, fresh_segment, propagate_frame, synchronized_time


@dataclass(frozen=True)
class BandGate:
    name: str
    mode: str  # "restart" or "inplace"
    confidence: float
    min_overlap: float
    max_overlap: float
    margin: float


BAND_GATES = (
    BandGate("restart_band_60_80", "restart", 0.75, 0.60, 0.80, 0.15),
    BandGate("restart_band_45_80", "restart", 0.75, 0.45, 0.80, 0.15),
    BandGate("inplace_strict_no_upper", "inplace", 0.75, 0.60, 1.01, 0.15),
    BandGate("inplace_band_60_80", "inplace", 0.75, 0.60, 0.80, 0.15),
    BandGate("inplace_band_45_80", "inplace", 0.75, 0.45, 0.80, 0.15),
)


def hungarian_maximize(weights, minimum=0.0):
    """Exact maximum-weight 1-to-1 bipartite matching (Kuhn-Munkres) in pure Python/NumPy."""
    weights = np.asarray(weights, dtype=np.float64)
    if weights.size == 0:
        return {}
    rows, cols = weights.shape
    transposed = False
    if rows > cols:
        weights = weights.T
        rows, cols = cols, rows
        transposed = True
    # Filter edges below minimum by setting them to 0
    valid = np.where(weights >= minimum, np.maximum(weights, 0.0), 0.0)
    max_val = float(valid.max()) if valid.size else 0.0
    if max_val <= 0.0:
        return {}
    # Convert maximization to minimization on non-negative costs
    cost = max_val - valid
    u = np.zeros(rows + 1, dtype=np.float64)
    v = np.zeros(cols + 1, dtype=np.float64)
    p = np.zeros(cols + 1, dtype=np.int64)
    way = np.zeros(cols + 1, dtype=np.int64)
    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = {}
    for j in range(1, cols + 1):
        if p[j] > 0:
            r, c = int(p[j] - 1), int(j - 1)
            if valid[r, c] > 0.0:
                if transposed:
                    pairs[c] = r
                else:
                    pairs[r] = c
    return pairs


def band_correction_matches(masks, detections, gate: BandGate):
    if not masks or not detections.boxes:
        return {}
    ids = list(masks)
    predictions = (torch.stack([masks[track] for track in ids]) > 0).cpu().numpy()
    overlaps = box_overlaps([box_for_mask(mask) for mask in predictions], detections.boxes)
    matched = hungarian_maximize(overlaps, minimum=0.0)
    accepted = {}
    for row, column in matched.items():
        value = float(overlaps[row, column])
        rivals = np.delete(overlaps[row], column)
        margin = value - float(rivals.max(initial=0.0))
        if (
            detections.scores[column] < gate.confidence
            or value < gate.min_overlap
            or value > gate.max_overlap
            or margin < gate.margin
        ):
            continue
        accepted[ids[row]] = column
    return accepted


def track_clip_band(predictor, prototype, labels, detections, gate, period, input_seconds):
    """Run init-only (gate is None), band-gated restart, or band-gated in-place refinement."""
    prompts = dict(enumerate(detections[0].boxes))
    identities = label_detections(detections[0].boxes, labels.references[0])
    track_by_target = {obj: track for track, obj in identities.items()}
    target_ious = {obj: {} for obj in labels.targets}
    corrections = []
    scoring_seconds = 0.0
    start = synchronized_time()
    states = []
    features = prototype["cached_features"].copy()
    if prompts:
        states.append(fresh_segment(predictor, prototype, prompts, 0, features))
        features = states[0]["cached_features"]
    for frame in range(prototype["num_frames"]):
        masks, features = propagate_frame(predictor, states, frame, features)
        if gate is not None and frame and frame % period == 0:
            references = labels.references.get(frame, {})
            candidates = detections[frame]
            accepted = band_correction_matches(masks, candidates, gate)
            boxes = {track: candidates.boxes[index] for track, index in accepted.items()}
            eval_start = time.perf_counter()
            matched = label_detections(candidates.boxes, references)
            corrections.extend(
                {"frame": frame, "track": track, "initial_gt": identities.get(track),
                 "candidate_gt": matched.get(index)}
                for track, index in accepted.items()
            )
            scoring_seconds += time.perf_counter() - eval_start
            if boxes:
                if gate.mode == "restart":
                    states, restarted = apply_restarts(predictor, prototype, states, frame, features, boxes)
                    masks.update(restarted)
                elif gate.mode == "inplace":
                    # Single state preserves full temporal memory bank
                    state = states[0]
                    state["cached_features"] = features
                    out_obj_ids = None
                    out_mask_logits = None
                    for track, box in boxes.items():
                        _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
                            state, frame_idx=frame, obj_id=track, box=np.asarray(box)
                        )
                    if out_obj_ids is not None:
                        for tid, logit in zip(out_obj_ids, out_mask_logits[:, 0], strict=True):
                            if tid in boxes:
                                masks[tid] = logit
                else:
                    raise ValueError(f"Unknown gate mode: {gate.mode}")
        for obj, (truth, valid) in labels.truth.get(frame, {}).items():
            track = track_by_target.get(obj)
            prediction = (masks[track] > 0).cpu().numpy() if track in masks else None
            eval_start = time.perf_counter()
            target_ious[obj][frame] = mask_iou(prediction, truth, valid)
            scoring_seconds += time.perf_counter() - eval_start
        features = {}
    segmentation_seconds = input_seconds + max(0.0, synchronized_time() - start - scoring_seconds)
    detection_seconds = (
        sum(det.seconds for det in detections.values()) if gate is not None else detections[0].seconds
    )
    return {
        "method": gate.name if gate is not None else "a",
        "period": period,
        "gate": asdict(gate) if gate is not None else None,
        "frames": prototype["num_frames"],
        "targets": [
            {"id": obj, "initialized": obj in track_by_target, "frame_ious": target_ious[obj]}
            for obj in labels.targets
        ],
        "first_frame_tracks": len(prompts),
        "false_positive_tracks": len(prompts) - len(identities),
        "corrections": corrections,
        "segmentation_seconds": segmentation_seconds,
        "detector_seconds": detection_seconds,
        "end_to_end_seconds": segmentation_seconds + detection_seconds,
    }


def compute_clips_band(tracks, variants, output, annotations, predictor, detector, jpeg_cache):
    records = {variant[0]: [] for variant in variants}
    groups = group_tracks(tracks)
    for count, ((sequence, start, end), targets) in enumerate(groups.items(), 1):
        key = f"{sequence}_{start:06d}_{end:06d}"
        labels = None
        prototype = None
        with tempfile.TemporaryDirectory(prefix="rob535-band-") as directory:
            for name, gate, period in variants:
                path = output / name / f"{key}.json"
                if path.exists():
                    records[name].append(json.loads(path.read_text()))
                    continue
                steps = range(0, end - start + 1, period) if gate is not None else (0,)
                detections = {i: detector.read(sequence, start + i) for i in steps}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if prototype is None:
                        stage_clip(detector.rgb, jpeg_cache, Path(directory), sequence, start, end)
                        labels = ClipLabels(annotations[sequence], start, end, targets)
                        begin = synchronized_time()
                        prototype = predictor.init_state(directory, offload_video_to_cpu=True)
                        input_seconds = synchronized_time() - begin
                    result = track_clip_band(predictor, prototype, labels, detections, gate, period, input_seconds)
                result.update(sequence=sequence, start_frame=start, end_frame=end)
                write_json(path, result)
                records[name].append(result)
                print(
                    f"{output.name} {count}/{len(groups)} {key} {name}: "
                    f"{result['end_to_end_seconds']:.2f}s, {len(result['corrections'])} corrections",
                    flush=True,
                )
    return records


def summarize(variants, period):
    return [dict(variant=name, k=period, **aggregate(results, period)) for name, results in variants.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, default=Path(".."))
    parser.add_argument("--output", type=Path, default=Path("results_band_gate"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    # Quick Hungarian sanity check
    w = np.array([[0.9, 0.85], [0.85, 0.0]])
    assert hungarian_maximize(w) == {0: 1, 1: 0}, "Hungarian optimality check failed!"

    splits = json.loads(Path("manifest.json").read_text())["splits"]
    annotations = read_annotations(args.pilot_root / "assets/instances_txt.zip")
    jpeg_cache = Path(tempfile.mkdtemp(prefix="rob535-band-jpegs-"))

    with torch.inference_mode():
        detector = DetectorCache(Path("assets/detector"), Path("assets/kitti"))
        predictor = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            str(args.pilot_root / "assets/sam2.1_hiera_tiny.pt"),
            device="cuda", apply_postprocessing=False,
        )
        context = (annotations, predictor, detector, jpeg_cache)

        # 1. Development set tuning (K=10)
        dev_variants = [("a_dev", None, 10)] + [(g.name, g, 10) for g in BAND_GATES]
        dev_records = compute_clips_band(splits["train"], dev_variants, args.output / "development", *context)
        dev_summaries = summarize(dev_records, 10)
        write_summary(args.output, "summary_development", dev_summaries)

        # Select best restart band gate and best inplace band gate on dev
        restart_rows = [r for r in dev_summaries if r["variant"].startswith("restart_")]
        inplace_rows = [r for r in dev_summaries if r["variant"].startswith("inplace_")]
        best_restart_row = max(restart_rows, key=lambda r: (r["mean_target_iou"], -r["wrong_car_assignments"], -r["restarts"]))
        best_inplace_row = max(inplace_rows, key=lambda r: (r["mean_target_iou"], -r["wrong_car_assignments"], -r["restarts"]))
        best_restart = next(g for g in BAND_GATES if g.name == best_restart_row["variant"])
        best_inplace = next(g for g in BAND_GATES if g.name == best_inplace_row["variant"])
        strict_inplace = next(g for g in BAND_GATES if g.name == "inplace_strict_no_upper")

        write_json(args.output / "gate_selection.json", dict(
            best_restart=asdict(best_restart),
            best_inplace=asdict(best_inplace),
            development=dev_summaries,
        ))
        print(f"Selected best_restart: {asdict(best_restart)}", flush=True)
        print(f"Selected best_inplace: {asdict(best_inplace)}", flush=True)

        # 2. Held-out validation across K=10, K=5, K=20
        val_dir = args.output / "validation"
        val_rows_main = []
        val_rows_sens = []
        selected = [
            ("restart_band", best_restart),
            ("inplace_band", best_inplace),
        ]
        pass

        for period in (10, 5):
            variants = [(f"{label}_k{period}", gate, period) for label, gate in selected]
            records = compute_clips_band(splits["val"], variants, val_dir, *context)
            rows = summarize(records, period)
            if period == 10:
                val_rows_main.extend(rows)
                write_summary(args.output, "summary_validation_k10", val_rows_main)
            else:
                val_rows_sens.extend(rows)
                write_summary(args.output, "summary_validation_sensitivity", val_rows_sens)

    print(f"Done! Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
