"""Path 1: SAM2.1-Large + Dual-Detector Fusion (YOLO11x-1280 + FRCNN) + Band Gate + Over-Seg & Occlusion Recovery."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor

from evaluation import ClipLabels, box_for_mask, box_overlaps, label_detections, mask_iou, read_annotations
from run_experiment import DetectorCache, aggregate, group_tracks, stage_clip, write_json, write_summary
from run_band_gate import BandGate, hungarian_maximize
from run_yolo1280 import YOLO11xHiResCache
from tracking import Detections, apply_restarts, fresh_segment, propagate_frame, synchronized_time


class DualDetectorFusionCache:
    """Fuse FRCNN (high recall on tiny cars) + YOLO11x-1280 (tighter boxes)."""

    def __init__(self, frcnn: DetectorCache, yolo: YOLO11xHiResCache, match_iou: float = 0.50, yolo_unmatched_conf: float = 0.50):
        self.frcnn = frcnn
        self.yolo = yolo
        self.match_iou = match_iou
        self.yolo_unmatched_conf = yolo_unmatched_conf

    def read(self, sequence: str, frame: int) -> Detections:
        df = self.frcnn.read(sequence, frame)
        dy = self.yolo.read(sequence, frame)
        sec = df.seconds + dy.seconds
        if not df.boxes and not dy.boxes:
            return Detections([], [], sec)
        if not df.boxes:
            keep = [i for i, s in enumerate(dy.scores) if s >= self.yolo_unmatched_conf]
            return Detections([dy.boxes[i] for i in keep], [dy.scores[i] for i in keep], sec)
        if not dy.boxes:
            return Detections(list(df.boxes), list(df.scores), sec)

        ovs = box_overlaps(df.boxes, dy.boxes)
        matched = hungarian_maximize(ovs, minimum=self.match_iou)
        used_y = set(matched.values())
        boxes, scores = [], []
        for fi, fbox in enumerate(df.boxes):
            if fi in matched:
                yi = matched[fi]
                # Use tighter YOLO11x-1280 box and max confidence
                boxes.append(dy.boxes[yi])
                scores.append(max(df.scores[fi], dy.scores[yi]))
            else:
                boxes.append(fbox)
                scores.append(df.scores[fi])
        for yi, ybox in enumerate(dy.boxes):
            if yi not in used_y and dy.scores[yi] >= self.yolo_unmatched_conf:
                boxes.append(ybox)
                scores.append(dy.scores[yi])
        return Detections(boxes, scores, sec)


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_inter_area(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def expand_box(b, scale=1.5):
    cx = 0.5 * (b[0] + b[2])
    cy = 0.5 * (b[1] + b[3])
    w = (b[2] - b[0]) * scale
    h = (b[3] - b[1]) * scale
    return [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]


def recovery_correction_matches(masks, detections, gate: BandGate, enable_recovery: bool,
                                last_valid_box: dict, last_valid_frame: dict, frame: int):
    if not masks or not detections.boxes:
        return {}, {}
    ids = list(masks)
    predictions = (torch.stack([masks[track] for track in ids]) > 0).cpu().numpy()
    pred_boxes = [box_for_mask(mask) for mask in predictions]
    pred_areas = [int(np.count_nonzero(mask)) for mask in predictions]

    # Visible tracks vs vanished tracks
    vis_indices = [i for i, a in enumerate(pred_areas) if a >= 20]
    van_indices = [i for i, a in enumerate(pred_areas) if a < 20]

    accepted = {}
    reasons = {}
    used_dets = set()

    if vis_indices:
        vis_boxes = [pred_boxes[i] for i in vis_indices]
        overlaps = box_overlaps(vis_boxes, detections.boxes)
        matched = hungarian_maximize(overlaps, minimum=0.0)
        for local_r, col in matched.items():
            row = vis_indices[local_r]
            track = ids[row]
            val = float(overlaps[local_r, col])
            rivals = np.delete(overlaps[local_r], col)
            margin = val - float(rivals.max(initial=0.0))
            conf = detections.scores[col]

            # Rule A: Standard Band Gate [0.60, 0.80]
            if conf >= gate.confidence and gate.min_overlap <= val <= gate.max_overlap and margin >= gate.margin:
                accepted[track] = col
                reasons[track] = "band"
                used_dets.add(col)
                continue

            # Rule B: Over-Segmentation / Mask-Bleed Containment Recovery
            if enable_recovery and conf >= 0.80 and 0.18 <= val < gate.min_overlap and margin >= 0.10:
                pbox = pred_boxes[row]
                dbox = detections.boxes[col]
                d_area = box_area(dbox)
                p_area = box_area(pbox)
                if d_area > 0 and p_area >= 1.8 * d_area:
                    containment = box_inter_area(pbox, dbox) / d_area
                    if containment >= 0.80:
                        accepted[track] = col
                        reasons[track] = "overseg"
                        used_dets.add(col)
                        continue

            # Mark high-overlap matched dets as used so vanished tracks don't steal them
            if val >= 0.30:
                used_dets.add(col)

    # Rule C: Post-Occlusion Re-Acquisition for vanished tracks
    if enable_recovery and van_indices:
        cand_dets = [j for j in range(len(detections.boxes)) if j not in used_dets and detections.scores[j] >= 0.75]
        if cand_dets:
            # Also exclude dets that strongly overlap any visible track
            if vis_indices:
                vis_boxes = [pred_boxes[i] for i in vis_indices]
                vis_ovs = box_overlaps(vis_boxes, [detections.boxes[j] for j in cand_dets])
                cand_dets = [j for k, j in enumerate(cand_dets) if float(vis_ovs[:, k].max(initial=0.0)) < 0.30]
        if cand_dets:
            eligible_van = [
                ids[i] for i in van_indices
                if ids[i] in last_valid_box and (frame - last_valid_frame[ids[i]]) <= 30
            ]
            if eligible_van:
                exp_boxes = [expand_box(last_valid_box[t], scale=1.6) for t in eligible_van]
                cand_boxes = [detections.boxes[j] for j in cand_dets]
                ovs = box_overlaps(exp_boxes, cand_boxes)
                matched_v = hungarian_maximize(ovs, minimum=0.30)
                for r, c in matched_v.items():
                    val = float(ovs[r, c])
                    rivals = np.delete(ovs[r], c)
                    margin = val - float(rivals.max(initial=0.0))
                    if margin >= 0.15:
                        track = eligible_van[r]
                        col = cand_dets[c]
                        accepted[track] = col
                        reasons[track] = "occlusion"
                        used_dets.add(col)

    return accepted, reasons


def track_clip_path1(predictor, prototype, labels, detections, gate, period, input_seconds, enable_recovery=False):
    prompts = dict(enumerate(detections[0].boxes))
    identities = label_detections(detections[0].boxes, labels.references[0])
    track_by_target = {obj: track for track, obj in identities.items()}
    target_ious = {obj: {} for obj in labels.targets}
    corrections = []
    reason_counts = {"band": 0, "overseg": 0, "occlusion": 0}
    last_valid_box = {t: list(b) for t, b in prompts.items()}
    last_valid_frame = {t: 0 for t in prompts}
    scoring_seconds = 0.0
    start = synchronized_time()
    states = []
    features = prototype["cached_features"].copy()
    if prompts:
        states.append(fresh_segment(predictor, prototype, prompts, 0, features))
        features = states[0]["cached_features"]
    for frame in range(prototype["num_frames"]):
        masks, features = propagate_frame(predictor, states, frame, features)
        # Update last_valid_box for visible tracks
        for track, logit in masks.items():
            m = (logit > 0).cpu().numpy()
            if int(np.count_nonzero(m)) >= 20:
                last_valid_box[track] = box_for_mask(m)
                last_valid_frame[track] = frame

        if gate is not None and frame and frame % period == 0:
            references = labels.references.get(frame, {})
            candidates = detections[frame]
            accepted, reasons = recovery_correction_matches(
                masks, candidates, gate, enable_recovery, last_valid_box, last_valid_frame, frame
            )
            boxes = {track: candidates.boxes[index] for track, index in accepted.items()}
            for r in reasons.values():
                reason_counts[r] = reason_counts.get(r, 0) + 1
            eval_start = time.perf_counter()
            matched = label_detections(candidates.boxes, references)
            corrections.extend(
                {"frame": frame, "track": track, "initial_gt": identities.get(track),
                 "candidate_gt": matched.get(index), "reason": reasons.get(track)}
                for track, index in accepted.items()
            )
            scoring_seconds += time.perf_counter() - eval_start
            if boxes:
                states, restarted = apply_restarts(predictor, prototype, states, frame, features, boxes)
                masks.update(restarted)
                for track, b in boxes.items():
                    last_valid_box[track] = list(b)
                    last_valid_frame[track] = frame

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
        "method": "path1",
        "period": period,
        "gate": asdict(gate) if gate is not None else None,
        "enable_recovery": enable_recovery,
        "reason_counts": reason_counts,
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


def compute_clips_path1(tracks, variants, output, annotations, predictor, rgb_root, jpeg_cache):
    records = {v[0]: [] for v in variants}
    groups = group_tracks(tracks)
    for count, ((sequence, start, end), targets) in enumerate(groups.items(), 1):
        key = f"{sequence}_{start:06d}_{end:06d}"
        labels = None
        prototype = None
        input_seconds = 0.0
        with tempfile.TemporaryDirectory(prefix="rob535-p1-") as directory:
            for name, det, gate, period, enable_recovery in variants:
                path = output / name / f"{key}.json"
                if path.exists():
                    records[name].append(json.loads(path.read_text()))
                    continue
                steps = range(0, end - start + 1, period) if gate is not None else (0,)
                detections = {i: det.read(sequence, start + i) for i in steps}
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    if prototype is None:
                        stage_clip(rgb_root, jpeg_cache, Path(directory), sequence, start, end)
                        labels = ClipLabels(annotations[sequence], start, end, targets)
                        begin = synchronized_time()
                        prototype = predictor.init_state(directory, offload_video_to_cpu=True)
                        input_seconds = synchronized_time() - begin
                    result = track_clip_path1(
                        predictor, prototype, labels, detections, gate, period, input_seconds, enable_recovery=enable_recovery
                    )
                result.update(method=name, sequence=sequence, start_frame=start, end_frame=end)
                write_json(path, result)
                records[name].append(result)
        if count % 10 == 0 or count == len(groups):
            print(f"[Path1] {count}/{len(groups)} clips done", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, default=Path(".."))
    parser.add_argument("--output", type=Path, default=Path("results_path1"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    splits = json.loads(Path("manifest.json").read_text())["splits"]
    annotations = read_annotations(args.pilot_root / "assets/instances_txt.zip")
    rgb_root = Path("assets/kitti")
    jpeg_cache = Path(tempfile.mkdtemp(prefix="rob535-path1-"))

    frcnn = DetectorCache(Path("assets/detector"), rgb_root)
    yolo1280 = YOLO11xHiResCache(Path("assets/detector_yolo11x_1280"), rgb_root, imgsz=1280, conf=0.25)
    fusion = DualDetectorFusionCache(frcnn, yolo1280, match_iou=0.50, yolo_unmatched_conf=0.50)

    large_ckpt = args.pilot_root / "assets/sam2.1_hiera_large.pt"
    predictor = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", str(large_ckpt), device="cuda", apply_postprocessing=False)
    band_gate = BandGate("band_60_80", "restart", 0.75, 0.60, 0.80, 0.15)

    variants = [
        ("frcnn_large_band_k5", frcnn, band_gate, 5, False),
        ("fusion_large_a", fusion, None, 10, False),
        ("fusion_large_band_k5", fusion, band_gate, 5, False),
        ("fusion_large_recovery_k5", fusion, band_gate, 5, True),
    ]

    t0 = time.perf_counter()
    records = compute_clips_path1(splits["val"], variants, args.output / "validation", annotations, predictor, rgb_root, jpeg_cache)
    wall = round(time.perf_counter() - t0, 1)

    summary_rows = []
    for name, _, _, period, _ in variants:
        agg = aggregate(records[name], period)
        rc = {"band": 0, "overseg": 0, "occlusion": 0}
        for c in records[name]:
            for k, v in c.get("reason_counts", {}).items():
                rc[k] = rc.get(k, 0) + v
        row = dict(variant=name, k=period, **agg)
        summary_rows.append(row)
        print(
            f"DONE {name}: mean_iou={agg['mean_target_iou']:.4f} "
            f"init_iou={agg['mean_iou_initialized']:.4f} "
            f"recall={agg['initialization_recall']:.4f} fp={agg['false_positive_tracks']} "
            f"restarts={agg['restarts']} wrong={agg['wrong_car_assignments']} reasons={rc}",
            flush=True,
        )

    write_summary(args.output, "summary_path1", summary_rows)
    print(f"=== ALL PATH 1 RUNS COMPLETE in {wall}s ===", flush=True)


if __name__ == "__main__":
    main()
