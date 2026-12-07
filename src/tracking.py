"""Frozen detector prompts and fresh SAM2 segments for the three comparison methods."""

from dataclasses import asdict, dataclass
import time

import numpy as np
import torch

from evaluation import assign, box_for_mask, box_overlaps, label_detections, mask_iou


@dataclass(frozen=True)
class Gate:
    name: str
    confidence: float
    overlap: float
    margin: float


GATES = (
    Gate("loose", 0.55, 0.30, 0.05),
    Gate("medium", 0.65, 0.45, 0.10),
    Gate("strict", 0.75, 0.60, 0.15),
)


@dataclass(frozen=True)
class Detections:
    boxes: list
    scores: list
    seconds: float


def synchronized_time():
    torch.cuda.synchronize()
    return time.perf_counter()


def fresh_segment(predictor, prototype, boxes, frame, features):
    # All segments share the immutable decoded frames. Each starts with empty
    # object, prompt, and memory state, with only this frame's image features.
    state = {
        key: value.copy() if isinstance(value, dict) else value
        for key, value in prototype.items()
    }
    state["cached_features"] = features
    for track, box in boxes.items():
        predictor.add_new_points_or_box(state, frame_idx=frame, obj_id=track, box=np.asarray(box))
    return state


def propagate_frame(predictor, states, frame, features):
    masks = {}
    for state in states:
        state["cached_features"] = features
        predictions = predictor.propagate_in_video(state, start_frame_idx=frame, max_frame_num_to_track=0)
        index, tracks, logits = next(predictions)
        predictions.close()
        assert index == frame
        masks.update(zip(tracks, logits[:, 0], strict=True))
        features = state["cached_features"]
    return masks, features


def correction_matches(masks, detections, gate):
    if not masks or not detections.boxes:
        return {}
    ids = list(masks)
    predictions = (torch.stack([masks[track] for track in ids]) > 0).cpu().numpy()
    overlaps = box_overlaps([box_for_mask(mask) for mask in predictions], detections.boxes)
    accepted = {}
    for row, column in assign(overlaps, minimum=0).items():
        value = overlaps[row, column]
        rivals = np.delete(overlaps[row], column)
        margin = value - rivals.max(initial=0)
        if gate is not None and (
            detections.scores[column] < gate.confidence or value < gate.overlap or margin < gate.margin
        ):
            continue
        accepted[ids[row]] = column
    return accepted


def apply_restarts(predictor, prototype, states, frame, features, boxes):
    next_states = []
    for state in states:
        current = set(state["obj_ids"])
        if current.issubset(boxes):
            continue
        for track in current.intersection(boxes):
            predictor.remove_object(state, track, strict=True, need_output=False)
        next_states.append(state)
    restarted = fresh_segment(predictor, prototype, boxes, frame, features)
    predictions, _ = propagate_frame(predictor, [restarted], frame, restarted["cached_features"])
    return [*next_states, restarted], predictions


def track_clip(predictor, prototype, labels, detections, method, period, gate, input_seconds):
    oracle = method.startswith("oracle")
    periodic = method in ("b", "c", "oracle_b")
    if oracle:
        prompts = labels.references[0]
        identities = {track: track for track in prompts}
    else:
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
        if frame and periodic and frame % period == 0:
            references = labels.references.get(frame, {})
            if oracle:
                boxes = {track: references[track] for track in masks if track in references}
            else:
                candidates = detections[frame]
                accepted = correction_matches(masks, candidates, gate)
                boxes = {track: candidates.boxes[index] for track, index in accepted.items()}
                eval_start = time.perf_counter()
                matched = label_detections(candidates.boxes, references)
                corrections.extend(
                    {"frame": frame, "track": track, "initial_gt": identities.get(track),
                     "candidate_gt": matched.get(index)} for track, index in accepted.items()
                )
                scoring_seconds += time.perf_counter() - eval_start
            if boxes:
                states, restarted = apply_restarts(predictor, prototype, states, frame, features, boxes)
                masks.update(restarted)
                if oracle:
                    corrections.extend(
                        {"frame": frame, "track": track, "initial_gt": track, "candidate_gt": track}
                        for track in boxes
                    )
        for obj, (truth, valid) in labels.truth.get(frame, {}).items():
            track = track_by_target.get(obj)
            prediction = (masks[track] > 0).cpu().numpy() if track in masks else None
            eval_start = time.perf_counter()
            target_ious[obj][frame] = mask_iou(prediction, truth, valid)
            scoring_seconds += time.perf_counter() - eval_start
        features = {}
    segmentation_seconds = input_seconds + max(0.0, synchronized_time() - start - scoring_seconds)
    detection_seconds = 0 if oracle else (
        sum(det.seconds for det in detections.values()) if periodic else detections[0].seconds
    )
    return {
        "method": method,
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
