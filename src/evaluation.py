"""KITTI-MOTS reference boxes, assignment, and target-level mask scores."""

from dataclasses import dataclass
from pathlib import Path
import zipfile

import numpy as np
from pycocotools import mask as coco


def box_overlaps(left, right):
    left = np.asarray(left, dtype=np.float32).reshape(-1, 4)
    right = np.asarray(right, dtype=np.float32).reshape(-1, 4)
    upper = np.minimum(left[:, None, 2:], right[None, :, 2:])
    lower = np.maximum(left[:, None, :2], right[None, :, :2])
    intersection = np.maximum(upper - lower, 0).prod(axis=-1)
    union = (left[:, 2:] - left[:, :2]).prod(axis=-1)[:, None]
    union = union + (right[:, 2:] - right[:, :2]).prod(axis=-1)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def assign(overlaps, minimum):
    """Select the highest remaining overlap, one track and detection at a time."""
    remaining = overlaps.copy()
    pairs = {}
    for _ in range(min(remaining.shape)):
        row, column = np.unravel_index(remaining.argmax(), remaining.shape)
        value = remaining[row, column]
        if value <= 0 or value < minimum:
            break
        pairs[int(row)] = int(column)
        remaining[row, :] = -1
        remaining[:, column] = -1
    return pairs


def box_for_mask(mask):
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    if len(xs) == 0:
        return [0, 0, 0, 0]
    return [xs[0], ys[0], xs[-1] + 1, ys[-1] + 1]


def boxes_for_labels(labels):
    if not labels:
        return {}
    ids = list(labels)
    boxes = coco.toBbox([labels[i] for i in ids])
    boxes[:, 2:] += boxes[:, :2]
    return dict(zip(ids, boxes.astype(np.float32), strict=True))


@dataclass(frozen=True)
class Frame:
    cars: dict
    ignored: tuple


def read_annotations(path: Path):
    dataset = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.endswith(".txt"):
                continue
            frames = {}
            for line in archive.read(member).decode().splitlines():
                index, obj, kind, height, width, counts = line.split(maxsplit=5)
                index, obj, kind = int(index), int(obj), int(kind)
                if kind not in (1, 10):
                    continue
                cars, ignored = frames.setdefault(index, ({}, []))
                rle = {"size": [int(height), int(width)], "counts": counts.encode()}
                if kind == 1:
                    cars[obj] = rle
                else:
                    ignored.append(rle)
            dataset[Path(member).stem] = {
                index: Frame(cars, tuple(ignored)) for index, (cars, ignored) in frames.items()
            }
    return dataset


def label_detections(detections, references):
    ids = list(references)
    pairs = assign(box_overlaps(detections, list(references.values())), minimum=0.5)
    return {index: ids[column] for index, column in pairs.items()}


class ClipLabels:
    def __init__(self, frames, start, end, targets):
        self.references = {}
        self.targets = tuple(targets)
        self.truth = {}
        for relative, index in enumerate(range(start, end + 1)):
            frame = frames.get(index)
            if frame is None:
                continue
            self.references[relative] = boxes_for_labels(frame.cars)
            if relative == 0:
                continue
            valid = ~coco.decode(coco.merge(list(frame.ignored))).astype(bool) if frame.ignored else None
            for obj in targets:
                if obj in frame.cars:
                    gt = coco.decode(frame.cars[obj]).astype(bool)
                    if valid is not None:
                        gt &= valid
                    self.truth.setdefault(relative, {})[obj] = (gt, valid)


def mask_iou(prediction, truth, valid):
    if prediction is None:
        return 0.0
    if valid is not None:
        prediction &= valid
    union = int(np.count_nonzero(prediction | truth))
    return float(np.count_nonzero(prediction & truth) / union) if union else 0.0
