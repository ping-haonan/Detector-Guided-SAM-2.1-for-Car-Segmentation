"""Run the ROB 535 detector-guided SAM2 protocol on the fixed KITTI-MOTS manifest."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from sam2.build_sam import build_sam2_video_predictor

from evaluation import ClipLabels, read_annotations
from tracking import Detections, GATES, Gate, synchronized_time, track_clip


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class DetectorCache:
    def __init__(self, output, rgb):
        self.output = output
        self.rgb = rgb
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights).eval().to("cuda")
        self.transforms = weights.transforms()
        self.car = weights.meta["categories"].index("car")

    def read(self, sequence, frame):
        filename = f"{frame:06d}"
        path = self.output / sequence / f"{filename}.json"
        if path.exists():
            return Detections(**json.loads(path.read_text()))
        start = synchronized_time()
        with Image.open(self.rgb / sequence / f"{filename}.png") as image:
            pixels = self.transforms(image.convert("RGB")).to("cuda")
        prediction = self.model([pixels])[0]
        keep = (prediction["labels"] == self.car) & (prediction["scores"] >= 0.5)
        boxes = prediction["boxes"][keep].cpu().tolist()
        scores = prediction["scores"][keep].cpu().tolist()
        detection = Detections(boxes, scores, synchronized_time() - start)
        write_json(path, asdict(detection))
        return detection


def group_tracks(tracks):
    grouped = defaultdict(list)
    for track in tracks:
        grouped[(track["seq"], track["start"], track["end"])].append(track["obj"])
    return grouped


def stage_clip(rgb, jpeg_cache, folder, sequence, start, end):
    (jpeg_cache / sequence).mkdir(parents=True, exist_ok=True)
    for frame in range(start, end + 1):
        name = f"{frame:06d}"
        jpeg = jpeg_cache / sequence / f"{name}.jpg"
        if not jpeg.exists():
            with Image.open(rgb / sequence / f"{name}.png") as source:
                source.convert("RGB").save(jpeg, quality=100, subsampling=0)
        (folder / jpeg.name).symlink_to(jpeg)


def compute_clips(tracks, variants, output, annotations, predictor, detector, jpeg_cache):
    records = {variant[0]: [] for variant in variants}
    groups = group_tracks(tracks)
    for count, ((sequence, start, end), targets) in enumerate(groups.items(), 1):
        key = f"{sequence}_{start:06d}_{end:06d}"
        labels = None
        prototype = None
        with tempfile.TemporaryDirectory(prefix="rob535-clip-") as directory:
            for name, method, period, gate in variants:
                path = output / name / f"{key}.json"
                if path.exists():
                    records[name].append(json.loads(path.read_text()))
                    continue
                if method.startswith("oracle"):
                    detections = {}
                else:
                    steps = range(0, end - start + 1, period) if method in ("b", "c") else (0,)
                    detections = {i: detector.read(sequence, start + i) for i in steps}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if prototype is None:
                        stage_clip(detector.rgb, jpeg_cache, Path(directory), sequence, start, end)
                        labels = ClipLabels(annotations[sequence], start, end, targets)
                        begin = synchronized_time()
                        prototype = predictor.init_state(directory, offload_video_to_cpu=True)
                        input_seconds = synchronized_time() - begin
                    result = track_clip(predictor, prototype, labels, detections, method, period, gate, input_seconds)
                result.update(sequence=sequence, start_frame=start, end_frame=end)
                write_json(path, result)
                records[name].append(result)
                print(f"{output.name} {count}/{len(groups)} {key} {name}: "
                      f"{result['end_to_end_seconds']:.2f}s, {len(result['corrections'])} restarts", flush=True)
    return records


def mean(values):
    return float(np.mean(values)) if values else None


def aggregate(records, period):
    initialized = []
    scores = []
    missed = 0
    restarts = known = wrong = 0
    frames = sum(clip["frames"] for clip in records)
    for clip in records:
        for target in clip["targets"]:
            valid_frames = [score for frame, score in target["frame_ious"].items() if int(frame) % period != 0]
            if not valid_frames:
                raise ValueError(f"Target {target['id']} has no scored frames in {clip['sequence']}")
            value = float(np.mean(valid_frames))
            scores.append(value)
            if target["initialized"]:
                initialized.append(value)
            else:
                missed += 1
        for event in clip["corrections"]:
            restarts += 1
            if event["initial_gt"] is not None and event["candidate_gt"] is not None:
                known += 1
                wrong += event["initial_gt"] != event["candidate_gt"]
    return {
        "clips": len(records),
        "target_tracks": len(scores),
        "initialization_recall": len(initialized) / len(scores),
        "mean_iou_initialized": mean(initialized),
        "mean_target_iou": mean(scores),
        "missed_initializations": missed,
        "false_positive_tracks": sum(clip["false_positive_tracks"] for clip in records),
        "restarts": restarts,
        "restarts_with_known_identities": known,
        "wrong_car_assignments": wrong,
        "end_to_end_ms_per_frame": 1000 * sum(clip["end_to_end_seconds"] for clip in records) / frames,
    }


def write_summary(output, slug, summaries):
    write_json(output / f"{slug}.json", summaries)
    tmp = output / f"{slug}.csv.tmp"
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    tmp.replace(output / f"{slug}.csv")
    print(json.dumps(summaries, indent=2), flush=True)


def summarize(variants, period):
    return [dict(variant=name, k=period, **aggregate(results, period)) for name, results in variants.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, default=Path(".."))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run all methods on one development clip")
    args = parser.parse_args()
    if args.smoke and args.output == Path("results"):
        parser.error("Use a separate --output directory for --smoke")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("The experiment requires CUDA")
    splits = json.loads(Path("manifest.json").read_text())["splits"]
    annotations = read_annotations(args.pilot_root / "assets/instances_txt.zip")
    gpu = torch.cuda.get_device_name()
    jpeg_cache = Path(tempfile.mkdtemp(prefix="rob535-jpegs-"))
    write_json(args.output / "protocol.json", dict(
        gpu=gpu, torch=torch.__version__, detector_car_score=0.5, first_frame_match_iou=0.5,
        association="greedy one-to-one maximum positive box IoU",
        gate_margin="assigned box IoU minus highest competing detection IoU",
        gate_grid=[asdict(gate) for gate in GATES],
        scoring="annotated visible target frames excluding all scheduled prompt frames and ignore regions",
        latency="decoded clip initialization, measured detector calls, propagation, and restarts; "
                "excludes model loading, JPEG staging, evaluation, and result writing",
    ))
    print(f"Using {gpu}, {len(splits['train'])} dev targets and {len(splits['val'])} held-out targets", flush=True)
    with torch.inference_mode():
        detector = DetectorCache(Path("assets/detector"), Path("assets/kitti"))
        predictor = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            str(args.pilot_root / "assets/sam2.1_hiera_tiny.pt"),
            device="cuda", apply_postprocessing=False,
        )
        context = (annotations, predictor, detector, jpeg_cache)
        if args.smoke:
            records = compute_clips(splits["train"][:1], [
                ("a", "a", 10, None), ("b", "b", 10, None), ("c", "c", 10, GATES[1]),
                ("oracle_a", "oracle_a", 10, None), ("oracle_b", "oracle_b", 10, None),
            ], args.output / "smoke", *context)
            write_summary(args.output, "summary_smoke", summarize(records, 10))
            return
        config = args.output / "gate_selection.json"
        if config.exists():
            gate = Gate(**json.loads(config.read_text())["winner"])
        else:
            variants = [(gate.name, "c", 10, gate) for gate in GATES]
            dev = compute_clips(splits["train"], variants, args.output / "development", *context)
            summaries = summarize(dev, 10)
            winner = max(summaries, key=lambda row: (row["mean_target_iou"], -row["wrong_car_assignments"],
                                                      -row["restarts"]))
            gate = next(candidate for candidate in GATES if candidate.name == winner["variant"])
            write_json(config, dict(winner=asdict(gate), development=summaries))
            write_summary(args.output, "summary_development", summaries)
        print(f"Frozen gate: {asdict(gate)}", flush=True)

        main_variants = [
            ("a", "a", 10, None), ("b", "b", 10, None), ("c", "c", 10, gate),
            ("oracle_a", "oracle_a", 10, None), ("oracle_b", "oracle_b", 10, None),
        ]
        validation = args.output / "validation"
        primary = compute_clips(splits["val"], main_variants, validation, *context)
        write_summary(args.output, "summary_main", summarize(primary, 10))
        if not args.main_only:
            rows = []
            for period in (5, 20):
                variants = [(f"{method}_k{period}", method, period, gate if method == "c" else None)
                            for method in ("b", "c", "oracle_b")]
                extra = compute_clips(splits["val"], variants, validation, *context)
                comparison = dict(a=primary["a"], oracle_a=primary["oracle_a"])
                comparison.update({method: extra[f"{method}_k{period}"] for method in ("b", "c", "oracle_b")})
                rows.extend(summarize(comparison, period))
                write_summary(args.output, "summary_sensitivity", rows)
    print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
