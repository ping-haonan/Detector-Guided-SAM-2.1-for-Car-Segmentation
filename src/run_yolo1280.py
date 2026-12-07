"""High-resolution YOLO11x (imgsz=1280, conf=0.25) with SAM2.1-Tiny and SAM2.1-Large + Band Gate."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import torch
from ultralytics import YOLO
from sam2.build_sam import build_sam2_video_predictor

from evaluation import read_annotations
from run_experiment import aggregate, compute_clips, write_json, write_summary
from run_band_gate import BandGate, compute_clips_band
from tracking import Detections, synchronized_time


class YOLO11xHiResCache:
    """COCO-pretrained YOLO11x at native KITTI width (imgsz=1280, conf=0.25, class 2 = car)."""

    def __init__(self, output: Path, rgb: Path, imgsz: int = 1280, conf: float = 0.25):
        self.output = output
        self.rgb = rgb
        self.imgsz = imgsz
        self.conf = conf
        self.model = YOLO("yolo11x.pt")
        self.model.to("cuda")

    def read(self, sequence: str, frame: int) -> Detections:
        filename = f"{frame:06d}"
        path = self.output / sequence / f"{filename}.json"
        if path.exists():
            return Detections(**json.loads(path.read_text()))
        img_path = str(self.rgb / sequence / f"{filename}.png")
        start = synchronized_time()
        res = self.model.predict(
            img_path, classes=[2], imgsz=self.imgsz, conf=self.conf, verbose=False, device="cuda"
        )[0]
        elapsed = synchronized_time() - start
        boxes = res.boxes.xyxy.cpu().tolist() if len(res.boxes) else []
        scores = res.boxes.conf.cpu().tolist() if len(res.boxes) else []
        detection = Detections(boxes, scores, elapsed)
        write_json(path, asdict(detection))
        return detection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, default=Path(".."))
    parser.add_argument("--output", type=Path, default=Path("results_yolo1280"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    splits = json.loads(Path("manifest.json").read_text())["splits"]
    annotations = read_annotations(args.pilot_root / "assets/instances_txt.zip")
    jpeg_cache = Path(tempfile.mkdtemp(prefix="rob535-y1280-"))
    band_gate_k5 = BandGate("band_60_80", "restart", 0.75, 0.60, 0.80, 0.15)
    val_dir = args.output / "validation"

    with torch.inference_mode():
        yolo = YOLO11xHiResCache(Path("assets/detector_yolo11x_1280"), Path("assets/kitti"), imgsz=1280, conf=0.25)
        # Warm up YOLO11x at 1280
        _ = yolo.model.predict(str(Path("assets/kitti/0002/000025.png")), classes=[2], imgsz=1280, conf=0.25, verbose=False, device="cuda")

        print("=== Part 1: SAM2.1-Tiny + YOLO11x (1280, conf=0.25) ===", flush=True)
        tiny = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            str(args.pilot_root / "assets/sam2.1_hiera_tiny.pt"),
            device="cuda", apply_postprocessing=False,
        )
        tiny_a = compute_clips(splits["val"], [("yolo1280_tiny_a", "a", 10, None)], val_dir, annotations, tiny, yolo, jpeg_cache)
        tiny_b = compute_clips_band(splits["val"], [("yolo1280_tiny_band_k5", band_gate_k5, 5)], val_dir, annotations, tiny, yolo, jpeg_cache)
        del tiny
        torch.cuda.empty_cache()

        print("=== Part 2: SAM2.1-Large + YOLO11x (1280, conf=0.25) ===", flush=True)
        large = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_l.yaml",
            str(args.pilot_root / "assets/sam2.1_hiera_large.pt"),
            device="cuda", apply_postprocessing=False,
        )
        large_a = compute_clips(splits["val"], [("yolo1280_large_a", "a", 10, None)], val_dir, annotations, large, yolo, jpeg_cache)
        large_b = compute_clips_band(splits["val"], [("yolo1280_large_band_k5", band_gate_k5, 5)], val_dir, annotations, large, yolo, jpeg_cache)

        summary_k10 = [
            dict(variant="yolo1280_tiny_a", k=10, **aggregate(tiny_a["yolo1280_tiny_a"], 10)),
            dict(variant="yolo1280_large_a", k=10, **aggregate(large_a["yolo1280_large_a"], 10)),
        ]
        write_summary(args.output, "summary_yolo1280_k10", summary_k10)

        summary_k5 = [
            dict(variant="yolo1280_tiny_a_k5", k=5, **aggregate(tiny_a["yolo1280_tiny_a"], 5)),
            dict(variant="yolo1280_tiny_band_k5", k=5, **aggregate(tiny_b["yolo1280_tiny_band_k5"], 5)),
            dict(variant="yolo1280_large_a_k5", k=5, **aggregate(large_a["yolo1280_large_a"], 5)),
            dict(variant="yolo1280_large_band_k5", k=5, **aggregate(large_b["yolo1280_large_band_k5"], 5)),
        ]
        write_summary(args.output, "summary_yolo1280_k5", summary_k5)

    print("YOLO11x-1280 evaluation complete!", flush=True)


if __name__ == "__main__":
    main()
