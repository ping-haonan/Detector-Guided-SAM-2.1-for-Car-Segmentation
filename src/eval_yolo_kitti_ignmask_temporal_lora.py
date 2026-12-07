"""Evaluate Dual-End Domain Adaptation:
Ignore-Masked KITTI-FT YOLO11x-1280 (conf=0.10, single detector, 39/40 recall, 67 FP)
+ Multi-Frame Temporal LoRA SAM2.1-Large on all 33 held-out val clips (40 targets).
"""

import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from ultralytics import YOLO
from sam2.build_sam import build_sam2_video_predictor

from evaluation import box_overlaps, boxes_for_labels, read_annotations
from run_experiment import aggregate, compute_clips, write_summary
from tracking import Detections, synchronized_time


class YOLOKittiFTCache:
    def __init__(self, weights: Path, rgb_root: Path, imgsz: int = 1280, conf: float = 0.10, iou: float = 0.60):
        self.model = YOLO(str(weights))
        self.rgb = rgb_root
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self._cache = {}

    def read(self, sequence: str, frame: int) -> Detections:
        key = (sequence, frame)
        if key in self._cache:
            return self._cache[key]
        img_p = str(self.rgb / sequence / f"{frame:06d}.png")
        t0 = synchronized_time()
        res = self.model.predict(img_p, imgsz=self.imgsz, conf=self.conf, iou=self.iou, verbose=False)[0]
        dt = synchronized_time() - t0
        boxes = res.boxes.xyxy.cpu().numpy().tolist() if len(res.boxes) else []
        scores = res.boxes.conf.cpu().numpy().tolist() if len(res.boxes) else []
        det = Detections(boxes, scores, dt)
        self._cache[key] = det
        return det


def main():
    torch.set_num_threads(4)
    pilot_root = Path("..")
    splits = json.loads(Path("manifest.json").read_text())["splits"]
    annotations = read_annotations(pilot_root / "assets/instances_txt.zip")
    rgb_root = Path("assets/kitti")
    jpeg_cache = Path(tempfile.mkdtemp(prefix="rob535-dual-ft-"))
    out_dir = Path("results_yolo_kitti_ignmask")
    val_dir = out_dir / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)

    det = YOLOKittiFTCache(
        out_dir / "runs/yolo11x_kitti_ignmask/weights/best.pt",
        rgb_root, imgsz=1280, conf=0.10, iou=0.60,
    )
    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        "results_temporal_lora/sam2.1_hiera_large_kitti_temporal_lora_best.pt",
        device="cuda", apply_postprocessing=False,
    )

    t0 = time.perf_counter()
    recs = compute_clips(
        splits["val"],
        [("yolo_kitti_ignmask_temporal_lora_large_a", "a", 10, None)],
        val_dir, annotations, predictor, det, jpeg_cache,
    )["yolo_kitti_ignmask_temporal_lora_large_a"]

    agg = aggregate(recs, 10)

    # Compute exact subgroups
    small_keys, neighbor_keys, visgap_keys = set(), set(), set()
    for t in splits["val"]:
        seq, obj, s, e = t["seq"], t["obj"], t["start"], t["end"]
        key = f"{seq}_{s:06d}_{e:06d}/id={obj}"
        b0 = t["initial_box_xyxy"]
        if (b0[2] - b0[0]) * (b0[3] - b0[1]) < 4096:
            small_keys.add(key)
        vis = [f for f in range(s, e + 1) if f in annotations[seq] and obj in annotations[seq][f].cars]
        if len(vis) >= 2 and max(vis[i+1] - vis[i] for i in range(len(vis)-1)) > 1:
            visgap_keys.add(key)
        fr0 = annotations[seq].get(s)
        if fr0 and len(fr0.cars) > 1:
            bmap = boxes_for_labels(fr0.cars)
            if obj in bmap:
                others = [b for o, b in bmap.items() if o != obj]
                if others and float(box_overlaps([bmap[obj]], others).max()) >= 0.05:
                    neighbor_keys.add(key)

    pm = {}
    for c in recs:
        key = f"{c['sequence']}_{c['start_frame']:06d}_{c['end_frame']:06d}"
        for t in c["targets"]:
            ious = list(t["frame_ious"].values())
            pm[f"{key}/id={t['id']}"] = float(np.mean(ious)) if ious else 0.0
    sm = float(np.mean([pm[k] for k in small_keys if k in pm]))
    nb = float(np.mean([pm[k] for k in neighbor_keys if k in pm]))
    vg = float(np.mean([pm[k] for k in visgap_keys if k in pm]))

    row = dict(variant="yolo_kitti_ignmask_temporal_lora_large_a", k=10, small_iou=sm, neighbor_iou=nb, visgap_iou=vg, **agg)
    write_summary(out_dir, "summary_dual_ft", [row])
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s:")
    print(f"  mean_iou={agg['mean_target_iou']:.4f} init_iou={agg['mean_iou_initialized']:.4f} recall={agg['initialization_recall']:.4f} fp={agg['false_positive_tracks']} ms/f={agg['end_to_end_ms_per_frame']:.1f}")
    print(f"  Small(34)={sm:.4f} | Neighbor(16)={nb:.4f} | VisGap(5)={vg:.4f}")


if __name__ == "__main__":
    main()
