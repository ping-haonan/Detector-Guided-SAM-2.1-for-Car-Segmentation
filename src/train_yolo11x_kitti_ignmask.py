"""Ignore-Masked KITTI-MOTS domain adaptation of YOLO11x (1280px, rect=True).
Masks out KITTI-MOTS `ignored` regions (unlabeled small/distant/edge cars) with neutral gray (114)
in training images so YOLO is never penalized for detecting small/edge cars.
"""

import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
from pycocotools import mask as coco
from ultralytics import YOLO

from evaluation import box_overlaps, boxes_for_labels, label_detections, read_annotations
from run_experiment import group_tracks


def export_ignore_masked_split(annotations, seqs, rgb_root: Path, img_out: Path, lbl_out: Path, mask_ignored: bool = True):
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    n_imgs, n_boxes, n_masked = 0, 0, 0
    for seq in seqs:
        seq_dir = rgb_root / seq
        if not seq_dir.exists():
            continue
        for img_path in sorted(seq_dir.glob("*.png")):
            f_idx = int(img_path.stem)
            fr = annotations[seq].get(f_idx)
            if fr is None:
                continue
            stem = f"{seq}_{f_idx:06d}"
            dst_img = img_out / f"{stem}.png"
            with Image.open(img_path) as im:
                W, H = im.size
                if not dst_img.exists():
                    if mask_ignored and fr.ignored:
                        arr = np.array(im.convert("RGB"))
                        ign = coco.decode(coco.merge(list(fr.ignored))).astype(bool)
                        arr[ign] = 114
                        Image.fromarray(arr).save(dst_img)
                        n_masked += 1
                    else:
                        os.symlink(img_path.resolve(), dst_img)
            lines = []
            if fr.cars:
                bmap = boxes_for_labels(fr.cars)
                for b in bmap.values():
                    x1, y1, x2, y2 = [float(v) for v in b]
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 2.0 or bh < 2.0:
                        continue
                    cx = max(0.0, min(1.0, (x1 + x2) * 0.5 / W))
                    cy = max(0.0, min(1.0, (y1 + y2) * 0.5 / H))
                    nw = max(1e-4, min(1.0, bw / W))
                    nh = max(1e-4, min(1.0, bh / H))
                    lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                    n_boxes += 1
            (lbl_out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_imgs += 1
    return n_imgs, n_boxes, n_masked


def main():
    out_dir = Path("results_yolo_kitti_ignmask").resolve()
    ds_dir = out_dir / "dataset"
    rgb_root = Path("assets/kitti").resolve()
    annotations = read_annotations(Path("../assets/instances_txt.zip"))

    fit_seqs = ["0000", "0001", "0003", "0004", "0005", "0009", "0011", "0012", "0020"]
    es_seqs = ["0015", "0019"]
    val_tracks = json.loads(Path("manifest.json").read_text())["splits"]["val"]
    val_seqs = sorted({t["seq"] for t in val_tracks})
    assert not (set(fit_seqs + es_seqs) & set(val_seqs))

    tr_n, tr_b, tr_m = export_ignore_masked_split(annotations, fit_seqs, rgb_root, ds_dir / "images/train", ds_dir / "labels/train", mask_ignored=True)
    es_n, es_b, es_m = export_ignore_masked_split(annotations, es_seqs, rgb_root, ds_dir / "images/val", ds_dir / "labels/val", mask_ignored=True)
    print(f"Exported Ignore-Masked YOLO dataset: train={tr_n} ({tr_b} cars, {tr_m} masked), es={es_n} ({es_b} cars, {es_m} masked)", flush=True)

    yaml_path = ds_dir / "kitti_mots_car.yaml"
    yaml_path.write_text(f"path: {ds_dir}\ntrain: images/train\nval: images/val\nnames:\n  0: car\n")

    t0 = time.perf_counter()
    model = YOLO("yolo11x.pt")
    model.train(
        data=str(yaml_path),
        epochs=10,
        imgsz=1280,
        batch=8,
        device=0,
        workers=4,
        optimizer="AdamW",
        lr0=1.5e-4,
        lrf=0.05,
        warmup_epochs=1.5,
        cos_lr=True,
        rect=True,
        mosaic=0.0,
        close_mosaic=0,
        scale=0.35,
        fliplr=0.5,
        freeze=10,  # Freeze backbone stem/early stages to preserve COCO small-car features!
        project=str(out_dir / "runs"),
        name="yolo11x_kitti_ignmask",
        exist_ok=True,
        seed=42,
        verbose=True,
    )
    print(f"\n=== Ignore-Masked YOLO11x complete in {time.perf_counter()-t0:.1f}s ===", flush=True)

    best_pt = out_dir / "runs/yolo11x_kitti_ignmask/weights/best.pt"
    ft_model = YOLO(str(best_pt))
    groups = group_tracks(val_tracks)
    raw_preds = {}
    for (seq, start, end), targets in groups.items():
        img_p = str(rgb_root / seq / f"{start:06d}.png")
        res = ft_model.predict(img_p, imgsz=1280, conf=0.05, iou=0.60, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy().tolist() if len(res.boxes) else []
        scores = res.boxes.conf.cpu().numpy().tolist() if len(res.boxes) else []
        raw_preds[(seq, start, end)] = (boxes, scores)

    print("\n=== FRAME-0 DIAGNOSTIC ON 40 HELD-OUT VAL TARGETS (Ignore-Masked YOLO11x-KITTI-1280) ===", flush=True)
    for conf_th in (0.10, 0.20, 0.25, 0.35, 0.45):
        hits, fps, missed, box_ious = 0, 0, [], []
        iou_0006, sc_0006 = 0.0, 0.0
        for (seq, start, end), targets in groups.items():
            b_all, s_all = raw_preds[(seq, start, end)]
            keep = [i for i, s in enumerate(s_all) if s >= conf_th]
            boxes = [b_all[i] for i in keep]
            scores = [s_all[i] for i in keep]
            fr0 = annotations[seq][start]
            refs = boxes_for_labels(fr0.cars) if fr0.cars else {}
            identities = label_detections(boxes, refs)
            matched_objs = set(identities.values())
            for obj in targets:
                if obj in matched_objs:
                    hits += 1
                    if obj in refs and boxes:
                        box_ious.append(float(box_overlaps([refs[obj]], boxes).max()))
                else:
                    missed.append(f"{seq}_{start:06d}/id={obj}")
                if seq == "0006" and start == 41 and obj == 1007 and boxes and obj in refs:
                    ovs = box_overlaps([refs[obj]], boxes)[0]
                    bi = int(ovs.argmax())
                    iou_0006, sc_0006 = float(ovs[bi]), float(scores[bi])
            fps += len(boxes) - len(identities)
        mean_biou = float(np.mean(box_ious)) if box_ious else 0.0
        print(f"  conf>={conf_th:.2f}: recall={hits}/40 ({100*hits/40:.1f}%), meanBoxIoU={mean_biou:.4f}, FP={fps:3d}, 0006/1007=(IoU={iou_0006:.3f}, conf={sc_0006:.3f}), missed={missed}", flush=True)


if __name__ == "__main__":
    main()
