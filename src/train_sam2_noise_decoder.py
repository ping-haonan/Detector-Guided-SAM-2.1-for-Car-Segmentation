"""Noise-Box-Prompted LoRA + High-Res Decoder Fine-Tuning of SAM2.1-Tiny on KITTI-MOTS train split."""

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as coco
import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.build_sam import build_sam2_video_predictor

from evaluation import assign, box_overlaps, boxes_for_labels, read_annotations


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper around nn.Linear that merges cleanly back into base weights."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling

    def merged_linear(self) -> nn.Linear:
        new_linear = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta = (self.lora_B @ self.lora_A) * self.scaling
            new_linear.weight.copy_(self.base.weight + delta)
            if self.base.bias is not None:
                new_linear.bias.copy_(self.base.bias)
        return new_linear


def inject_lora_into_module(module: nn.Module, r: int = 16, alpha: float = 32.0):
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha))
            replaced += 1
        else:
            replaced += inject_lora_into_module(child, r=r, alpha=alpha)
    return replaced


def merge_lora_in_module(module: nn.Module):
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            setattr(module, name, child.merged_linear())
        else:
            merge_lora_in_module(child)


def load_image_tensor(path: Path, image_size: int, device: torch.device):
    with Image.open(path) as img:
        img_rgb = img.convert("RGB")
        orig_w, orig_h = img_rgb.size
        resized = img_rgb.resize((image_size, image_size), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return (tensor - mean) / std, orig_h, orig_w


def jitter_box(box, w, h, rng):
    """Apply realistic Faster R-CNN-like shift and scale perturbations to a GT box."""
    x1, y1, x2, y2 = box
    bw = max(x2 - x1, 2.0)
    bh = max(y2 - y1, 2.0)
    cx = 0.5 * (x1 + x2) + rng.uniform(-0.08, 0.08) * bw
    cy = 0.5 * (y1 + y2) + rng.uniform(-0.08, 0.08) * bh
    nw = bw * rng.uniform(0.88, 1.16)
    nh = bh * rng.uniform(0.88, 1.16)
    nx1 = float(np.clip(cx - 0.5 * nw, 0.0, w - 1.0))
    ny1 = float(np.clip(cy - 0.5 * nh, 0.0, h - 1.0))
    nx2 = float(np.clip(cx + 0.5 * nw, nx1 + 1.0, w))
    ny2 = float(np.clip(cy + 0.5 * nh, ny1 + 1.0, h))
    return [nx1, ny1, nx2, ny2]


def build_frame_index(annotations, seqs, rgb_root: Path, det_root: Path):
    samples = []
    matched_real_dets = 0
    for seq in seqs:
        for frame_idx, frame in sorted(annotations[seq].items()):
            if not frame.cars:
                continue
            img_path = rgb_root / seq / f"{frame_idx:06d}.png"
            if not img_path.exists():
                continue
            gt_boxes = boxes_for_labels(frame.cars)
            # Load cached Faster R-CNN detections if available
            real_det_map = {}
            det_path = det_root / seq / f"{frame_idx:06d}.json"
            if det_path.exists():
                det = json.loads(det_path.read_text())
                if det.get("boxes"):
                    obj_ids = list(gt_boxes.keys())
                    ov = box_overlaps(det["boxes"], [gt_boxes[i] for i in obj_ids])
                    pairs = assign(ov, minimum=0.5)
                    for d_idx, g_col in pairs.items():
                        real_det_map[obj_ids[g_col]] = det["boxes"][d_idx]
                        matched_real_dets += 1
            samples.append({
                "seq": seq,
                "frame_idx": frame_idx,
                "img_path": img_path,
                "frame": frame,
                "gt_boxes": gt_boxes,
                "real_det_map": real_det_map,
            })
    return samples, matched_real_dets


def forward_sam_decoder_on_frame(predictor, raw_backbone_out, boxes_xyxy, orig_h, orig_w):
    """Run SAM2 conv_s0/conv_s1 + prompt encoder + mask decoder matching SAM2VideoPredictor inference."""
    device = raw_backbone_out["vision_features"].device
    num_objs = len(boxes_xyxy)

    # Project high-res skip features WITH gradients enabled
    fpn_0 = predictor.sam_mask_decoder.conv_s0(raw_backbone_out["backbone_fpn"][0])
    fpn_1 = predictor.sam_mask_decoder.conv_s1(raw_backbone_out["backbone_fpn"][1])
    fpn_2 = raw_backbone_out["backbone_fpn"][2]

    backbone_features = fpn_2.expand(num_objs, -1, -1, -1)
    high_res_features = [
        fpn_0.expand(num_objs, -1, -1, -1),
        fpn_1.expand(num_objs, -1, -1, -1),
    ]

    # Convert boxes [N, 4] in original coords -> SAM2 image_size point coords [N, 2, 2] with labels [2, 3]
    boxes_arr = np.asarray(boxes_xyxy, dtype=np.float32)
    coords = boxes_arr.reshape(num_objs, 2, 2).copy()
    coords[:, :, 0] *= predictor.image_size / float(orig_w)
    coords[:, :, 1] *= predictor.image_size / float(orig_h)
    point_coords = torch.from_numpy(coords).to(device=device, dtype=torch.float32)
    point_labels = torch.tensor([[2, 3]], dtype=torch.int32, device=device).expand(num_objs, 2)

    low_res_multimasks, high_res_multimasks, ious, low_res_masks, high_res_masks, obj_ptr, object_score_logits = (
        predictor._forward_sam_heads(
            backbone_features=backbone_features,
            point_inputs={"point_coords": point_coords, "point_labels": point_labels},
            mask_inputs=None,
            high_res_features=high_res_features,
            multimask_output=False,
        )
    )
    # Upsample low_res_masks [N, 1, 256, 256] directly to original KITTI resolution [N, 1, orig_h, orig_w]
    logits = F.interpolate(low_res_masks, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
    return logits[:, 0], ious[:, 0]


def compute_loss_and_iou(logits, pred_ious, gt_masks, valid_mask, gt_boxes):
    """ROI-weighted BCE + scale-invariant Soft Dice + IoU calibration loss."""
    N, H, W = logits.shape
    gt = gt_masks.float()
    valid = valid_mask.float().unsqueeze(0).expand(N, H, W)

    # 1. Scale-invariant Soft Dice loss on valid pixels
    probs = torch.sigmoid(logits) * valid
    gt_v = gt * valid
    inter = (probs * gt_v).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + gt_v.sum(dim=(1, 2))
    dice_loss = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()

    # 2. ROI-focused BCE (1.5x expanded box) + global BCE
    bce_map = F.binary_cross_entropy_with_logits(logits, gt, reduction="none") * valid
    roi_losses = []
    for i, (x1, y1, x2, y2) in enumerate(gt_boxes):
        bw, bh = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
        rx1 = max(0, int(x1 - 0.25 * bw))
        ry1 = max(0, int(y1 - 0.25 * bh))
        rx2 = min(W, int(math.ceil(x2 + 0.25 * bw)))
        ry2 = min(H, int(math.ceil(y2 + 0.25 * bh)))
        v_roi = valid[i, ry1:ry2, rx1:rx2].sum().clamp_min(1.0)
        roi_losses.append(bce_map[i, ry1:ry2, rx1:rx2].sum() / v_roi)
    bce_roi = torch.stack(roi_losses).mean()
    bce_full = bce_map.sum() / valid.sum().clamp_min(1.0)

    # 3. Actual hard IoU for logging & IoU head calibration
    with torch.no_grad():
        pred_bin = (logits > 0) & (valid > 0.5)
        gt_bin = (gt > 0.5) & (valid > 0.5)
        h_inter = (pred_bin & gt_bin).float().sum(dim=(1, 2))
        h_union = (pred_bin | gt_bin).float().sum(dim=(1, 2)).clamp_min(1.0)
        actual_iou = h_inter / h_union
    iou_loss = F.mse_loss(pred_ious, actual_iou)

    loss = 1.0 * dice_loss + 1.0 * bce_roi + 0.2 * bce_full + 0.5 * iou_loss
    return loss, actual_iou.mean().item()


@torch.no_grad()
def eval_split_single_frame(predictor, samples, device, seed=42):
    """Evaluate single-frame mask IoU under noisy/real detector boxes on early-stop sequences."""
    predictor.eval()
    rng = random.Random(seed)
    ious = []
    small_ious = []
    for sample in samples:
        frame = sample["frame"]
        img_t, orig_h, orig_w = load_image_tensor(sample["img_path"], predictor.image_size, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw_out = predictor.image_encoder(img_t)
        valid_np = ~coco.decode(coco.merge(list(frame.ignored))).astype(bool) if frame.ignored else np.ones((orig_h, orig_w), dtype=bool)
        boxes, gts, areas = [], [], []
        for obj_id, rle in frame.cars.items():
            gt_m = coco.decode(rle).astype(bool) & valid_np
            area = int(gt_m.sum())
            if area < 100:
                continue
            gt_box = sample["gt_boxes"][obj_id]
            prompt_box = sample["real_det_map"].get(obj_id) or jitter_box(gt_box, orig_w, orig_h, rng)
            boxes.append(prompt_box)
            gts.append(gt_m)
            areas.append(area)
        if not boxes:
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = forward_sam_decoder_on_frame(predictor, raw_out, boxes, orig_h, orig_w)
        preds = (logits > 0).cpu().numpy()
        for pred, gt_m, area in zip(preds, gts, areas):
            p_v = pred & valid_np
            union = int(np.count_nonzero(p_v | gt_m))
            score = float(np.count_nonzero(p_v & gt_m) / union) if union else 0.0
            ious.append(score)
            if area < 1024:
                small_ious.append(score)
    return float(np.mean(ious)), float(np.mean(small_ious)) if small_ious else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, default=Path(".."))
    parser.add_argument("--output", type=Path, default=Path("results_lora_decoder"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    # Strict zero-leakage split: ONLY use non-val KITTI-MOTS sequences
    # 9 sequences for training, 2 sequences (0015, 0019) for early-stopping checkpoint selection
    fit_seqs = ["0000", "0001", "0003", "0004", "0005", "0009", "0011", "0012", "0020"]
    es_seqs = ["0015", "0019"]

    annotations = read_annotations(args.pilot_root / "assets/instances_txt.zip")
    fit_samples, fit_real = build_frame_index(annotations, fit_seqs, Path("assets/kitti"), Path("assets/detector"))
    es_samples, es_real = build_frame_index(annotations, es_seqs, Path("assets/kitti"), Path("assets/detector"))
    print(f"Train-fit: {len(fit_samples)} frames (matched real Faster R-CNN boxes: {fit_real})", flush=True)
    print(f"Early-stop dev: {len(es_samples)} frames (matched real Faster R-CNN boxes: {es_real})", flush=True)

    # Load base SAM2.1-Tiny
    base_ckpt_path = args.pilot_root / "assets/sam2.1_hiera_tiny.pt"
    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        str(base_ckpt_path),
        device="cuda",
        apply_postprocessing=False,
    )

    # Evaluate frozen baseline on early-stop split
    base_iou, base_small_iou = eval_split_single_frame(predictor, es_samples, device)
    print(f"Epoch 0 (Frozen SAM2.1-Tiny) | ES All IoU: {base_iou*100:.2f}% | ES Small (<1024px) IoU: {base_small_iou*100:.2f}%", flush=True)

    # Freeze everything first
    for p in predictor.parameters():
        p.requires_grad = False

    # Inject LoRA into sam_mask_decoder.transformer Linear layers
    lora_count = inject_lora_into_module(predictor.sam_mask_decoder.transformer, r=args.lora_rank, alpha=2.0 * args.lora_rank)

    # Also unfreeze high-res boundary skip convs, upscaling, hypernetworks, and IoU head
    for mod_name in ("conv_s0", "conv_s1", "output_upscaling", "output_hypernetworks_mlps", "iou_prediction_head"):
        for p in getattr(predictor.sam_mask_decoder, mod_name).parameters():
            p.requires_grad = True
    # Also unfreeze prompt encoder box embeddings (tiny: 0.01M params)
    for p in predictor.sam_prompt_encoder.parameters():
        p.requires_grad = True

    trainable_params = [p for p in predictor.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in predictor.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"Injected LoRA into {lora_count} Linear layers. Trainable params: {n_trainable/1e6:.3f}M / {total_params/1e6:.2f}M ({100*n_trainable/total_params:.2f}%)", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * ((len(fit_samples) + 3) // 4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.05)

    history = [{"epoch": 0, "es_iou": base_iou, "es_small_iou": base_small_iou}]
    best_iou = base_iou
    best_state_dict = None
    rng = random.Random(args.seed)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        predictor.eval()
        predictor.sam_mask_decoder.train()
        predictor.sam_prompt_encoder.train()
        order = list(range(len(fit_samples)))
        rng.shuffle(order)

        ep_losses, ep_ious = [], []
        optimizer.zero_grad(set_to_none=True)
        grad_accum = 4
        accum_count = 0

        for step_idx, idx in enumerate(order, 1):
            sample = fit_samples[idx]
            frame = sample["frame"]
            img_t, orig_h, orig_w = load_image_tensor(sample["img_path"], predictor.image_size, device)
            valid_np = ~coco.decode(coco.merge(list(frame.ignored))).astype(bool) if frame.ignored else np.ones((orig_h, orig_w), dtype=bool)

            prompt_boxes, gt_boxes_list, gt_masks_list = [], [], []
            for obj_id, rle in frame.cars.items():
                gt_m = coco.decode(rle).astype(bool) & valid_np
                if int(gt_m.sum()) < 100:
                    continue
                gt_box = sample["gt_boxes"][obj_id]
                # Mix real Faster R-CNN boxes (50% when available), jittered GT (80% otherwise), clean GT (20%)
                if obj_id in sample["real_det_map"] and rng.random() < 0.5:
                    p_box = sample["real_det_map"][obj_id]
                elif rng.random() < 0.8:
                    p_box = jitter_box(gt_box, orig_w, orig_h, rng)
                else:
                    p_box = list(gt_box)
                prompt_boxes.append(p_box)
                gt_boxes_list.append(gt_box)
                gt_masks_list.append(gt_m)

            if not prompt_boxes:
                continue

            # Cap batch size per frame to 16 cars to keep memory predictable
            if len(prompt_boxes) > 16:
                sel = rng.sample(range(len(prompt_boxes)), 16)
                prompt_boxes = [prompt_boxes[i] for i in sel]
                gt_boxes_list = [gt_boxes_list[i] for i in sel]
                gt_masks_list = [gt_masks_list[i] for i in sel]

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                raw_out = predictor.image_encoder(img_t)

            gt_masks_t = torch.from_numpy(np.stack(gt_masks_list, axis=0)).to(device=device)
            valid_t = torch.from_numpy(valid_np).to(device=device)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, pred_ious = forward_sam_decoder_on_frame(predictor, raw_out, prompt_boxes, orig_h, orig_w)
                loss, batch_iou = compute_loss_and_iou(logits.float(), pred_ious.float(), gt_masks_t, valid_t, gt_boxes_list)

            (loss / grad_accum).backward()
            accum_count += 1
            ep_losses.append(loss.item())
            ep_ious.append(batch_iou)

            if accum_count == grad_accum or step_idx == len(order):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0

        es_iou, es_small_iou = eval_split_single_frame(predictor, es_samples, device)
        dt = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(ep_losses)),
            "train_iou": float(np.mean(ep_ious)),
            "es_iou": es_iou,
            "es_small_iou": es_small_iou,
            "seconds": dt,
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{args.epochs} ({dt:.1f}s) | loss={row["train_loss"]:.4f} | "
            f"train_iou={row["train_iou"]*100:.2f}% | ES_all={es_iou*100:.2f}% | ES_small={es_small_iou*100:.2f}%",
            flush=True,
        )
        if es_iou > best_iou:
            best_iou = es_iou
            # Clone & merge LoRA into a clean standard SAM2 state_dict
            merged_model = copy.deepcopy(predictor)
            merge_lora_in_module(merged_model.sam_mask_decoder.transformer)
            best_state_dict = {k: v.cpu() for k, v in merged_model.state_dict().items()}
            del merged_model
            torch.save({"model": best_state_dict}, args.output / "sam2.1_hiera_tiny_kitti_noise_lora_best.pt")
            print(f"  -> Saved new best checkpoint (ES_all={best_iou*100:.2f}%)", flush=True)

    (args.output / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Training complete! Best ES All IoU: {best_iou*100:.2f}% (vs Frozen {base_iou*100:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
