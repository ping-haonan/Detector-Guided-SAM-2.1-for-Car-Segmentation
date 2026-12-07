"""Path 2: Multi-Frame Video-Level Temporal LoRA Fine-Tuning of SAM2.1-Large
(jointly adapting memory_attention + sam_mask_decoder + memory_encoder with frozen image_encoder).
"""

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
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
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


def inject_lora(module: nn.Module, r: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
            replaced += 1
        else:
            replaced += inject_lora(child, r=r, alpha=alpha, dropout=dropout)
    return replaced


def merge_lora_state_dict(model: nn.Module) -> dict:
    """Return a clean state_dict with all LoRALinear modules merged back into standard nn.Linear."""
    model_copy = copy.deepcopy(model).cpu()
    def _replace(mod):
        for name, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                setattr(mod, name, child.merged_linear())
            else:
                _replace(child)
    _replace(model_copy)
    return {"model": model_copy.state_dict()}


def load_frame_tensor(img_path: Path, device: torch.device):
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    im_r = im.resize((1024, 1024), Image.BILINEAR)
    t = torch.from_numpy(np.array(im_r)).permute(2, 0, 1).float() / 255.0
    return t, (W, H)


def jitter_box(box, W, H, max_shift=0.06, max_scale=0.08):
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    dx1 = random.uniform(-max_shift, max_shift) * bw
    dy1 = random.uniform(-max_shift, max_shift) * bh
    dx2 = random.uniform(-max_shift, max_shift) * bw
    dy2 = random.uniform(-max_shift, max_shift) * bh
    nx1 = max(0.0, min(W - 2.0, x1 + dx1))
    ny1 = max(0.0, min(H - 2.0, y1 + dy1))
    nx2 = max(nx1 + 2.0, min(float(W), x2 + dx2))
    ny2 = max(ny1 + 2.0, min(float(H), y2 + dy2))
    return [nx1, ny1, nx2, ny2]


def build_clip_pool(annotations, seqs, rgb_root: Path, det_root: Path, clip_len: int = 6, strides=(1, 2, 4, 6)):
    """Build temporal clip descriptors from disjoint KITTI-MOTS sequences."""
    clips = []
    for seq in seqs:
        seq_dir = rgb_root / seq
        if not seq_dir.exists():
            continue
        avail_frames = sorted(int(p.stem) for p in seq_dir.glob("*.png"))
        avail_set = set(avail_frames)
        # Load cached FRCNN boxes if present for realistic noisy frame-0 prompts
        det_dir = det_root / seq
        for s in strides:
            step = max(2, s * 2)
            for idx in range(0, len(avail_frames), step):
                f0 = avail_frames[idx]
                frames = [f0 + k * s for k in range(clip_len)]
                if not all(f in avail_set for f in frames):
                    continue
                fr0 = annotations[seq].get(f0)
                if fr0 is None or not fr0.cars:
                    continue
                boxes0 = boxes_for_labels(fr0.cars)
                # Keep objects visible at f0 with area >= 100 and visible in at least 2 later frames
                valid_objs = []
                for obj_id, b0 in boxes0.items():
                    area = (b0[2] - b0[0]) * (b0[3] - b0[1])
                    if area < 100:
                        continue
                    vis_later = sum(1 for f in frames[1:] if f in annotations[seq] and obj_id in annotations[seq][f].cars)
                    if vis_later >= 2:
                        valid_objs.append((obj_id, b0.tolist()))
                if not valid_objs:
                    continue
                # Match real FRCNN box at f0 if available
                real_boxes = {}
                det_path = det_dir / f"{f0:06d}.json"
                if det_path.exists():
                    dd = json.loads(det_path.read_text())
                    if dd.get("boxes"):
                        gt_ids = [o for o, _ in valid_objs]
                        gt_b = [b for _, b in valid_objs]
                        ovs = box_overlaps(gt_b, dd["boxes"])
                        pairs = assign(ovs, minimum=0.50)
                        for r, c in pairs.items():
                            real_boxes[gt_ids[r]] = dd["boxes"][c]
                clips.append({
                    "seq": seq,
                    "frames": frames,
                    "stride": s,
                    "objs": valid_objs,
                    "real_boxes": real_boxes,
                })
    return clips


def decode_gt_and_valid(frame_ann, obj_id, target_hw=(1024, 1024)):
    H, W = None, None
    valid_np = None
    if frame_ann is not None and frame_ann.ignored:
        ign = coco.decode(coco.merge(list(frame_ann.ignored))).astype(bool)
        valid_np = ~ign
        H, W = ign.shape
    if frame_ann is not None and obj_id in frame_ann.cars:
        gt_np = coco.decode(frame_ann.cars[obj_id]).astype(bool)
        H, W = gt_np.shape
        if valid_np is not None:
            gt_np &= valid_np
    else:
        gt_np = None

    if gt_np is None:
        gt_t = torch.zeros((1, 1, target_hw[0], target_hw[1]), dtype=torch.float32)
    else:
        gt_t = torch.from_numpy(gt_np.astype(np.float32))[None, None]
        gt_t = F.interpolate(gt_t, size=target_hw, mode="nearest")

    if valid_np is None:
        val_t = torch.ones((1, 1, target_hw[0], target_hw[1]), dtype=torch.float32)
    else:
        val_t = torch.from_numpy(valid_np.astype(np.float32))[None, None]
        val_t = F.interpolate(val_t, size=target_hw, mode="nearest")
    return gt_t, val_t, (gt_np is not None and bool(gt_np.any()))


def mask_bce_dice_loss(logits, gt, valid, is_nonempty: bool):
    # logits, gt, valid: [1, 1, 1024, 1024]
    bce = F.binary_cross_entropy_with_logits(logits.float(), gt, reduction="none")
    bce = (bce * valid).sum() / (valid.sum() + 1e-6)
    if not is_nonempty:
        return bce
    probs = torch.sigmoid(logits.float()) * valid
    gt_v = gt * valid
    inter = (probs * gt_v).sum()
    denom = probs.sum() + gt_v.sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return 0.5 * bce + 0.5 * dice


@torch.no_grad()
def eval_multiframe_es(model, annotations, es_seqs, rgb_root: Path, device: torch.device):
    """Evaluate 15-frame autoregressive propagation IoU on disjoint early-stop sequences (0015, 0019)."""
    model.eval()
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    ious_early, ious_late = [], []
    # Build ~24 deterministic 15-frame rollouts across es_seqs (stride 2 -> 30-frame span!)
    rollouts = []
    for seq in es_seqs:
        avail = sorted(int(p.stem) for p in (rgb_root / seq).glob("*.png"))
        avail_set = set(avail)
        for idx in range(0, len(avail), 18):
            f0 = avail[idx]
            frames = [f0 + 2 * k for k in range(15)]
            if not all(f in avail_set for f in frames):
                continue
            fr0 = annotations[seq].get(f0)
            if fr0 is None or not fr0.cars:
                continue
            boxes0 = boxes_for_labels(fr0.cars)
            objs = []
            for oid, b0 in boxes0.items():
                if (b0[2] - b0[0]) * (b0[3] - b0[1]) >= 150:
                    vis_later = sum(1 for f in frames[1:] if f in annotations[seq] and oid in annotations[seq][f].cars)
                    if vis_later >= 5:
                        objs.append((oid, b0.tolist()))
            if objs:
                rollouts.append((seq, frames, objs[:3]))

    for seq, frames, objs in rollouts:
        tensors, orig_wh = [], None
        for f in frames:
            t, wh = load_frame_tensor(rgb_root / seq / f"{f:06d}.png", device)
            tensors.append(t)
            orig_wh = wh
        W, H = orig_wh
        imgs = (torch.stack(tensors).to(device) - mean) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            backbone_out = model.forward_image(imgs)
            _, vision_feats, vision_pos_embeds, feat_sizes = model._prepare_backbone_features(backbone_out)

        sx, sy = 1024.0 / W, 1024.0 / H
        for oid, b0 in objs:
            # Fixed deterministic slight jitter (+3% width) to simulate detector box
            bw, bh = b0[2] - b0[0], b0[3] - b0[1]
            nb = [max(0.0, b0[0] - 0.03*bw), max(0.0, b0[1] - 0.03*bh), min(float(W), b0[2] + 0.03*bw), min(float(H), b0[3] + 0.03*bh)]
            pts = torch.tensor([[[nb[0]*sx, nb[1]*sy], [nb[2]*sx, nb[3]*sy]]], device=device)
            lbls = torch.tensor([[2, 3]], dtype=torch.int32, device=device)
            output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
            for t_idx, f in enumerate(frames):
                curr_vf = [v[:, t_idx:t_idx+1, :] for v in vision_feats]
                curr_vp = [p[:, t_idx:t_idx+1, :] for p in vision_pos_embeds]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model.track_step(
                        frame_idx=t_idx, is_init_cond_frame=(t_idx == 0),
                        current_vision_feats=curr_vf, current_vision_pos_embeds=curr_vp,
                        feat_sizes=feat_sizes,
                        point_inputs={"point_coords": pts, "point_labels": lbls} if t_idx == 0 else None,
                        mask_inputs=None, output_dict=output_dict, num_frames=len(frames),
                        run_mem_encoder=(t_idx < len(frames) - 1),
                    )
                if t_idx == 0:
                    output_dict["cond_frame_outputs"][t_idx] = out
                else:
                    output_dict["non_cond_frame_outputs"][t_idx] = out
                    fr_ann = annotations[seq].get(f)
                    if fr_ann is not None and oid in fr_ann.cars:
                        gt_np = coco.decode(fr_ann.cars[oid]).astype(bool)
                        valid_np = ~coco.decode(coco.merge(list(fr_ann.ignored))).astype(bool) if fr_ann.ignored else None
                        if valid_np is not None:
                            gt_np &= valid_np
                        pred_up = F.interpolate(out["pred_masks_high_res"].float(), size=gt_np.shape, mode="bilinear", align_corners=False)
                        pred_np = (pred_up[0, 0] > 0).cpu().numpy()
                        if valid_np is not None:
                            pred_np &= valid_np
                        union = int(np.count_nonzero(pred_np | gt_np))
                        iou = float(np.count_nonzero(pred_np & gt_np) / union) if union else 0.0
                        if t_idx <= 5:
                            ious_early.append(iou)
                        else:
                            ious_late.append(iou)
    all_ious = ious_early + ious_late
    return (
        float(np.mean(all_ious)) if all_ious else 0.0,
        float(np.mean(ious_early)) if ious_early else 0.0,
        float(np.mean(ious_late)) if ious_late else 0.0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, default=Path(".."))
    parser.add_argument("--output", type=Path, default=Path("results_temporal_lora"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--clips-per-epoch", type=int, default=280)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lr-lora", type=float, default=5e-5)
    parser.add_argument("--lr-head", type=float, default=1.5e-5)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)

    fit_seqs = ["0000", "0001", "0003", "0004", "0005", "0009", "0011", "0012", "0020"]
    es_seqs = ["0015", "0019"]
    annotations = read_annotations(args.pilot_root / "assets/instances_txt.zip")
    rgb_root = Path("assets/kitti")
    det_root = Path("assets/detector")

    train_clips = build_clip_pool(annotations, fit_seqs, rgb_root, det_root, clip_len=6, strides=(1, 2, 4, 6))
    print(f"Built {len(train_clips)} multi-frame training clips across 9 disjoint sequences", flush=True)

    base_ckpt = args.pilot_root / "assets/sam2.1_hiera_large.pt"
    model = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_l.yaml", str(base_ckpt), device="cuda", apply_postprocessing=False)

    # 1. Evaluate frozen SAM2.1-Large baseline on disjoint early-stop multi-frame rollouts
    t_eval = time.perf_counter()
    base_all, base_early, base_late = eval_multiframe_es(model, annotations, es_seqs, rgb_root, device)
    print(f"[Epoch 0 - Frozen Large] ES 15-frame rollout (30f span): all={base_all:.4f} early(1-10f)={base_early:.4f} late(12-28f)={base_late:.4f} ({time.perf_counter()-t_eval:.1f}s)", flush=True)

    # 2. Freeze everything, inject LoRA into memory_attention + sam_mask_decoder.transformer, unfreeze lightweight heads
    for p in model.parameters():
        p.requires_grad = False

    n_ma = inject_lora(model.memory_attention, r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)
    n_md = inject_lora(model.sam_mask_decoder.transformer, r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)

    head_modules = [
        model.sam_mask_decoder.output_upscaling,
        model.sam_mask_decoder.conv_s0,
        model.sam_mask_decoder.conv_s1,
        model.sam_mask_decoder.output_hypernetworks_mlps,
        model.memory_encoder.mask_downsampler,
        model.memory_encoder.fuser,
    ]
    for hm in head_modules:
        for p in hm.parameters():
            p.requires_grad = True

    lora_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name:
            lora_params.append(p)
        else:
            head_params.append(p)

    tot_params = sum(p.numel() for p in model.parameters())
    trn_params = sum(p.numel() for p in lora_params) + sum(p.numel() for p in head_params)
    print(f"Injected LoRA (r={args.lora_r}): {n_ma} Linear in memory_attention, {n_md} Linear in mask_decoder.transformer", flush=True)
    print(f"Trainable params: {trn_params/1e6:.3f}M / {tot_params/1e6:.2f}M ({100.0*trn_params/tot_params:.2f}%) [LoRA={sum(p.numel() for p in lora_params)/1e6:.3f}M, Heads={sum(p.numel() for p in head_params)/1e6:.3f}M]", flush=True)

    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora, "weight_decay": 1e-2},
        {"params": head_params, "lr": args.lr_head, "weight_decay": 1e-2},
    ])
    total_steps = max(1, (args.epochs * args.clips_per_epoch) // args.grad_accum)
    warmup_steps = max(1, int(0.1 * total_steps))
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_es = base_all
    best_epoch = 0
    history = [{"epoch": 0, "es_all": base_all, "es_early": base_early, "es_late": base_late, "train_loss": None}]

    for epoch in range(1, args.epochs + 1):
        model.train()
        # Keep frozen image_encoder in eval mode
        model.image_encoder.eval()
        t0 = time.perf_counter()
        random.shuffle(train_clips)
        epoch_clips = train_clips[:args.clips_per_epoch]
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_steps = 0

        for c_idx, clip in enumerate(epoch_clips, 1):
            seq = clip["seq"]
            frames = clip["frames"]
            # Load 6 frames and compute frozen image features ONCE
            tensors, orig_wh = [], None
            for f in frames:
                t, wh = load_frame_tensor(rgb_root / seq / f"{f:06d}.png", device)
                tensors.append(t)
                orig_wh = wh
            W, H = orig_wh
            imgs = (torch.stack(tensors).to(device) - mean) / std
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                backbone_out = model.forward_image(imgs)
                _, vision_feats, vision_pos_embeds, feat_sizes = model._prepare_backbone_features(backbone_out)

            # Pick up to 3 objects from this clip (prioritizing small/hard objects)
            objs = list(clip["objs"])
            random.shuffle(objs)
            objs = objs[:3]
            sx, sy = 1024.0 / W, 1024.0 / H

            clip_loss = 0.0
            for oid, gt_box0 in objs:
                # 50% real FRCNN box (if available), 50% jittered GT box
                if oid in clip["real_boxes"] and random.random() < 0.5:
                    pbox = clip["real_boxes"][oid]
                else:
                    pbox = jitter_box(gt_box0, W, H, max_shift=0.06, max_scale=0.08)
                pts = torch.tensor([[[pbox[0]*sx, pbox[1]*sy], [pbox[2]*sx, pbox[3]*sy]]], device=device)
                lbls = torch.tensor([[2, 3]], dtype=torch.int32, device=device)

                output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
                obj_loss = 0.0
                w_sum = 0.0
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for t_idx, f in enumerate(frames):
                        curr_vf = [v[:, t_idx:t_idx+1, :].detach() for v in vision_feats]
                        curr_vp = [p[:, t_idx:t_idx+1, :].detach() for p in vision_pos_embeds]
                        out = model.track_step(
                            frame_idx=t_idx, is_init_cond_frame=(t_idx == 0),
                            current_vision_feats=curr_vf, current_vision_pos_embeds=curr_vp,
                            feat_sizes=feat_sizes,
                            point_inputs={"point_coords": pts, "point_labels": lbls} if t_idx == 0 else None,
                            mask_inputs=None, output_dict=output_dict, num_frames=len(frames),
                            run_mem_encoder=(t_idx < len(frames) - 1),
                        )
                        if t_idx == 0:
                            output_dict["cond_frame_outputs"][t_idx] = out
                        else:
                            output_dict["non_cond_frame_outputs"][t_idx] = out

                        gt_t, val_t, is_nonempty = decode_gt_and_valid(annotations[seq].get(f), oid, (1024, 1024))
                        gt_t = gt_t.to(device)
                        val_t = val_t.to(device)
                        wt = 1.0 if t_idx == 0 else 1.5
                        obj_loss = obj_loss + wt * mask_bce_dice_loss(out["pred_masks_high_res"], gt_t, val_t, is_nonempty)
                        w_sum += wt
                clip_loss = clip_loss + (obj_loss / w_sum) / len(objs)

            (clip_loss / args.grad_accum).backward()
            running_loss += float(clip_loss.item())
            n_steps += 1

            if c_idx % args.grad_accum == 0 or c_idx == len(epoch_clips):
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if c_idx % 70 == 0 or c_idx == len(epoch_clips):
                print(f"  [Ep {epoch}/{args.epochs}] clip {c_idx}/{len(epoch_clips)} loss={running_loss/n_steps:.4f} lr={scheduler.get_last_lr()[0]:.2e}", flush=True)

        ep_time = time.perf_counter() - t0
        es_all, es_early, es_late = eval_multiframe_es(model, annotations, es_seqs, rgb_root, device)
        avg_loss = running_loss / max(1, n_steps)
        print(f"[Epoch {epoch}] train_loss={avg_loss:.4f} | ES 15f: all={es_all:.4f} ({es_all-base_all:+.4f}) early={es_early:.4f} late={es_late:.4f} ({ep_time:.1f}s)", flush=True)
        history.append({"epoch": epoch, "es_all": es_all, "es_early": es_early, "es_late": es_late, "train_loss": avg_loss, "seconds": round(ep_time, 1)})

        if es_all > best_es:
            best_es = es_all
            best_epoch = epoch
            ckpt_path = args.output / "sam2.1_hiera_large_kitti_temporal_lora_best.pt"
            torch.save(merge_lora_state_dict(model), ckpt_path)
            print(f"  >>> Saved NEW BEST merged checkpoint (Epoch {epoch}, ES={best_es:.4f}) -> {ckpt_path}", flush=True)

        # Also always save latest merged checkpoint as backup
        if epoch == args.epochs and best_epoch == 0:
            ckpt_path = args.output / "sam2.1_hiera_large_kitti_temporal_lora_last.pt"
            torch.save(merge_lora_state_dict(model), ckpt_path)

    (args.output / "train_history.json").write_text(json.dumps({"best_epoch": best_epoch, "best_es": best_es, "base_es": base_all, "history": history}, indent=2))
    print(f"\n=== TRAINING COMPLETE: best_epoch={best_epoch}, best_es={best_es:.4f} (base={base_all:.4f}, delta={best_es-base_all:+.4f}) ===", flush=True)


if __name__ == "__main__":
    main()
