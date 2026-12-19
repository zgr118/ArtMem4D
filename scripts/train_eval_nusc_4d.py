#!/usr/bin/env python3
"""Phase 3 External Generalization Runner on Official Occ3D-nuScenes (700 Train / 150 Val Scenes)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

ARTMEM_ROOT = Path(".")
sys.path.insert(0, str(ARTMEM_ROOT / "src"))

from artmem4d.models.common import safe_trilinear_upsample
from artmem4d.nuscenes.dataset_nusc_4d import (
    NUSC_FG_CLASSES,
    NUSC_FREE_CLASS,
    NUSC_GRID_SHAPE,
    NUSC_NUM_CLASSES,
    Occ3DNuScenes4DDataset,
    nusc_4d_collate_fn,
)
from artmem4d.nuscenes.evaluator_nusc_4d import Occ3DNuScenes4DEvaluator
from artmem4d.nuscenes.model_nusc_4d import NuScArtMem4DNet


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NuScOccLoss(nn.Module):
    """Standard Occ3D-nuScenes camera-masked CE + multi-class Soft Dice + Binary Geo Dice."""

    def __init__(self, dice_weight: float = 1.0, geo_dice_weight: float = 0.5) -> None:
        super().__init__()
        # Smooth balanced weights (free=0.35, rare FG boosted mildly)
        w = torch.ones(NUSC_NUM_CLASSES, dtype=torch.float32) * 1.5
        w[NUSC_FREE_CLASS] = 0.35
        for c in NUSC_FG_CLASSES:
            w[c] = 2.5
        w[2] = 3.5   # bicycle
        w[6] = 3.5   # motorcycle
        w[7] = 3.0   # pedestrian
        w[8] = 3.0   # traffic_cone
        self.register_buffer("class_weights", w)
        self.dice_weight = dice_weight
        self.geo_dice_weight = geo_dice_weight

    def forward(self, logits: torch.Tensor, gt: torch.Tensor, mask_cam: torch.Tensor) -> torch.Tensor:
        C = logits.shape[1]
        valid = mask_cam.reshape(-1)
        if not valid.any():
            return logits.sum() * 0.0
        lg = logits.permute(0, 2, 3, 4, 1).reshape(-1, C)[valid].float()
        tg = gt.reshape(-1)[valid].long()

        ce_raw = F.cross_entropy(lg, tg, weight=self.class_weights, reduction="none")
        loss_ce = ce_raw.sum() / self.class_weights[tg].sum().clamp_min(1.0)

        probs = F.softmax(lg, dim=-1)
        p_occ = 1.0 - probs[:, NUSC_FREE_CLASS]
        t_occ = (tg != NUSC_FREE_CLASS).float()
        loss_geo = 1.0 - (2.0 * (p_occ * t_occ).sum() + 1.0) / (p_occ.sum() + t_occ.sum() + 1.0)

        dices = []
        for c in range(C):
            if c == NUSC_FREE_CLASS:
                continue
            tc = (tg == c).float()
            if tc.sum() < 1.0:
                continue
            pc = probs[:, c]
            dices.append(1.0 - (2.0 * (pc * tc).sum() + 1.0) / (pc.sum() + tc.sum() + 1.0))
        loss_dice = torch.stack(dices).mean() if dices else loss_ce.new_tensor(0.0)
        return loss_ce + self.dice_weight * loss_dice + self.geo_dice_weight * loss_geo


class NuScMultiTaskLoss(nn.Module):
    def __init__(self, flow_weight: float = 0.15, future_weight: float = 0.35, dyn_weight: float = 0.25) -> None:
        super().__init__()
        self.occ_loss = NuScOccLoss(dice_weight=1.0, geo_dice_weight=0.5)
        self.fut_loss = NuScOccLoss(dice_weight=0.75, geo_dice_weight=0.5)
        self.flow_weight = flow_weight
        self.future_weight = future_weight
        self.dyn_weight = dyn_weight
        self.horizon_weights = (1.0, 0.9, 0.8, 0.7)
        self.register_buffer("fg_ids", torch.tensor(NUSC_FG_CLASSES, dtype=torch.long))

    def _dyn_loss(self, lg: torch.Tensor, tg: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
        if not val.any():
            return lg.sum() * 0.0
        l = lg[val].float()
        t = tg[val].float()
        bce = F.binary_cross_entropy_with_logits(l, t, reduction="none")
        pos = t > 0.5
        neg = ~pos
        b_neg = bce[neg].mean() if neg.any() else l.new_tensor(0.0)
        if pos.any():
            b_pos = bce[pos].mean()
            prob = torch.sigmoid(l)
            dice = 1.0 - (2.0 * (prob * t).sum() + 1.0) / (prob.sum() + t.sum() + 1.0)
            return 0.5 * (0.35 * b_pos + 0.65 * b_neg) + 0.5 * dice
        return b_neg

    def forward(self, out: dict[str, Any], batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, dict[str, float]]:
        gt = batch["gt_sem"].to(device, non_blocking=True)
        mcam = batch["mask_camera"].to(device, non_blocking=True)
        l_occ = self.occ_loss(out["occ_logits"], gt, mcam)
        total = l_occ
        parts = {"occ": float(l_occ.detach().item())}

        # 3D Flow loss (balanced static / FG / moving FG)
        gf = batch["gt_flow_vel"].to(device, non_blocking=True)
        fv = batch["flow_valid"].to(device, non_blocking=True) & mcam
        if fv.any():
            pf = out["flow_vel"].permute(0, 2, 3, 4, 1)[fv].float()
            gf_v = gf[fv].float()
            sem_v = gt[fv].long()
            is_fg = torch.isin(sem_v, self.fg_ids)
            is_mov = is_fg & (torch.linalg.norm(gf_v, dim=-1) > 0.3)
            pv = F.smooth_l1_loss(pf, gf_v, beta=0.5, reduction="none").mean(dim=-1)
            l_st = pv[~is_fg].mean() if (~is_fg).any() else pf.new_tensor(0.0)
            l_fg = pv[is_fg].mean() if is_fg.any() else pf.new_tensor(0.0)
            l_mv = pv[is_mov].mean() if is_mov.any() else pf.new_tensor(0.0)
            l_flw = 0.15 * l_st + 0.35 * l_fg + 0.50 * l_mv
            total = total + self.flow_weight * l_flw
            parts["flow"] = float(l_flw.detach().item())
            parts["flow_mov"] = float(l_mv.detach().item())

            if "dyn_logits_04" in out or "dyn_logits_mid" in out:
                is_fg_grid = torch.isin(gt.long(), self.fg_ids)
                is_mov_04 = (is_fg_grid & fv & (torch.linalg.norm(gf.float(), dim=-1) > 0.3)).float().unsqueeze(1)
                val_04 = fv.unsqueeze(1)
                l_dyn = total.new_tensor(0.0)
                if "dyn_logits_04" in out:
                    l_dyn = l_dyn + self._dyn_loss(out["dyn_logits_04"], is_mov_04, val_04)
                if "dyn_logits_mid" in out:
                    msz = out["dyn_logits_mid"].shape[2:]
                    l_dyn = l_dyn + self._dyn_loss(
                        out["dyn_logits_mid"],
                        (F.adaptive_max_pool3d(is_mov_04, msz) > 0.5).float(),
                        F.adaptive_max_pool3d(val_04.float(), msz) > 0.5,
                    )
                total = total + self.dyn_weight * l_dyn
                parts["dyn"] = float(l_dyn.detach().item())
        else:
            parts["flow"] = 0.0
            parts["flow_mov"] = 0.0
            parts["dyn"] = 0.0

        # Future 4D Forecasting loss (0.5..2.0 s)
        if "future_logits" in out:
            f_gts = batch["future_gt_sem"].to(device, non_blocking=True)
            f_ms = batch["future_mask_camera"].to(device, non_blocking=True)
            l_fsum = total.new_tensor(0.0)
            w_sum = 0.0
            for h, fl in enumerate(out["future_logits"]):
                wh = self.horizon_weights[h] if h < len(self.horizon_weights) else 0.7
                if fl.shape[2:] != NUSC_GRID_SHAPE:
                    fl = safe_trilinear_upsample(fl, NUSC_GRID_SHAPE)
                l_fsum = l_fsum + wh * self.fut_loss(fl, f_gts[:, h], f_ms[:, h])
                w_sum += wh
            l_fut = l_fsum / max(w_sum, 1e-6)
            total = total + self.future_weight * l_fut
            parts["future"] = float(l_fut.detach().item())
        else:
            parts["future"] = 0.0

        parts["total"] = float(total.detach().item())
        return total, parts


@torch.no_grad()
def evaluate_nusc(model: nn.Module, loader: DataLoader, device: torch.device, tag: str = "VAL") -> dict[str, Any]:
    model.eval()
    ev = Occ3DNuScenes4DEvaluator(num_future=4)
    torch.cuda.reset_peak_memory_stats(device)
    t0_all = time.time()

    for bi, batch in enumerate(loader):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with autocast(dtype=torch.float16):
            out = model(batch, device)
            pred_sem = out["occ_logits"].argmax(dim=1).to(torch.uint8).cpu().numpy()
            pred_flow = out["flow_vel"].permute(0, 2, 3, 4, 1).float().cpu().numpy()
            fut_preds = []
            for fl in out["future_logits"]:
                if fl.shape[2:] != NUSC_GRID_SHAPE:
                    fl = F.interpolate(fl, size=NUSC_GRID_SHAPE, mode="trilinear", align_corners=False)
                fut_preds.append(fl.argmax(dim=1).to(torch.uint8).cpu().numpy())
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        B = pred_sem.shape[0]
        if bi >= 2:
            ev.record_runtime(dt_ms / B, peak_gb)

        gt_np = batch["gt_sem"].numpy()
        mc_np = batch["mask_camera"].numpy()
        gf_np = batch["gt_flow_vel"].numpy()
        fv_np = batch["flow_valid"].numpy()
        fg_np = batch["future_gt_sem"].numpy()
        fm_np = batch["future_mask_camera"].numpy()

        for i in range(B):
            ev.update(
                pred_sem[i], gt_np[i], mc_np[i],
                pred_flow=pred_flow[i], gt_flow=gf_np[i], flow_valid=fv_np[i],
                fut_preds=[fp[i] for fp in fut_preds], fut_gts=fg_np[i], fut_masks=fm_np[i],
            )

        if (bi + 1) % 300 == 0 or (bi + 1) == len(loader):
            print(f"    [Eval {tag} {bi+1:4d}/{len(loader):4d}] elapsed={time.time()-t0_all:.1f}s", flush=True)

    res = ev.summarize()
    res["eval_seconds"] = round(time.time() - t0_all, 1)
    return res


def fmt_brief(res: dict[str, Any]) -> str:
    oc = res["official_cam_mask"]
    rc = res["rear_sector_cam_mask"]
    fu = res["future_forecasting"]
    fl = res["flow_3d"]
    return (
        f"Geo={oc['geo_iou']:.2f} mIoU={oc['sem_miou']:.2f} FG={oc['fg_miou']:.2f} | "
        f"Rear={rc['sem_miou']:.2f} | MovEPE={fl['moving_fg_epe_mps']:.3f} mAVE={fl['mAVE_fg_mps']:.3f} | "
        f"FutAvg={fu['avg_future']['sem_miou']:.2f} (2.0s={fu['t+2.0s']['sem_miou']:.2f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--variant", type=str, required=True, choices=["naive_warp_4d", "artmem4d_gen"])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only", type=str, default="")
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = ARTMEM_ROOT / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = ARTMEM_ROOT / "eval_results"
    eval_dir.mkdir(parents=True, exist_ok=True)

    model = NuScArtMem4DNet(variant=args.variant, num_history=3, bptt_steps=2, pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.run_name}] variant={args.variant} epochs={args.epochs} bs={args.batch_size} params={n_params:.2f}M", flush=True)

    val_ds = Occ3DNuScenes4DDataset(split="val", num_history=3, num_future=4, augment=False, rear_occlusion_eval=False)
    val_occ_ds = Occ3DNuScenes4DDataset(split="val", num_history=3, num_future=4, augment=False, rear_occlusion_eval=True)
    val_loader = DataLoader(val_ds, batch_size=args.val_batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, collate_fn=nusc_4d_collate_fn)
    val_occ_loader = DataLoader(val_occ_ds, batch_size=args.val_batch_size, shuffle=False, num_workers=args.workers, pin_memory=True, collate_fn=nusc_4d_collate_fn)

    if args.eval_only:
        ckpt = torch.load(args.eval_only, map_location=device)
        model.load_state_dict(ckpt["model"])
        v_clean = evaluate_nusc(model, val_loader, device, tag="VAL_CLEAN")
        v_occ = evaluate_nusc(model, val_occ_loader, device, tag="VAL_REAR_OCC")
        print(f"[{args.run_name}] CLEAN: {fmt_brief(v_clean)}", flush=True)
        print(f"[{args.run_name}] OCC  : {fmt_brief(v_occ)}", flush=True)
        with open(eval_dir / f"{args.run_name}_val.json", "w") as f:
            json.dump({"clean": v_clean, "rear_occlusion": v_occ}, f, indent=2)
        return

    train_ds = Occ3DNuScenes4DDataset(split="train", num_history=3, num_future=4, augment=True, rear_occlusion_eval=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.workers, pin_memory=True, collate_fn=nusc_4d_collate_fn)
    print(f"  Train windows={len(train_ds)} ({len(train_loader)} batches/ep), Val windows={len(val_ds)}", flush=True)

    criterion = NuScMultiTaskLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = max(args.epochs * len(train_loader), 1)
    warmup_steps = min(len(train_loader) // 2, max(total_steps // 12, 1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler(enabled=True)

    best_score = -1.0
    history = []
    start_epoch = 1

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("val_score", -1.0))
        # Advance LR schedule to exact resumed step
        resumed_steps = (start_epoch - 1) * len(train_loader)
        for _ in range(resumed_steps):
            scheduler.step()
        print(f"  [RESUME] Loaded {args.resume} (ep={ckpt.get('epoch')}, best_score={best_score:.3f}), resuming at epoch {start_epoch} with lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        t_ep = time.time()
        acc = {"tot": 0.0, "occ": 0.0, "flw": 0.0, "mov": 0.0, "fut": 0.0, "dyn": 0.0}
        n_st = 0
        n_skip = 0

        for bi, batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            with autocast(dtype=torch.float16):
                out = model(batch, device)
                loss, parts = criterion(out, batch, device)
            if not torch.isfinite(loss):
                n_skip += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            if not torch.isfinite(gnorm):
                n_skip += 1
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                continue
            s_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= s_before:
                scheduler.step()

            acc["tot"] += parts["total"]
            acc["occ"] += parts["occ"]
            acc["flw"] += parts.get("flow", 0.0)
            acc["mov"] += parts.get("flow_mov", 0.0)
            acc["fut"] += parts.get("future", 0.0)
            acc["dyn"] += parts.get("dyn", 0.0)
            n_st += 1

            if (bi + 1) % 500 == 0 or (bi + 1) == len(train_loader):
                lr_now = optimizer.param_groups[0]["lr"]
                vram = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                d_st = max(n_st, 1)
                print(
                    f"  Ep {epoch:02d}/{args.epochs:02d} [{bi+1:4d}/{len(train_loader):4d}] "
                    f"tot={acc['tot']/d_st:.3f} (occ={acc['occ']/d_st:.3f} flw={acc['flw']/d_st:.3f} "
                    f"mov={acc['mov']/d_st:.3f} fut={acc['fut']/d_st:.3f} dyn={acc['dyn']/d_st:.3f}) "
                    f"lr={lr_now:.2e} vram={vram:.1f}GB skip={n_skip} ({time.time()-t_ep:.0f}s)",
                    flush=True,
                )

        rec: dict[str, Any] = {
            "epoch": epoch,
            "train_seconds": round(time.time() - t_ep, 1),
            "train_loss": {k: round(v / max(n_st, 1), 4) for k, v in acc.items()},
        }
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            vres = evaluate_nusc(model, val_loader, device, tag=f"VAL_EP{epoch}")
            v_miou = vres["official_cam_mask"]["sem_miou"]
            v_fut = vres["future_forecasting"]["avg_future"]["sem_miou"]
            score = v_miou + 0.20 * v_fut
            print(f"  [VAL Ep {epoch:02d}] {fmt_brief(vres)} ({vres['eval_seconds']}s)", flush=True)
            rec["val_miou"] = v_miou
            rec["val_fut_avg"] = v_fut
            rec["val_score"] = round(score, 3)
            if score > best_score:
                best_score = score
                torch.save({"epoch": epoch, "model": model.state_dict(), "val_miou": v_miou, "val_score": score}, run_dir / "best.pt")
        history.append(rec)
        with open(run_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    # Final official evaluation (Clean + Rear-Sector Occlusion Stress Test) on best checkpoint
    best = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(best["model"])
    print(f"\n[{args.run_name}] Final Eval on best ckpt (ep={best['epoch']}, val_miou={best['val_miou']:.2f})...", flush=True)
    v_clean = evaluate_nusc(model, val_loader, device, tag="FINAL_CLEAN")
    v_occ = evaluate_nusc(model, val_occ_loader, device, tag="FINAL_REAR_OCC")
    print(f"[{args.run_name}] FINAL CLEAN: {fmt_brief(v_clean)}", flush=True)
    print(f"[{args.run_name}] FINAL OCC  : {fmt_brief(v_occ)}", flush=True)

    out_obj = {"best_epoch": best["epoch"], "clean": v_clean, "rear_occlusion": v_occ}
    with open(run_dir / "val_nusc_4d.json", "w") as f:
        json.dump(out_obj, f, indent=2)
    with open(eval_dir / f"{args.run_name}_val.json", "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"Saved official Occ3D-nuScenes 4D results -> {eval_dir / f'{args.run_name}_val.json'}", flush=True)


if __name__ == "__main__":
    main()
