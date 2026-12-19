"""Multi-Task 4D Losses for ArtMem4D (Dense/Sparse Occupancy, 3D Flow, Dynamic Mask, Future Forecasting)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from artmem4d.models.common import safe_trilinear_upsample
from artmem4d.taxonomy import CLASS_NAMES, FREE_CLASS, IGNORE_INDEX, NUM_CLASSES, THING_CLASSES


def compute_class_weights(
    index_json: str | Path = "data/haulrig3d/cache_2hz/index.json",
    power: float = 0.25,
    max_weight: float = 8.0,
    free_weight: float = 0.35,
) -> torch.Tensor:
    """Smooth inverse-frequency class weights from the 2 Hz anchor train split voxel counts."""
    with open(index_json) as f:
        idx = json.load(f)
    counts = np.array([idx["split_class_voxels_04"]["train"][c] for c in CLASS_NAMES], dtype=np.float64)
    occ_counts = counts[1:]
    occ_freq = occ_counts / np.maximum(occ_counts.sum(), 1.0)
    raw_w = (1.0 / np.maximum(occ_freq, 1e-7)) ** power
    raw_w = raw_w / np.median(raw_w) * 1.5
    raw_w = np.clip(raw_w, 0.5, max_weight)
    weights = np.concatenate([[free_weight], raw_w]).astype(np.float32)
    return torch.from_numpy(weights)


def _compute_paws_weights_1d(
    gt_flat: torch.Tensor,
    bits_flat: torch.Tensor | None,
    mixed_flat: torch.Tensor | None,
    supervision_mode: str,
    w_onboard: float = 1.25,
    w_overhead: float = 0.85,
    w_interp: float = 0.50,
    w_mixed_factor: float = 0.50,
) -> torch.Tensor:
    sw = torch.ones(gt_flat.shape, device=gt_flat.device, dtype=torch.float32)
    if supervision_mode != "paws" or bits_flat is None or mixed_flat is None:
        return sw
    is_occ = gt_flat != FREE_CLASS
    has_onb = (bits_flat & 3) != 0
    has_oh = (bits_flat & 4) != 0
    occ_w = torch.where(
        has_onb,
        torch.full_like(sw, w_onboard),
        torch.where(has_oh, torch.full_like(sw, w_overhead), torch.full_like(sw, w_interp)),
    )
    sw = torch.where(is_occ, occ_w, sw)
    sw = torch.where(is_occ & mixed_flat.bool(), sw * w_mixed_factor, sw)
    return sw


def _occ_ce_dice_from_flat(
    logits_flat: torch.Tensor,  # (N_val, C) float32
    gt_flat: torch.Tensor,      # (N_val,) int64
    sw_flat: torch.Tensor,      # (N_val,) float32
    class_weights: torch.Tensor,
    dice_weight: float,
    geo_dice_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    C = logits_flat.shape[1]
    ce_raw = F.cross_entropy(logits_flat, gt_flat, weight=class_weights, reduction="none")
    cw_per_vox = class_weights[gt_flat] * sw_flat
    loss_ce = (ce_raw * sw_flat).sum() / cw_per_vox.sum().clamp_min(1.0)

    probs = F.softmax(logits_flat, dim=-1)
    p_occ = 1.0 - probs[:, FREE_CLASS]
    t_occ = (gt_flat != FREE_CLASS).float()
    inter_g = (p_occ * t_occ * sw_flat).sum()
    denom_g = ((p_occ + t_occ) * sw_flat).sum()
    loss_geo_dice = 1.0 - (2.0 * inter_g + 1.0) / (denom_g + 1.0)

    dice_losses = []
    for c in range(1, C):
        tc = (gt_flat == c).float()
        if tc.sum() < 1.0:
            continue
        pc = probs[:, c]
        inter = (pc * tc * sw_flat).sum()
        denom = ((pc + tc) * sw_flat).sum()
        dice_losses.append(1.0 - (2.0 * inter + 1.0) / (denom + 1.0))
    loss_dice = torch.stack(dice_losses).mean() if dice_losses else loss_ce.new_tensor(0.0)

    total = loss_ce + dice_weight * loss_dice + geo_dice_weight * loss_geo_dice
    return total, {
        "ce": float(loss_ce.detach().item()),
        "dice": float(loss_dice.detach().item()),
        "geo_dice": float(loss_geo_dice.detach().item()),
        "total": float(total.detach().item()),
    }


class OccupancyLoss(nn.Module):
    """Memory-efficient masked CE + multi-class Soft Dice + Binary Geo Dice (dense or sparse)."""

    def __init__(
        self,
        class_weights: torch.Tensor,
        supervision_mode: str = "full",
        dice_weight: float = 1.0,
        geo_dice_weight: float = 0.5,
        w_onboard: float = 1.25,
        w_overhead: float = 0.85,
        w_interp: float = 0.50,
        w_mixed_factor: float = 0.50,
    ) -> None:
        super().__init__()
        assert supervision_mode in ("full", "onboard_only", "paws")
        self.supervision_mode = supervision_mode
        self.dice_weight = dice_weight
        self.geo_dice_weight = geo_dice_weight
        self.w_onboard = w_onboard
        self.w_overhead = w_overhead
        self.w_interp = w_interp
        self.w_mixed_factor = w_mixed_factor
        self.register_buffer("class_weights", class_weights.float())

    def forward(
        self,
        logits: torch.Tensor,
        gt: torch.Tensor,
        source_bits: torch.Tensor | None = None,
        mixed_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        C = logits.shape[1]
        gt_eff = gt.long()
        flat_valid = (gt_eff != IGNORE_INDEX).reshape(-1)
        if not flat_valid.any():
            zero = logits.sum() * 0.0
            return zero, {"ce": 0.0, "dice": 0.0, "geo_dice": 0.0, "total": 0.0}

        logits_flat = logits.permute(0, 2, 3, 4, 1).reshape(-1, C)[flat_valid].float()
        gt_flat = gt_eff.reshape(-1)[flat_valid]
        bits_flat = source_bits.reshape(-1)[flat_valid] if source_bits is not None else None
        mix_flat = mixed_mask.reshape(-1)[flat_valid] if mixed_mask is not None else None
        sw_flat = _compute_paws_weights_1d(
            gt_flat, bits_flat, mix_flat, self.supervision_mode,
            self.w_onboard, self.w_overhead, self.w_interp, self.w_mixed_factor,
        )
        return _occ_ce_dice_from_flat(
            logits_flat, gt_flat, sw_flat, self.class_weights, self.dice_weight, self.geo_dice_weight
        )

    def forward_sparse(
        self,
        active_coords: torch.Tensor,   # (N_act, 4) int32 [b, x, y, z]
        active_logits: torch.Tensor,   # (N_act, C)
        gt_dense: torch.Tensor,        # (B, X, Y, Z) uint8/int64
        bits_dense: torch.Tensor | None = None,
        mixed_dense: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Exact PAWS/Full occupancy loss strictly on Sparse-C2F active 0.2 m voxels (zero dense float alloc!)."""
        c = active_coords.long()
        b, x, y, z = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
        gt_act = gt_dense[b, x, y, z].long()
        valid = gt_act != IGNORE_INDEX
        if not valid.any():
            zero = active_logits.sum() * 0.0
            return zero, {"ce": 0.0, "dice": 0.0, "geo_dice": 0.0, "total": 0.0}

        logits_flat = active_logits[valid].float()
        gt_flat = gt_act[valid]
        bits_flat = bits_dense[b[valid], x[valid], y[valid], z[valid]] if bits_dense is not None else None
        mix_flat = mixed_dense[b[valid], x[valid], y[valid], z[valid]] if mixed_dense is not None else None
        sw_flat = _compute_paws_weights_1d(
            gt_flat, bits_flat, mix_flat, self.supervision_mode,
            self.w_onboard, self.w_overhead, self.w_interp, self.w_mixed_factor,
        )
        return _occ_ce_dice_from_flat(
            logits_flat, gt_flat, sw_flat, self.class_weights, self.dice_weight, self.geo_dice_weight
        )


class FlowLoss3D(nn.Module):
    """Static/Dynamic-balanced Smooth-L1 3D voxel flow loss (per-axis mean, normalized weights)."""

    def __init__(
        self,
        w_static: float = 0.15,
        w_thing: float = 0.35,
        w_moving: float = 0.50,
        moving_thresh: float = 0.3,
        beta: float = 0.5,
    ) -> None:
        super().__init__()
        self.w_static = w_static
        self.w_thing = w_thing
        self.w_moving = w_moving
        self.moving_thresh = moving_thresh
        self.beta = beta

    def forward(
        self,
        pred_flow: torch.Tensor,   # (B, 3, X, Y, Z)
        gt_flow: torch.Tensor,     # (B, X, Y, Z, 3)
        gt_sem: torch.Tensor,      # (B, X, Y, Z)
        flow_valid: torch.Tensor,  # (B, X, Y, Z) bool
    ) -> tuple[torch.Tensor, dict[str, float]]:
        occ_valid = (gt_sem != IGNORE_INDEX) & (gt_sem != FREE_CLASS) & flow_valid
        if not occ_valid.any():
            z = pred_flow.sum() * 0.0
            return z, {"flow_static": 0.0, "flow_moving": 0.0, "flow_total": 0.0}

        pf = pred_flow.permute(0, 2, 3, 4, 1)[occ_valid].float()
        gf = gt_flow[occ_valid].float()
        sem_o = gt_sem[occ_valid]

        is_thing = (sem_o == THING_CLASSES[0]) | (sem_o == THING_CLASSES[1]) | (sem_o == THING_CLASSES[2])
        is_static = ~is_thing
        spd = torch.linalg.norm(gf, dim=-1)
        is_moving = is_thing & (spd > self.moving_thresh)

        per_vox = F.smooth_l1_loss(pf, gf, beta=self.beta, reduction="none").mean(dim=-1)

        loss_stat = per_vox[is_static].mean() if is_static.any() else pf.new_tensor(0.0)
        loss_th = per_vox[is_thing].mean() if is_thing.any() else pf.new_tensor(0.0)
        loss_mov = per_vox[is_moving].mean() if is_moving.any() else pf.new_tensor(0.0)

        total = self.w_static * loss_stat + self.w_thing * loss_th + self.w_moving * loss_mov
        return total, {
            "flow_static": float(loss_stat.detach().item()),
            "flow_moving": float(loss_mov.detach().item()),
            "flow_total": float(total.detach().item()),
        }


def _binary_dyn_mask_loss(
    dyn_logits: torch.Tensor,   # (B, 1, X, Y, Z)
    gt_moving: torch.Tensor,    # (B, 1, X, Y, Z) float {0, 1}
    valid_mask: torch.Tensor,   # (B, 1, X, Y, Z) bool (occupied voxels only)
) -> torch.Tensor:
    """Class-balanced BCE + Soft Dice for moving foreground decoupling mask p_dyn on occupied voxels."""
    if not valid_mask.any():
        return dyn_logits.sum() * 0.0
    lg = dyn_logits[valid_mask].float()
    tg = gt_moving[valid_mask].float()
    bce = F.binary_cross_entropy_with_logits(lg, tg, reduction="none")
    pos = tg > 0.5
    neg = ~pos
    bce_neg = bce[neg].mean() if neg.any() else lg.new_tensor(0.0)
    if pos.any():
        bce_pos = bce[pos].mean()
        loss_bce = 0.35 * bce_pos + 0.65 * bce_neg
        prob = torch.sigmoid(lg)
        inter = (prob * tg).sum()
        loss_dice = 1.0 - (2.0 * inter + 1.0) / (prob.sum() + tg.sum() + 1.0)
        return 0.5 * loss_bce + 0.5 * loss_dice
    return bce_neg


class MultiTask4DLoss(nn.Module):
    """Combined 4D loss supporting Phase 1 dense models AND Phase 2 ArtMem4D (Sparse-C2F + R-DFlow)."""

    def __init__(
        self,
        class_weights: torch.Tensor,
        supervision_mode: str = "full",
        flow_weight: float = 0.15,
        future_weight: float = 0.40,
        sparse_02_weight: float = 0.80,
        dyn_mask_weight: float = 0.25,
        horizon_weights: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7),
    ) -> None:
        super().__init__()
        self.occ_loss = OccupancyLoss(class_weights=class_weights, supervision_mode=supervision_mode)
        self.fut_occ_loss = OccupancyLoss(
            class_weights=class_weights, supervision_mode="full", dice_weight=0.75, geo_dice_weight=0.5
        )
        self.flow_loss = FlowLoss3D()
        self.disp_loss = FlowLoss3D(moving_thresh=0.15, beta=0.25)
        self.flow_weight = flow_weight
        self.future_weight = future_weight
        self.sparse_02_weight = sparse_02_weight
        self.dyn_mask_weight = dyn_mask_weight
        self.horizon_weights = horizon_weights

    def forward(
        self,
        outputs: dict[str, Any],
        batch: dict[str, Any],
        device: torch.device,
        res: str = "0.4m",
    ) -> tuple[torch.Tensor, dict[str, float]]:
        parts: dict[str, float] = {}

        # 1. Primary Current Occupancy Loss
        if "active_logits_02" in outputs:
            # ArtMem4D Sparse-C2F: supervise BOTH 0.4 m coarse head AND sparse 0.2 m refinement head!
            gt04 = batch["gt_sem_04"].to(device, non_blocking=True)
            bits04 = batch["source_bits_04"].to(device, non_blocking=True)
            mix04 = batch["mixed_mask_04"].to(device, non_blocking=True)
            l_04, p_04 = self.occ_loss(outputs["occ_logits_04"], gt04, bits04, mix04)

            gt02 = batch["gt_sem_02"].to(device, non_blocking=True)
            bits02 = batch["source_bits_02"].to(device, non_blocking=True)
            mix02 = batch["mixed_mask_02"].to(device, non_blocking=True)
            l_sp02, p_sp02 = self.occ_loss.forward_sparse(
                outputs["active_coords_02"], outputs["active_logits_02"], gt02, bits02, mix02
            )
            total = l_04 + self.sparse_02_weight * l_sp02
            if "surface_sel_logits_04" in outputs:
                # Supervise observable-surface selector across ALL 909K cells (occupied=1, free & ignore=0)
                sel_lg = outputs["surface_sel_logits_04"].float().reshape(-1)
                sel_tg = ((gt04 != IGNORE_INDEX) & (gt04 != FREE_CLASS)).float().reshape(-1)
                bce_s = F.binary_cross_entropy_with_logits(sel_lg, sel_tg, reduction="none")
                pos_s = sel_tg > 0.5
                l_sel_bce = 0.5 * (bce_s[pos_s].mean() if pos_s.any() else sel_lg.new_tensor(0.0)) + 0.5 * bce_s[~pos_s].mean()
                prob_s = torch.sigmoid(sel_lg)
                l_sel_dice = 1.0 - (2.0 * (prob_s * sel_tg).sum() + 1.0) / (prob_s.sum() + sel_tg.sum() + 1.0)
                l_sel = 0.5 * l_sel_bce + 0.5 * l_sel_dice
                total = total + 0.50 * l_sel
                parts["sel"] = float(l_sel.detach().item())
            parts["occ"] = p_sp02["total"]
            parts["occ04"] = p_04["total"]
            parts["ce"] = p_sp02["ce"]
            parts["dice"] = p_sp02["dice"]
        elif res == "0.2m":
            gt_cur = batch["gt_sem_02"].to(device, non_blocking=True)
            bits_cur = batch["source_bits_02"].to(device, non_blocking=True)
            mix_cur = batch["mixed_mask_02"].to(device, non_blocking=True)
            l_cur, p_cur = self.occ_loss(outputs["occ_logits_02"], gt_cur, bits_cur, mix_cur)
            if "occ_logits_04" in outputs:
                gt04 = batch["gt_sem_04"].to(device, non_blocking=True)
                bits04 = batch["source_bits_04"].to(device, non_blocking=True)
                mix04 = batch["mixed_mask_04"].to(device, non_blocking=True)
                l_aux04, _ = self.occ_loss(outputs["occ_logits_04"], gt04, bits04, mix04)
                l_cur = l_cur + 0.3 * l_aux04
            total = l_cur
            parts["occ"] = p_cur["total"]
            parts["ce"] = p_cur["ce"]
            parts["dice"] = p_cur["dice"]
        else:
            gt_cur = batch["gt_sem_04"].to(device, non_blocking=True)
            bits_cur = batch["source_bits_04"].to(device, non_blocking=True)
            mix_cur = batch["mixed_mask_04"].to(device, non_blocking=True)
            l_cur, p_cur = self.occ_loss(outputs["occ_logits_04"], gt_cur, bits_cur, mix_cur)
            total = l_cur
            parts["occ"] = p_cur["total"]
            parts["ce"] = p_cur["ce"]
            parts["dice"] = p_cur["dice"]

        # 2. 3D Voxel Flow + optional 0.5 s SE(3) displacement + dynamic decoupling mask
        if "flow_vel_04" in outputs and "gt_flow_vel_04" in batch:
            gt04_f = batch["gt_sem_04"].to(device, non_blocking=True).long()
            gf = batch["gt_flow_vel_04"].to(device, non_blocking=True)
            fv = batch["flow_valid_04"].to(device, non_blocking=True)
            l_flow, p_flow = self.flow_loss(outputs["flow_vel_04"], gf, gt04_f, fv)

            if "flow_fwd05_04" in outputs and "gt_flow_fwd05_04" in batch:
                gd = batch["gt_flow_fwd05_04"].to(device, non_blocking=True)
                dv = batch["flow_fwd05_valid_04"].to(device, non_blocking=True)
                l_disp, _ = self.disp_loss(outputs["flow_fwd05_04"], gd, gt04_f, dv)
                l_flow = l_flow + 0.5 * l_disp

            total = total + self.flow_weight * l_flow
            parts["flow"] = p_flow["flow_total"]
            parts["flow_mov"] = p_flow["flow_moving"]

            # Dynamic moving-Thing mask supervision for R-DFlow (strictly on valid occupied voxels!)
            if "dyn_logits_04" in outputs or "dyn_logits_mid" in outputs:
                is_thing = (gt04_f == THING_CLASSES[0]) | (gt04_f == THING_CLASSES[1]) | (gt04_f == THING_CLASSES[2])
                is_mov_04 = (is_thing & fv & (torch.linalg.norm(gf.float(), dim=-1) > 0.3)).float().unsqueeze(1)
                val_04 = ((gt04_f != IGNORE_INDEX) & (gt04_f != FREE_CLASS) & fv).unsqueeze(1)
                l_dyn = total.new_tensor(0.0)
                if "dyn_logits_04" in outputs:
                    l_dyn = l_dyn + _binary_dyn_mask_loss(outputs["dyn_logits_04"], is_mov_04, val_04)
                if "dyn_logits_mid" in outputs:
                    mid_sz = outputs["dyn_logits_mid"].shape[2:]
                    is_mov_mid = (F.adaptive_max_pool3d(is_mov_04, mid_sz) > 0.5).float()
                    val_mid = F.adaptive_max_pool3d(val_04.float(), mid_sz) > 0.5
                    l_dyn = l_dyn + _binary_dyn_mask_loss(outputs["dyn_logits_mid"], is_mov_mid, val_mid)
                total = total + self.dyn_mask_weight * l_dyn
                parts["dyn"] = float(l_dyn.detach().item())
        else:
            parts["flow"] = 0.0
            parts["flow_mov"] = 0.0

        # 3. 4D Future Forecasting loss across horizons t+0.5..2.0 s (0.4 m)
        if "future_logits_04" in outputs and "future_gt_sem_04" in batch:
            fut_preds = outputs["future_logits_04"]
            fut_gts = batch["future_gt_sem_04"].to(device, non_blocking=True)
            H = len(fut_preds)
            w_sum = 0.0
            l_fut_sum = total.new_tensor(0.0)
            for h in range(H):
                wh = self.horizon_weights[h] if h < len(self.horizon_weights) else 0.7
                fl = fut_preds[h]
                if fl.shape[2:] != fut_gts.shape[2:]:
                    fl = safe_trilinear_upsample(fl, fut_gts.shape[2:])
                lh, _ = self.fut_occ_loss(fl, fut_gts[:, h])
                l_fut_sum = l_fut_sum + wh * lh
                w_sum += wh
            l_fut = l_fut_sum / max(w_sum, 1e-6)
            total = total + self.future_weight * l_fut
            parts["future"] = float(l_fut.detach().item())
        else:
            parts["future"] = 0.0

        parts["total"] = float(total.detach().item())
        return total, parts
