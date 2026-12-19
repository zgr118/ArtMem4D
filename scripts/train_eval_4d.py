#!/usr/bin/env python3
"""Unified 4D Training & Locked-Protocol Evaluation Runner for Phase 1 Baselines & Phase 2 ArtMem4D."""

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
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

ARTMEM_ROOT = Path(".")
sys.path.insert(0, str(ARTMEM_ROOT / "src"))

from artmem4d.dataset_4d import HaulRig3D4DDataset, artmem4d_collate_fn
from artmem4d.evaluator_4d import Evaluator4D
from artmem4d.losses_4d import MultiTask4DLoss, compute_class_weights
from artmem4d.models.artmem4d import ArtMem4D
from artmem4d.models.baselines_4d import Baseline4DNet
from artmem4d.panoptic_tracker import Panoptic4DTracker
from artmem4d.taxonomy import GRID_02_SHAPE, GRID_02_VOXEL_M, GRID_04_SHAPE, GRID_04_VOXEL_M


PHASE1_VARIANTS = ("naive_warp_4f", "vision_4d", "lidar_4d", "mm_rec_mem_4d", "dense_02_4d")
PHASE2_VARIANTS = ("m0_base", "m1_tsm", "m2_rdflow", "m3_sparse_c2f", "m4_artmem4d_full")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model_and_ds_cfg(args: argparse.Namespace) -> tuple[torch.nn.Module, dict[str, Any], str]:
    if args.variant in PHASE1_VARIANTS:
        model = Baseline4DNet(
            variant=args.variant,
            num_history=args.num_history,
            base_ch=args.base_ch,
            cam_ch=args.cam_ch,
            bptt_steps=args.bptt_steps,
            pretrained=not args.no_pretrained,
        )
        res = "0.2m" if args.variant == "dense_02_4d" else "0.4m"
    else:
        cfg_map = {
            "m0_base": dict(use_atge=True, use_tsm=False, use_rdflow=False, use_sparse_c2f=False, use_art_forecaster=False),
            "m1_tsm": dict(use_atge=True, use_tsm=True, use_rdflow=False, use_sparse_c2f=False, use_art_forecaster=False),
            "m2_rdflow": dict(use_atge=True, use_tsm=True, use_rdflow=True, use_sparse_c2f=False, use_art_forecaster=False),
            "m3_sparse_c2f": dict(use_atge=True, use_tsm=True, use_rdflow=True, use_sparse_c2f=True, use_art_forecaster=False),
            "m4_artmem4d_full": dict(use_atge=True, use_tsm=True, use_rdflow=True, use_sparse_c2f=True, use_art_forecaster=True),
        }
        mcfg = cfg_map[args.variant]
        model = ArtMem4D(
            num_history=args.num_history,
            base_ch=args.base_ch,
            cam_ch=args.cam_ch,
            bptt_steps=args.bptt_steps,
            c2f_rho=args.c2f_rho,
            pretrained=not args.no_pretrained,
            **mcfg,
        )
        res = "0.2m" if mcfg["use_sparse_c2f"] else "0.4m"

    ds_cfg = dict(
        num_history=args.num_history,
        num_future=args.num_future,
        load_rgb=model.use_rgb,
        load_lidar=model.use_lidar,
        load_radar=model.use_radar,
        load_occ02=(res == "0.2m"),
        unpack_dense_02_aux=False,
        unpack_dense_04_aux=True,
        load_future_02=False,
        build_articulation_prior=False,
    )
    return model, ds_cfg, res


def _scatter_sparse_02_preds(
    pred_04_t: torch.Tensor,          # (B, 192, 128, 37) uint8 on GPU
    active_coords: torch.Tensor,      # (N_act, 4) int32
    active_logits: torch.Tensor,      # (N_act, 14)
) -> np.ndarray:
    """Fast GPU uint8 scatter of Sparse-C2F active 0.2 m predictions onto upsampled 0.4 m base (<1 ms, 7 MB)."""
    pred_02_t = pred_04_t.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
    act_cls = active_logits.argmax(dim=1).to(torch.uint8)
    c = active_coords.long()
    pred_02_t[c[:, 0], c[:, 1], c[:, 2], c[:, 3]] = act_cls
    return pred_02_t.cpu().numpy()


@torch.no_grad()
def evaluate_split_4d(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    res: str,
    full_4d_eval: bool = False,
    max_batches: int = 0,
    tag: str = "",
) -> dict[str, Any]:
    model.eval()
    ev04 = Evaluator4D(grid_shape=GRID_04_SHAPE, voxel_size=GRID_04_VOXEL_M)
    ev02 = Evaluator4D(grid_shape=GRID_02_SHAPE, voxel_size=GRID_02_VOXEL_M) if (full_4d_eval or res == "0.2m") else None
    tracker04 = Panoptic4DTracker(voxel_size=GRID_04_VOXEL_M) if full_4d_eval else None
    tracker02 = Panoptic4DTracker(voxel_size=GRID_02_VOXEL_M) if full_4d_eval else None

    torch.cuda.reset_peak_memory_stats(device)
    t_all = time.time()

    for b_idx, batch in enumerate(loader):
        if max_batches > 0 and b_idx >= max_batches:
            break

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with autocast(dtype=torch.float16):
            outputs = model(batch, device)
            pred_04_t = outputs["occ_logits_04"].argmax(dim=1).to(torch.uint8)
            pred_04_np = pred_04_t.cpu().numpy()
            flow_04_np = outputs["flow_vel_04"].permute(0, 2, 3, 4, 1).float().cpu().numpy()
            disp05_04_np = (
                outputs["flow_fwd05_04"].permute(0, 2, 3, 4, 1).float().cpu().numpy()
                if "flow_fwd05_04" in outputs
                else None
            )
            if "active_logits_02" in outputs:
                pred_02_np = _scatter_sparse_02_preds(pred_04_t, outputs["active_coords_02"], outputs["active_logits_02"])
            elif "occ_logits_02" in outputs:
                pred_02_np = outputs["occ_logits_02"].argmax(dim=1).to(torch.uint8).cpu().numpy()
            else:
                pred_02_np = None
            if "future_logits_04" in outputs:
                fut_preds_04 = []
                for fl in outputs["future_logits_04"]:
                    if fl.shape[2:] != GRID_04_SHAPE:
                        fl = torch.nn.functional.interpolate(fl, size=GRID_04_SHAPE, mode="trilinear", align_corners=False)
                    fut_preds_04.append(fl.argmax(dim=1).to(torch.uint8).cpu().numpy())
            else:
                fut_preds_04 = None
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)

        B = pred_04_np.shape[0]
        if b_idx >= 2 or max_batches > 0:
            ev04.record_runtime(dt_ms / B, peak_gb)
            if ev02 is not None:
                ev02.record_runtime(dt_ms / B, peak_gb)

        gt04_np = batch["gt_sem_04"].numpy().astype(np.uint8)
        bits04_np = batch["source_bits_04"].numpy()
        mix04_np = batch["mixed_mask_04"].numpy()
        hbits04_np = batch["hist_vis_bits_04"].numpy()
        gt_inst04_np = batch["gt_inst_04"].numpy().astype(np.uint32)
        gt_vel04_np = batch["gt_flow_vel_04"].numpy()
        gt_disp04_np = batch["gt_flow_fwd05_04"].numpy() if "gt_flow_fwd05_04" in batch else None
        fv04_np = batch["flow_valid_04"].numpy()
        dv04_np = batch["flow_fwd05_valid_04"].numpy() if "flow_fwd05_valid_04" in batch else None
        fut_gt04_np = batch["future_gt_sem_04"].numpy().astype(np.uint8) if "future_gt_sem_04" in batch else None

        T_wc = batch["T_world_tractor"].numpy()
        T_wtb = batch["T_world_trailer_box"].numpy()
        T_wcb = batch["T_world_tractor_box"].numpy()
        prev_T_wtb = batch["prev_T_world_trailer_box"].numpy()
        t_ext = batch["trailer_extent_m"].numpy()
        c_ext = batch["tractor_extent_m"].numpy()

        gt02_np = batch["gt_sem_02"].numpy().astype(np.uint8) if "gt_sem_02" in batch else None
        bits02_np = batch["source_bits_02"].numpy() if "source_bits_02" in batch else None
        mix02_np = batch["mixed_mask_02"].numpy() if "mixed_mask_02" in batch else None

        for i in range(B):
            sid = batch["scene_id"][i]
            apos = int(batch["anchor_pos"][i])
            yaw = float(batch["yaw_deg"][i])
            cat = batch["category"][i]
            fam = batch["family"][i]
            wprof = batch["weather_profile"][i]

            p_inst04 = tracker04.update(sid, apos, T_wc[i], pred_04_np[i], pred_flow_vel=flow_04_np[i], flow_scale=1) if tracker04 is not None else None
            fut_gt_d = {h + 1: fut_gt04_np[i, h] for h in range(fut_gt04_np.shape[1])} if fut_gt04_np is not None else None
            fut_pr_d = {h + 1: fut_preds_04[h][i] for h in range(len(fut_preds_04))} if fut_preds_04 is not None else None

            ev04.update_sample(
                pred_sem=pred_04_np[i],
                gt_sem=gt04_np[i],
                source_bits=bits04_np[i],
                mixed_mask=mix04_np[i],
                T_world_tractor=T_wc[i],
                T_world_trailer_box=T_wtb[i],
                T_world_tractor_box=T_wcb[i],
                trailer_extent_m=t_ext[i],
                tractor_extent_m=c_ext[i],
                yaw_deg=yaw,
                category=cat,
                family=fam,
                weather_profile=wprof,
                hist_vis_bits=hbits04_np[i],
                prev_T_world_trailer_box=prev_T_wtb[i],
                gt_flow_vel=gt_vel04_np[i],
                pred_flow_vel=flow_04_np[i],
                flow_valid=fv04_np[i],
                gt_flow_fwd05=gt_disp04_np[i] if (disp05_04_np is not None and gt_disp04_np is not None) else None,
                pred_flow_fwd05=disp05_04_np[i] if disp05_04_np is not None else None,
                flow_fwd05_valid=dv04_np[i] if (disp05_04_np is not None and dv04_np is not None) else None,
                future_gt_sems=fut_gt_d,
                future_pred_sems=fut_pr_d,
                gt_inst=gt_inst04_np[i] if full_4d_eval else None,
                pred_inst=p_inst04,
                scene_id=sid,
                anchor_pos=apos,
            )

            if ev02 is not None and gt02_np is not None:
                p02 = pred_02_np[i] if pred_02_np is not None else pred_04_np[i].repeat(2, axis=0).repeat(2, axis=1).repeat(2, axis=2)
                xyz02 = batch["occ02_xyz"][i].numpy()
                hbits02_sp = batch["occ02_hist_vis_bits"][i].numpy()
                hbits02 = np.zeros(GRID_02_SHAPE, dtype=np.uint8)
                if len(xyz02) > 0:
                    hbits02[xyz02[:, 0], xyz02[:, 1], xyz02[:, 2]] = hbits02_sp

                gt_inst02 = None
                p_inst02 = None
                if full_4d_eval and tracker02 is not None:
                    inst02_sp = batch["occ02_inst"][i].numpy().astype(np.uint32)
                    gt_inst02 = np.full(GRID_02_SHAPE, np.uint32(0xFFFFFFFF), dtype=np.uint32)
                    if len(xyz02) > 0:
                        gt_inst02[xyz02[:, 0], xyz02[:, 1], xyz02[:, 2]] = inst02_sp
                    # Zero-copy flow_scale=2 indexing (eliminates 87 MB/frame repeat!)
                    p_inst02 = tracker02.update(sid, apos, T_wc[i], p02, pred_flow_vel=flow_04_np[i], flow_scale=2)

                ev02.update_sample(
                    pred_sem=p02,
                    gt_sem=gt02_np[i],
                    source_bits=bits02_np[i],
                    mixed_mask=mix02_np[i],
                    T_world_tractor=T_wc[i],
                    T_world_trailer_box=T_wtb[i],
                    T_world_tractor_box=T_wcb[i],
                    trailer_extent_m=t_ext[i],
                    tractor_extent_m=c_ext[i],
                    yaw_deg=yaw,
                    category=cat,
                    family=fam,
                    weather_profile=wprof,
                    hist_vis_bits=hbits02,
                    prev_T_world_trailer_box=prev_T_wtb[i],
                    gt_inst=gt_inst02,
                    pred_inst=p_inst02,
                    scene_id=sid,
                    anchor_pos=apos,
                )
                if len(xyz02) > 0:
                    sem02_sp = gt02_np[i][xyz02[:, 0], xyz02[:, 1], xyz02[:, 2]]
                    vel02_sp = batch["occ02_flow_vel"][i].numpy()
                    fv02_sp = batch["occ02_flow_valid"][i].numpy()
                    pred_vel02_sp = flow_04_np[i][xyz02[:, 0] // 2, xyz02[:, 1] // 2, xyz02[:, 2] // 2]
                    ev02.flow_acc.update(sem02_sp, vel02_sp, pred_vel02_sp, fv02_sp)

        if full_4d_eval and ((b_idx + 1) % 75 == 0 or (b_idx + 1) == len(loader)):
            print(f"    [Eval {tag} {b_idx+1:4d}/{len(loader):4d}] elapsed={time.time()-t_all:.1f}s", flush=True)

    out = {
        "eval_seconds": round(time.time() - t_all, 1),
        "metrics_04m": ev04.summarize(),
    }
    if ev02 is not None:
        out["metrics_02m"] = ev02.summarize()
    return out


def format_brief_4d(res: dict[str, Any], primary_key: str = "metrics_04m") -> str:
    m = res[primary_key]
    ov = m["overall"]
    ms = m["memory_slices"]
    fl = m["flow_3d"]
    fu = res["metrics_04m"]["future_forecasting"]
    gh = m["trailer_ghosting"]
    mov_epe = fl.get("moving_thing", {}).get("epe_mps", None)
    mave = fl.get("mAVE_thing_mps", None)
    fut_avg = fu.get("avg_future", {}).get("sem_miou", 0.0)
    pq_s = f" PQ={m['panoptic_3d']['PQ']:.1f}" if m["panoptic_3d"].get("evaluated") else ""
    vpq_s = f" VPQ4={m['panoptic_4d_vpq']['VPQ_W4_2.0s']['PQ']:.1f}" if m["panoptic_4d_vpq"].get("VPQ_W4_2.0s", {}).get("evaluated") else ""
    return (
        f"Geo={ov['geo_iou']:.2f} Sem={ov['sem_miou']:.2f} FG={ov['fg_miou']:.2f} | "
        f"Mem1.5s={ms['shadow_recoverable_1_5s'].get('occ_sem_acc', 0.0):.1f} "
        f"GhostFP={gh.get('ghost_fp_occ_pct')}% | "
        f"MovEPE={mov_epe} mAVE={mave} | FutAvg={fut_avg:.2f}{pq_s}{vpq_s}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument(
        "--variant",
        type=str,
        required=True,
        choices=list(PHASE1_VARIANTS) + list(PHASE2_VARIANTS),
    )
    parser.add_argument("--num-history", type=int, default=3)
    parser.add_argument("--num-future", type=int, default=4)
    parser.add_argument("--bptt-steps", type=int, default=2)
    parser.add_argument("--c2f-rho", type=float, default=0.08)
    parser.add_argument("--base-ch", type=int, default=32)
    parser.add_argument("--cam-ch", type=int, default=64)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--supervision", type=str, default="full", choices=["full", "paws"])
    parser.add_argument("--flow-weight", type=float, default=0.15)
    parser.add_argument("--future-weight", type=float, default=0.40)
    parser.add_argument("--sparse-02-weight", type=float, default=0.80)
    parser.add_argument("--dyn-mask-weight", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--val-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--eval-start-pos", type=int, default=5)
    parser.add_argument("--eval-end-pos", type=int, default=35)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--eval-only", type=str, default="")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = ARTMEM_ROOT / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = ARTMEM_ROOT / "eval_results"
    eval_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    model, ds_cfg, res = build_model_and_ds_cfg(args)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    primary_key = "metrics_02m" if res == "0.2m" else "metrics_04m"
    print(
        f"[{args.run_name}] variant={args.variant} res={res} sup={args.supervision} K={args.num_history} "
        f"H={args.num_future} bptt={args.bptt_steps} rho={args.c2f_rho} bs={args.batch_size}x{args.grad_accum} "
        f"params={n_params:.2f}M",
        flush=True,
    )

    eval_ds_cfg = dict(ds_cfg)
    eval_ds_cfg["load_occ02"] = True

    val_ds_fast = HaulRig3D4DDataset(
        split="val", eval_start_pos=args.eval_start_pos, eval_end_pos=args.eval_end_pos,
        augment=False, **ds_cfg,
    )
    val_ds_full = HaulRig3D4DDataset(
        split="val", eval_start_pos=args.eval_start_pos, eval_end_pos=args.eval_end_pos,
        augment=False, **eval_ds_cfg,
    )
    test_ds_full = HaulRig3D4DDataset(
        split="test", eval_start_pos=args.eval_start_pos, eval_end_pos=args.eval_end_pos,
        augment=False, **eval_ds_cfg,
    )

    val_loader_fast = DataLoader(
        val_ds_fast, batch_size=args.val_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, collate_fn=artmem4d_collate_fn,
    )
    val_loader_full = DataLoader(
        val_ds_full, batch_size=args.val_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, collate_fn=artmem4d_collate_fn,
    )
    test_loader_full = DataLoader(
        test_ds_full, batch_size=args.val_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, collate_fn=artmem4d_collate_fn,
    )

    if args.eval_only:
        ckpt = torch.load(args.eval_only, map_location=device)
        model.load_state_dict(ckpt["model"])
        test_res = evaluate_split_4d(model, test_loader_full, device, res, full_4d_eval=True, max_batches=args.max_eval_batches, tag="TEST")
        print("TEST 0.4m:", format_brief_4d(test_res, "metrics_04m"))
        print("TEST 0.2m:", format_brief_4d(test_res, "metrics_02m"))
        with open(eval_dir / f"{args.run_name}_test.json", "w") as f:
            json.dump(test_res, f, indent=2)
        return

    train_ds = HaulRig3D4DDataset(split="train", augment=True, **ds_cfg)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.workers, pin_memory=True, collate_fn=artmem4d_collate_fn,
    )

    class_weights = compute_class_weights()
    criterion = MultiTask4DLoss(
        class_weights=class_weights,
        supervision_mode=args.supervision,
        flow_weight=args.flow_weight,
        future_weight=args.future_weight,
        sparse_02_weight=args.sparse_02_weight,
        dyn_mask_weight=args.dyn_mask_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = args.max_train_batches if args.max_train_batches > 0 else len(train_loader)
    opt_steps_per_epoch = max(steps_per_epoch // args.grad_accum, 1)
    total_opt_steps = max(args.epochs * opt_steps_per_epoch, 1)
    warmup_steps = min(opt_steps_per_epoch, max(total_opt_steps // 12, 1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(total_opt_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler(enabled=True)

    best_val_score = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        t_ep = time.time()
        loss_acc = {"occ": 0.0, "flow": 0.0, "flow_mov": 0.0, "future": 0.0, "dyn": 0.0, "total": 0.0}
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for b_idx, batch in enumerate(train_loader):
            if args.max_train_batches > 0 and b_idx >= args.max_train_batches:
                break

            with autocast(dtype=torch.float16):
                outputs = model(batch, device)
                loss, parts = criterion(outputs, batch, device, res=res)
                loss_scaled = loss / float(args.grad_accum)

            scaler.scale(loss_scaled).backward()

            if ((b_idx + 1) % args.grad_accum == 0) or ((b_idx + 1) == steps_per_epoch):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= scale_before:
                    scheduler.step()

            for k in loss_acc:
                loss_acc[k] += parts.get(k, 0.0)
            n_steps += 1

            if (b_idx + 1) % 200 == 0 or (b_idx + 1) == steps_per_epoch:
                lr_now = optimizer.param_groups[0]["lr"]
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                print(
                    f"  Ep {epoch:02d}/{args.epochs:02d} [{b_idx+1:4d}/{steps_per_epoch:4d}] "
                    f"tot={loss_acc['total']/n_steps:.3f} (occ={loss_acc['occ']/n_steps:.3f} "
                    f"flw={loss_acc['flow']/n_steps:.3f} mov={loss_acc['flow_mov']/n_steps:.3f} "
                    f"fut={loss_acc['future']/n_steps:.3f} dyn={loss_acc['dyn']/n_steps:.3f}) "
                    f"lr={lr_now:.2e} vram={vram_gb:.1f}GB ({time.time()-t_ep:.0f}s)",
                    flush=True,
                )

        ep_rec: dict[str, Any] = {
            "epoch": epoch,
            "train_seconds": round(time.time() - t_ep, 1),
            "peak_train_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 2),
            "train_loss": {k: round(v / max(n_steps, 1), 4) for k, v in loss_acc.items()},
        }

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val_res = evaluate_split_4d(
                model, val_loader_fast, device, res, full_4d_eval=False, max_batches=args.max_eval_batches, tag="VAL_FAST"
            )
            val_miou = val_res[primary_key]["overall"]["sem_miou"]
            val_fut = val_res["metrics_04m"]["future_forecasting"].get("avg_future", {}).get("sem_miou", 0.0)
            # Model selection by primary occupancy mIoU + 0.15 * future mIoU (prevents picking noisy single-task spike)
            val_score = val_miou + 0.15 * val_fut
            print(f"  [VAL Ep {epoch:02d}] {format_brief_4d(val_res, primary_key)} ({val_res['eval_seconds']}s)", flush=True)
            ep_rec["val_primary_sem_miou"] = val_miou
            ep_rec["val_fut_avg_miou"] = val_fut
            ep_rec["val_composite_score"] = round(val_score, 3)
            if val_score > best_val_score:
                best_val_score = val_score
                torch.save({"epoch": epoch, "model": model.state_dict(), "val_miou": val_miou, "val_score": val_score}, run_dir / "best.pt")
                with open(run_dir / "best_val_fast.json", "w") as f:
                    json.dump(val_res, f, indent=2)

        history.append(ep_rec)
        with open(run_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    best_ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model"])
    print(f"\n[{args.run_name}] Full 4D Evaluation of best ckpt (ep={best_ckpt['epoch']}, val_miou={best_ckpt['val_miou']:.2f})...", flush=True)

    val_full = evaluate_split_4d(model, val_loader_full, device, res, full_4d_eval=True, max_batches=args.max_eval_batches, tag="VAL")
    test_full = evaluate_split_4d(model, test_loader_full, device, res, full_4d_eval=True, max_batches=args.max_eval_batches, tag="TEST")

    print(f"[{args.run_name}] FINAL VAL  0.4m: {format_brief_4d(val_full, 'metrics_04m')}", flush=True)
    print(f"[{args.run_name}] FINAL VAL  0.2m: {format_brief_4d(val_full, 'metrics_02m')}", flush=True)
    print(f"[{args.run_name}] FINAL TEST 0.4m: {format_brief_4d(test_full, 'metrics_04m')}", flush=True)
    print(f"[{args.run_name}] FINAL TEST 0.2m: {format_brief_4d(test_full, 'metrics_02m')}", flush=True)

    with open(run_dir / "val_metrics_4d.json", "w") as f:
        json.dump(val_full, f, indent=2)
    with open(run_dir / "test_metrics_4d.json", "w") as f:
        json.dump(test_full, f, indent=2)

    if args.max_train_batches == 0 and args.max_eval_batches == 0:
        with open(eval_dir / f"{args.run_name}_val.json", "w") as f:
            json.dump(val_full, f, indent=2)
        with open(eval_dir / f"{args.run_name}_test.json", "w") as f:
            json.dump(test_full, f, indent=2)
        print(f"Saved official 4D results -> {eval_dir / f'{args.run_name}_test.json'}", flush=True)


if __name__ == "__main__":
    main()
