#!/usr/bin/env python3
"""Summarize Phase 2B Temporal Window (K) and Sparse-C2F Sparsity (rho) Sweeps into Markdown."""

from __future__ import annotations

import json
from pathlib import Path

EVAL_DIR = Path("./eval_results")
OUT_MD = EVAL_DIR / "PHASE2B_SWEEPS.md"

K_ROWS = [
    ("K=0 (0.0s, SF-ArtOcc 1f)", "p1_b0_pa_artocc_1f",  "0.0 s", "1f"),
    ("K=1 (0.5s, ArtMem4D)",     "p2b_k1_artmem4d",     "0.5 s", "2f"),
    ("K=3 (1.5s, ArtMem4D M4)",  "p2_m4_artmem4d_full", "1.5 s", "4f"),
    ("K=5 (2.5s, ArtMem4D)",     "p2b_k5_artmem4d",     "2.5 s", "6f"),
]

RHO_ROWS = [
    ("Sparse-C2F rho=0.04 (4%, zero-retrain)",  "p2b_rho_004",         "4%"),
    ("Sparse-C2F rho=0.06 (6%, zero-retrain)",  "p2b_rho_006",         "6%"),
    ("Sparse-C2F rho=0.08 (8%, M4 default)",    "p2_m4_artmem4d_full", "8%"),
    ("Sparse-C2F rho=0.12 (12%, zero-retrain)", "p2b_rho_012",         "12%"),
    ("Sparse-C2F rho=0.20 (20%, zero-retrain)", "p2b_rho_020",         "20%"),
    ("Dense 0.2m rho=1.00 (B5 Dense-0.2m-4D)",  "p1_b5_dense_02_4d",   "100%"),
]


def _fmt(val, prec=2):
    if val is None:
        return "-"
    return f"{val:.{prec}f}"


def main() -> None:
    lines = [
        "# ArtMem4D Phase 2B Sensitivity Sweeps (Held-Out Test, Locked Window [5..35], 1,147 Frames)",
        "",
        "## Table 1: Temporal Memory Window Length Sensitivity (K in {0, 1, 3, 5})",
        "",
        "| Setting | Span | Frames | 0.4m Geo | 0.4m mIoU | 0.4m FG | 0.2m Geo | 0.2m mIoU | 0.2m FG | Mem1.5s Acc | MovEPE↓ | mAVE↓ | FutAvg | Fut2.0s | 0.2m VPQ4 | ms/f | VRAM |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, run_name, span, nf in K_ROWS:
        p = EVAL_DIR / f"{run_name}_test.json"
        if not p.exists():
            lines.append(f"| {label} | {span} | {nf} | *pending* | | | | | | | | | | | | | |")
            continue
        d = json.loads(p.read_text())
        m4, m2 = d["metrics_04m"], d["metrics_02m"]
        fl = m4["flow_3d"]
        fu = m4["future_forecasting"]
        rt = m4.get("runtime", {})
        lines.append(
            f"| {label} | {span} | {nf} "
            f"| {_fmt(m4['overall']['geo_iou'])} | **{_fmt(m4['overall']['sem_miou'])}** | {_fmt(m4['overall']['fg_miou'])} "
            f"| {_fmt(m2['overall']['geo_iou'])} | **{_fmt(m2['overall']['sem_miou'])}** | {_fmt(m2['overall']['fg_miou'])} "
            f"| {_fmt(m4['memory_slices']['shadow_recoverable_1_5s'].get('occ_sem_acc'), 1)} "
            f"| {_fmt(fl.get('moving_thing', {}).get('epe_mps'), 3)} | {_fmt(fl.get('mAVE_thing_mps'), 3)} "
            f"| **{_fmt(fu.get('avg_future', {}).get('sem_miou'))}** | {_fmt(fu.get('t+2.0s', {}).get('sem_miou'))} "
            f"| {_fmt(m2['panoptic_4d_vpq'].get('VPQ_W4_2.0s', {}).get('PQ'))} "
            f"| {_fmt(rt.get('mean_ms'), 1)} | {_fmt(rt.get('peak_vram_gb'), 2)}G |"
        )

    lines += [
        "",
        "## Table 2: Sparse-C2F Sparsity Ratio (rho) Compute-Accuracy Pareto Curve",
        "",
        "| Setting | Active 0.2m | 0.2m Geo | 0.2m mIoU | 0.2m FG | 0.2m RdLn | 0.2m Car | 0.2m Heavy | 0.2m VRU | 0.2m PQ | 0.2m VPQ4 | ms/f | VRAM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, run_name, pct in RHO_ROWS:
        p = EVAL_DIR / f"{run_name}_test.json"
        if not p.exists():
            lines.append(f"| {label} | {pct} | *pending* | | | | | | | | | | |")
            continue
        d = json.loads(p.read_text())
        m4, m2 = d["metrics_04m"], d["metrics_02m"]
        pc2 = m2["overall"]["per_class_iou"]
        rt = m4.get("runtime", {})
        lines.append(
            f"| {label} | {pct} "
            f"| **{_fmt(m2['overall']['geo_iou'])}** | **{_fmt(m2['overall']['sem_miou'])}** | **{_fmt(m2['overall']['fg_miou'])}** "
            f"| {_fmt(pc2.get('RoadLine'))} | {_fmt(pc2.get('Car'))} | {_fmt(pc2.get('HeavyVehicle'))} | {_fmt(pc2.get('VRU'))} "
            f"| {_fmt(m2['panoptic_3d'].get('PQ'))} | {_fmt(m2['panoptic_4d_vpq'].get('VPQ_W4_2.0s', {}).get('PQ'))} "
            f"| {_fmt(rt.get('mean_ms'), 1)} | {_fmt(rt.get('peak_vram_gb'), 2)}G |"
        )

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Updated {OUT_MD}")


if __name__ == "__main__":
    main()
