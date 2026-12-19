#!/usr/bin/env python3
"""Summarize Phase 1 Baselines + Phase 2 ArtMem4D Progressive Ablations into Markdown tables."""

from __future__ import annotations

import json
from pathlib import Path

EVAL_DIR = Path("./eval_results")
RUNS_DIR = Path("./runs")
OUT_MD = EVAL_DIR / "PHASE2_ABLATIONS.md"

ROWS = [
    ("B0: SF-ArtOcc (1f)",       "p1_b0_pa_artocc_1f",   "1f", "0.4m->0.2m"),
    ("B1: Naive Warp-4f",        "p1_b1_naive_warp_4f",  "4f", "0.4m->0.2m"),
    ("B4: MM-RecMem-4D",         "p1_b4_mm_rec_mem_4d",  "4f", "0.4m->0.2m"),
    ("B5: Dense-0.2m-4D",        "p1_b5_dense_02_4d",    "4f", "Dense 0.2m"),
    ("M0: Base + ATGE + PAWS",   "p2_m0_base_atge_paws", "4f", "0.4m->0.2m"),
    ("M1: M0 + TSM-Bank",        "p2_m1_plus_tsm_bank",  "4f", "0.4m->0.2m"),
    ("M2: M1 + R-DFlow",         "p2_m2_plus_rdflow",    "4f", "0.4m->0.2m"),
    ("M3: M2 + Sparse-C2F",      "p2_m3_plus_sparse_c2f","4f", "Sparse 0.2m"),
    ("M4: ArtMem4D (Full)",      "p2_m4_artmem4d_full",  "4f", "Sparse 0.2m"),
]


def _fmt(val, prec=2):
    if val is None:
        return "-"
    return f"{val:.{prec}f}"


def main() -> None:
    lines = [
        "# ArtMem4D Phase 2 Progressive Ablations vs. Phase 1 Baselines (Held-Out Test, Locked Window [5..35], 1,147 Frames)",
        "",
        "## Table 1: Unified 4D Main Benchmark & Progressive Ablation Matrix",
        "",
        "| Model | Win | Head | 0.4m Geo | 0.4m mIoU | 0.4m FG | 0.2m Geo | 0.2m mIoU | 0.2m FG | MovEPE↓ | mAVE↓ | Fut0.5s | Fut1.0s | Fut1.5s | Fut2.0s | FutAvg | 0.4m PQ | 0.4m VPQ4 | 0.2m PQ | 0.2m VPQ4 | ms/f | VRAM |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    t2_lines = [
        "",
        "## Table 2: Trailer Blind Zones, Memory Recovery, Ghosting & Fine 0.2 m Foreground Breakdown",
        "",
        "| Model | Left | Right | Rear | Swing≥5° | Swing≥10° | Mem1.5s mIoU/Acc | Persist mIoU/Acc | 0.4m GhostFP%↓ | 0.2m RdLn | 0.2m Car | 0.2m Heavy | 0.2m VRU | 0.2m Obs | Best Ep (Val) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for label, run_name, win, head in ROWS:
        p = EVAL_DIR / f"{run_name}_test.json"
        if not p.exists():
            lines.append(f"| {label} | {win} | {head} | *pending* | | | | | | | | | | | | | | | | | | |")
            continue
        d = json.loads(p.read_text())
        m4 = d["metrics_04m"]
        m2 = d["metrics_02m"]
        fu = m4["future_forecasting"]
        fl = m4["flow_3d"]
        rt = m4.get("runtime", {})
        tz = m4["trailer_zones"]
        ms = m4["memory_slices"]
        pc2 = m2["overall"]["per_class_iou"]

        ep_str = "SF-ArtOcc 1f"
        hp = RUNS_DIR / run_name / "history.json"
        if hp.exists():
            h = json.loads(hp.read_text())
            vrows = [(x["epoch"], x.get("val_composite_score", x["val_primary_sem_miou"]), x["val_primary_sem_miou"]) for x in h if "val_primary_sem_miou" in x]
            if vrows:
                be, _, bv = max(vrows, key=lambda t: t[1])
                ep_str = f"ep{be} ({bv:.2f})"

        lines.append(
            f"| {label} | {win} | {head} "
            f"| {_fmt(m4['overall']['geo_iou'])} "
            f"| **{_fmt(m4['overall']['sem_miou'])}** "
            f"| {_fmt(m4['overall']['fg_miou'])} "
            f"| {_fmt(m2['overall']['geo_iou'])} "
            f"| **{_fmt(m2['overall']['sem_miou'])}** "
            f"| {_fmt(m2['overall']['fg_miou'])} "
            f"| {_fmt(fl.get('moving_thing', {}).get('epe_mps'), 3)} "
            f"| {_fmt(fl.get('mAVE_thing_mps'), 3)} "
            f"| {_fmt(fu.get('t+0.5s', {}).get('sem_miou'))} "
            f"| {_fmt(fu.get('t+1.0s', {}).get('sem_miou'))} "
            f"| {_fmt(fu.get('t+1.5s', {}).get('sem_miou'))} "
            f"| {_fmt(fu.get('t+2.0s', {}).get('sem_miou'))} "
            f"| **{_fmt(fu.get('avg_future', {}).get('sem_miou'))}** "
            f"| {_fmt(m4['panoptic_3d'].get('PQ'))} "
            f"| {_fmt(m4['panoptic_4d_vpq'].get('VPQ_W4_2.0s', {}).get('PQ'))} "
            f"| {_fmt(m2['panoptic_3d'].get('PQ'))} "
            f"| {_fmt(m2['panoptic_4d_vpq'].get('VPQ_W4_2.0s', {}).get('PQ'))} "
            f"| {_fmt(rt.get('mean_ms'), 1)} "
            f"| {_fmt(rt.get('peak_vram_gb'), 2)}G |"
        )

        m15 = ms["shadow_recoverable_1_5s"]
        mper = ms["shadow_persistent"]
        t2_lines.append(
            f"| {label} "
            f"| {_fmt(tz['left']['sem_miou'])} "
            f"| {_fmt(tz['right']['sem_miou'])} "
            f"| {_fmt(tz['rear']['sem_miou'])} "
            f"| {_fmt(tz['swing_same_ge5']['sem_miou'])} "
            f"| {_fmt(tz['swing_same_ge10']['sem_miou'])} "
            f"| {_fmt(m15['sem_miou'])}/{_fmt(m15['occ_sem_acc'], 1)} "
            f"| {_fmt(mper['sem_miou'])}/{_fmt(mper['occ_sem_acc'], 1)} "
            f"| {_fmt(m4['trailer_ghosting'].get('ghost_fp_occ_pct'), 3)} "
            f"| {_fmt(pc2.get('RoadLine'))} "
            f"| {_fmt(pc2.get('Car'))} "
            f"| {_fmt(pc2.get('HeavyVehicle'))} "
            f"| {_fmt(pc2.get('VRU'))} "
            f"| {_fmt(pc2.get('Obstacle'))} "
            f"| {ep_str} |"
        )

    out_text = "\n".join(lines + t2_lines) + "\n"
    OUT_MD.write_text(out_text)
    print(f"Updated {OUT_MD}")


if __name__ == "__main__":
    main()
