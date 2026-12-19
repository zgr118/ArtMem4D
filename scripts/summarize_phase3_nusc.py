#!/usr/bin/env python3
"""Summarize Phase 3 Occ3D-nuScenes External Generalization Results into Markdown."""

from __future__ import annotations

import json
from pathlib import Path

EVAL_DIR = Path("./eval_results")
OUT_MD = EVAL_DIR / "PHASE3_NUSCENES.md"

ROWS = [
    ("N1: Naive Warp-4D (nuScenes)",   "p3_n1_nusc_naive_4d"),
    ("N2: ArtMem4D-Gen (nuScenes)",    "p3_n2_nusc_artmem4d"),
]


def _f(v, p=2):
    return "-" if v is None else f"{v:.{p}f}"


def main() -> None:
    lines = [
        "# ArtMem4D Phase 3 External Real-World Generalization: Occ3D-nuScenes (150 Val Scenes, 4D Forecasting + Rear-Occlusion Stress Test)",
        "",
        "## Table 1: Official Occ3D-nuScenes 4D Benchmark (Clean Full-Sensor Val)",
        "",
        "| Model | Geo IoU | Official mIoU | All-Vox mIoU | 8-FG mIoU | MovEPE↓ | mAVE↓ | Fut0.5s | Fut1.0s | Fut1.5s | Fut2.0s | FutAvg | ms/f | VRAM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    t2 = [
        "",
        "## Table 2: Zero-Retrain Rear-Sector Occlusion Stress Test (Current-Frame Rear Cam/LiDAR/Radar Masked)",
        "",
        "| Model | Overall mIoU (Occ) | Rear-Blind Geo IoU | Rear-Blind mIoU | Rear-Blind FG mIoU | Clean Rear mIoU | Retention% |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, rname in ROWS:
        p = EVAL_DIR / f"{rname}_val.json"
        if not p.exists():
            lines.append(f"| {label} | *pending* | | | | | | | | | | | | |")
            continue
        d = json.loads(p.read_text())
        cl = d["clean"]
        oc = d["rear_occlusion"]
        cm, al, fl, fu, rt = cl["official_cam_mask"], cl["all_voxels"], cl["flow_3d"], cl["future_forecasting"], cl["runtime"]
        lines.append(
            f"| {label} | {_f(cm['geo_iou'])} | **{_f(cm['sem_miou'])}** | {_f(al['sem_miou'])} | **{_f(cm['fg_miou'])}** "
            f"| {_f(fl['moving_fg_epe_mps'], 3)} | {_f(fl['mAVE_fg_mps'], 3)} "
            f"| {_f(fu['t+0.5s']['sem_miou'])} | {_f(fu['t+1.0s']['sem_miou'])} | {_f(fu['t+1.5s']['sem_miou'])} | {_f(fu['t+2.0s']['sem_miou'])} "
            f"| **{_f(fu['avg_future']['sem_miou'])}** | {_f(rt['mean_ms'], 1)} | {_f(rt['peak_vram_gb'], 2)}G |"
        )
        r_cl = cl["rear_sector_cam_mask"]["sem_miou"]
        r_oc = oc["rear_sector_cam_mask"]
        ret = 100.0 * r_oc["sem_miou"] / max(r_cl, 1e-4)
        t2.append(
            f"| {label} | {_f(oc['official_cam_mask']['sem_miou'])} | **{_f(r_oc['geo_iou'])}** | **{_f(r_oc['sem_miou'])}** "
            f"| **{_f(r_oc['fg_miou'])}** | {_f(r_cl)} | {ret:.1f}% |"
        )

    OUT_MD.write_text("\n".join(lines + t2) + "\n")
    print(f"Updated {OUT_MD}")


if __name__ == "__main__":
    main()
