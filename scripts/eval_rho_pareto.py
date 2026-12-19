#!/usr/bin/env python3
"""Zero-retrain Sparse-C2F sparsity ratio (rho) Pareto evaluation on locked Held-Out Test split."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
from torch.utils.data import DataLoader

ARTMEM_ROOT = Path(".")
sys.path.insert(0, str(ARTMEM_ROOT / "src"))
sys.path.insert(0, str(ARTMEM_ROOT / "scripts"))

from artmem4d.dataset_4d import HaulRig3D4DDataset, artmem4d_collate_fn
from artmem4d.models.artmem4d import ArtMem4D
from train_eval_4d import evaluate_split_4d, format_brief_4d


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        type=str,
        default=str(ARTMEM_ROOT / "runs/p2_m4_artmem4d_full/best.pt"),
    )
    parser.add_argument(
        "--rhos",
        type=float,
        nargs="+",
        default=[0.04, 0.06, 0.12, 0.20],
    )
    parser.add_argument("--val-batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir = ARTMEM_ROOT / "eval_results"
    eval_dir.mkdir(parents=True, exist_ok=True)

    model = ArtMem4D(
        num_history=3,
        base_ch=32,
        cam_ch=64,
        bptt_steps=2,
        use_atge=True,
        use_tsm=True,
        use_rdflow=True,
        use_sparse_c2f=True,
        use_art_forecaster=True,
        c2f_rho=0.08,
        pretrained=False,
    ).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[Rho-Pareto] Loaded {args.ckpt} (ep={ckpt.get('epoch')}, val_miou={ckpt.get('val_miou')})", flush=True)

    test_ds = HaulRig3D4DDataset(
        split="test",
        eval_start_pos=5,
        eval_end_pos=35,
        num_history=3,
        num_future=4,
        load_rgb=True,
        load_lidar=True,
        load_radar=True,
        load_occ02=True,
        unpack_dense_02_aux=False,
        unpack_dense_04_aux=True,
        load_future_02=False,
        build_articulation_prior=False,
        augment=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=artmem4d_collate_fn,
    )

    for rho in args.rhos:
        tag_rho = f"{int(round(rho * 100)):03d}"
        out_path = eval_dir / f"p2b_rho_{tag_rho}_test.json"
        if out_path.exists():
            print(f"[Rho-Pareto] SKIP rho={rho:.2f} (already exists: {out_path})", flush=True)
            continue

        model.c2f_rho = float(rho)
        model.sparse_c2f.rho = float(rho)
        torch.cuda.empty_cache()
        print(f"\n[Rho-Pareto] Evaluating M4 with Sparse-C2F rho={rho:.2f} ({rho*100:.0f}% active voxels)...", flush=True)
        res = evaluate_split_4d(
            model, test_loader, device, res="0.2m", full_4d_eval=True, max_batches=0, tag=f"RHO_{rho:.2f}"
        )
        res["c2f_rho"] = float(rho)
        res["zero_retrain_from"] = str(args.ckpt)
        print(f"  [rho={rho:.2f}] TEST 0.4m: {format_brief_4d(res, 'metrics_04m')}", flush=True)
        print(f"  [rho={rho:.2f}] TEST 0.2m: {format_brief_4d(res, 'metrics_02m')}", flush=True)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)
        print(f"  Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
