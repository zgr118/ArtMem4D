#!/usr/bin/env python3
"""Build fast cached 5-Radar index for Occ3D-nuScenes (all trainval samples) & verify sensor alignment."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from pyquaternion import Quaternion
from nuscenes.utils.data_classes import RadarPointCloud

NUSC_ROOT = Path("data/nuscenes")
OUT_DIR = Path("./cache_nusc")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RADAR_CHANNELS = [
    "RADAR_FRONT",
    "RADAR_FRONT_LEFT",
    "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT",
    "RADAR_BACK_RIGHT",
]


def main() -> None:
    print("Loading nuScenes v1.0-trainval tables (sample_data, calibrated_sensor, sensor)...", flush=True)
    with open(NUSC_ROOT / "v1.0-trainval/sensor.json") as f:
        sensors = {s["token"]: s["channel"] for s in json.load(f)}
    with open(NUSC_ROOT / "v1.0-trainval/calibrated_sensor.json") as f:
        calib = {}
        for cs in json.load(f):
            ch = sensors[cs["sensor_token"]]
            if ch in RADAR_CHANNELS:
                R = Quaternion(cs["rotation"]).rotation_matrix.astype(np.float32)
                t = np.array(cs["translation"], dtype=np.float32)
                calib[cs["token"]] = (ch, R, t)

    with open(NUSC_ROOT / "v1.0-trainval/sample_data.json") as f:
        sd_list = json.load(f)

    radar_by_sample: dict[str, list[tuple[int, str, np.ndarray, np.ndarray]]] = {}
    ch_to_id = {c: i for i, c in enumerate(RADAR_CHANNELS)}
    for sd in sd_list:
        if not sd["is_key_frame"]:
            continue
        ct = sd["calibrated_sensor_token"]
        if ct not in calib:
            continue
        ch, R, t = calib[ct]
        st = sd["sample_token"]
        radar_by_sample.setdefault(st, []).append((ch_to_id[ch], sd["filename"], R, t))

    out_pkl = OUT_DIR / "radar_index_trainval.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(radar_by_sample, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(radar_by_sample)} sample radar entries -> {out_pkl}", flush=True)

    # Sanity check on val sample 10
    val_infos = pickle.load(open(NUSC_ROOT / "bevdetv2-nuscenes_infos_val.pkl", "rb"))["infos"]
    x = val_infos[10]
    tok = x["token"]
    r_entries = radar_by_sample[tok]
    print(f"Sample {tok}: {len(r_entries)} radars found.")
    pts_all = []
    for sid, rel_p, R, t in r_entries:
        pc = RadarPointCloud.from_file(str(NUSC_ROOT / rel_p)).points  # (18, N)
        # rows: 0:x, 1:y, 2:z, 6:vx, 7:vy, 8:vx_comp, 9:vy_comp
        xyz_s = pc[:3].T.astype(np.float32)
        xyz_e = xyz_s @ R.T + t
        v_raw_s = np.stack([pc[6], pc[7], np.zeros_like(pc[6])], axis=1).astype(np.float32)
        v_cmp_s = np.stack([pc[8], pc[9], np.zeros_like(pc[8])], axis=1).astype(np.float32)
        v_raw_e = v_raw_s @ R.T
        v_cmp_e = v_cmp_s @ R.T
        # Project onto sensor->point unit ray for radial speed scalar + keep full ego vx_comp, vy_comp
        ray = xyz_e - t[None, :]
        u_ray = ray / np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-4)
        vr_raw = np.sum(v_raw_e * u_ray, axis=1, keepdims=True)
        vr_dyn = np.sum(v_cmp_e * u_ray, axis=1, keepdims=True)
        sid_col = np.full((len(xyz_e), 1), float(sid), dtype=np.float32)
        pts_all.append(np.concatenate([xyz_e, vr_raw, vr_dyn, sid_col], axis=1))
    r_ego = np.concatenate(pts_all, axis=0)
    print(f"Merged 5-Radar ego pts: {r_ego.shape}, |vr_dyn| median={np.median(np.abs(r_ego[:,4])):.3f} m/s, max={np.max(np.abs(r_ego[:,4])):.2f} m/s")

    # Verify camera image size & projection
    cam = x["cams"]["CAM_FRONT"]
    img_p = cam["data_path"].replace("./data/nuscenes/", str(NUSC_ROOT) + "/")
    with Image.open(img_p) as im:
        W, H = im.size
    print(f"CAM_FRONT original size: W={W}, H={H}")


if __name__ == "__main__":
    main()
