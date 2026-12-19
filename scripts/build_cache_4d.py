#!/usr/bin/env python3
"""Build incremental 4D supervision cache for ArtMem4D (HaulRig3D-4D).

Reads the immutable 2 Hz multimodal anchor cache (data/haulrig3d/cache_2hz)
and raw 10 Hz native occupancy + detections (data/haulrig3d/raw_10hz)
to build a compact, zero-duplication 4D cache under:
  ./cache_4d/
    sup_2hz/<scene_id>/<idx:05d>.npz
    index_4d.json

Each anchor .npz stores arrays strictly aligned bit-for-bit with the 2 Hz anchor cache's occ02_xyz and occ04_xyz:
  - occ02_inst (uint32, N02): Thing/Obstacle instance IDs (0xFFFFFFFF=stuff/bg; 0x80000000|id=static level:*)
  - occ02_flow_vel (float16, N02x3): instantaneous 10 Hz absolute velocity in ego axes (m/s)
  - occ02_flow_fwd05 (float16, N02x3): exact 0.5 s SE(3) forward displacement in ego-t axes (m)
  - occ02_flow_valid (bool, N02): True if velocity GT is verified (static or matched rigid box)
  - occ02_flow_fwd05_valid (bool, N02): True if exact t->t+5 SE(3) displacement exists (or static)
  - occ02_hist_vis_bits (uint8, N02): bit k (k=0..5) = 1 iff voxel was cab-observed (k+1)*0.5s ago
  - occ04_inst, occ04_flow_vel, occ04_flow_fwd05, occ04_flow_valid, occ04_flow_fwd05_valid, occ04_hist_vis_bits
  - timestamp_s (float64), T_world_ego (float64, 4x4)
  - ego_vel_ego (float32, 3), ego_omega_ego (float32, 3), articulation_rate_dps (float32)
  - radar_sensor_pos_ego (float32, 5x3), radar_sensor_vel_ego (float32, 5x3)
  - actor_ids (uint32, M), actor_sem (uint8, M), actor_T_ego_box (float32, Mx4x4),
    actor_size_lwh (float32, Mx3), actor_vel_ego (float32, Mx3)
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import zlib

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ARTMEM_ROOT = Path(".")
sys.path.insert(0, str(ARTMEM_ROOT / "src"))

from artmem4d.taxonomy import (
    ANCHOR_INDICES,
    BACKGROUND_CLASSES,
    CLASS_NAMES,
    CLASS_TIE_PRIORITY,
    FOREGROUND_CLASSES,
    GRID_02_SHAPE,
    GRID_02_VOXEL_M,
    GRID_04_SHAPE,
    GRID_04_VOXEL_M,
    GRID_MIN_M,
    IGNORE_INDEX,
    MISSING_INSTANCE_ID,
    NATIVE_TO_BENCH,
    NATIVE_VOXEL_M,
    NUM_CLASSES,
    RADAR_NAMES,
    THING_CLASSES,
)

REPO_ROOT = Path(".")
MANIFEST_PATH = REPO_ROOT / "configs" / "haulrig3d_articulated_188_scenes.yaml"
SCENES_ROOT = Path("data/haulrig3d/raw_scenes")
ANCHOR_CACHE_ROOT = Path("data/haulrig3d/cache_2hz")
CACHE_4D_ROOT = ARTMEM_ROOT / "cache_4d"

LEVEL_ID_FLAG = np.uint32(0x80000000)
HIST_MAX_K = 6  # up to 3.0 s history at 2 Hz (bits 0..5 -> 0.5s, 1.0s, ..., 3.0s)


def _encode_level_id(raw_id: str) -> np.uint32:
    """Deterministically map string ID like 'level:130' to a uint32 with MSB set."""
    if raw_id.startswith("level:"):
        tail = raw_id.split(":", 1)[1]
        if tail.isdigit():
            val = int(tail)
            if 0 <= val < 0x3FFFFFFF:
                return np.uint32(int(LEVEL_ID_FLAG) | val)
    h = zlib.crc32(raw_id.encode("utf-8")) & 0x3FFFFFFF
    return np.uint32(0xC0000000 | h)


def _voxel_centers_ego(xyz: np.ndarray, voxel_m: float) -> np.ndarray:
    return xyz.astype(np.float64) * voxel_m + (GRID_MIN_M.astype(np.float64) + 0.5 * voxel_m)


def _transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def _so3_log_vec(R: np.ndarray) -> np.ndarray:
    """Logarithm map of SO(3) returning rotation vector (3,) in radians."""
    tr = float(np.trace(R))
    cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    th = float(np.arccos(cos_th))
    if th < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    fac = th / (2.0 * np.sin(th))
    return fac * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)


def _load_needed_detections_and_meta(
    scene_dir: Path,
    needed_frames: list[int],
) -> tuple[dict[int, float], dict[int, dict[int, dict[str, Any]]], dict[int, dict[int, dict[str, Any]]], dict[int, dict[str, Any]]]:
    """Load only the 10 Hz frames needed around anchors (idx-1, idx, idx+1) -> ~119 frames vs 200."""
    timestamps: dict[int, float] = {}
    actor_boxes: dict[int, dict[int, dict[str, Any]]] = {}
    level_boxes: dict[int, dict[int, dict[str, Any]]] = {}
    frame_metas: dict[int, dict[str, Any]] = {}

    for idx in needed_frames:
        with gzip.open(scene_dir / "perception_v1" / "detection" / f"{idx:05d}.json.gz", "rt") as f:
            d = json.load(f)
        timestamps[idx] = float(d["timestamp_s"])

        ab: dict[int, dict[str, Any]] = {}
        lb: dict[int, dict[str, Any]] = {}
        for b in d["boxes_3d"]:
            raw_id = b["id"]
            rec = {
                "category": b["category"],
                "type_id": b.get("type_id"),
                "is_ego": bool(b.get("is_ego", False)),
                "T_world_box": np.array(b["T_world_box"], dtype=np.float64),
                "size_lwh_m": np.array(b["size_lwh_m"], dtype=np.float64),
                "center_world_m": np.array(b["center_world_m"], dtype=np.float64),
            }
            if isinstance(raw_id, int):
                rec["uid"] = raw_id
                ab[raw_id] = rec
            else:
                uid = int(_encode_level_id(str(raw_id)))
                rec["uid"] = uid
                rec["raw_id"] = str(raw_id)
                lb[uid] = rec
        actor_boxes[idx] = ab
        level_boxes[idx] = lb

        with open(scene_dir / "perception_v1" / "frame_meta" / f"{idx:05d}.json") as f:
            frame_metas[idx] = json.load(f)

    return timestamps, actor_boxes, level_boxes, frame_metas


def _recover_missing_thing_instances_obb(
    pts_w: np.ndarray,
    bsem: np.ndarray,
    inst: np.ndarray,
    actor_map: dict[int, dict[str, Any]],
    level_map: dict[int, dict[str, Any]],
    tol_m: float = 0.15,
) -> tuple[np.ndarray, int, int]:
    """Recover missing instance IDs on Thing voxels (Car/HeavyVehicle/VRU) via OBB containment.

    Also strips non-foreground stuff instance IDs (e.g. static PoleSign) to MISSING_INSTANCE_ID
    so that valid instance IDs belong strictly to Foreground classes.
    Returns (cleaned_inst, n_recovered_actor, n_recovered_level).
    """
    out_inst = inst.copy()
    # Keep instance IDs strictly on Foreground classes (10..13); Stuff (1..9) -> MISSING_INSTANCE_ID
    not_fg = ~np.isin(bsem, FOREGROUND_CLASSES)
    out_inst[not_fg] = MISSING_INSTANCE_ID

    # Also drop any non-matched stray ID on Foreground classes before recovery
    # (in practice verified 0% for Car/HeavyVehicle/VRU)
    thing_miss = np.isin(bsem, THING_CLASSES) & (out_inst == MISSING_INSTANCE_ID)
    if not thing_miss.any():
        return out_inst, 0, 0

    miss_idx = np.flatnonzero(thing_miss)
    pw = pts_w[miss_idx]
    best_dist = np.full(len(miss_idx), np.inf, dtype=np.float64)
    best_uid = np.full(len(miss_idx), MISSING_INSTANCE_ID, dtype=np.uint32)
    best_is_level = np.zeros(len(miss_idx), dtype=bool)

    # First check dynamic/spawned actors (excluding ego)
    for uid, b in actor_map.items():
        if b["is_ego"]:
            continue
        # Quick bounding-sphere prefilter
        rad = float(np.linalg.norm(b["size_lwh_m"] * 0.5)) + tol_m + 0.5
        c_dist = np.linalg.norm(pw - b["center_world_m"][None, :], axis=1)
        cand = np.flatnonzero(c_dist <= rad)
        if len(cand) == 0:
            continue
        pb = _transform_points(np.linalg.inv(b["T_world_box"]), pw[cand])
        half = b["size_lwh_m"] * 0.5
        excess = np.max(np.abs(pb) - half[None, :], axis=1)
        hit = excess <= tol_m
        if hit.any():
            h_idx = cand[hit]
            better = excess[hit] < best_dist[h_idx]
            if better.any():
                u_idx = h_idx[better]
                best_dist[u_idx] = excess[hit][better]
                best_uid[u_idx] = np.uint32(uid)
                best_is_level[u_idx] = False

    # Then check static level:* boxes (only for voxels still unmatched or strictly deeper inside)
    for uid, b in level_map.items():
        rad = float(np.linalg.norm(b["size_lwh_m"] * 0.5)) + tol_m + 0.5
        c_dist = np.linalg.norm(pw - b["center_world_m"][None, :], axis=1)
        cand = np.flatnonzero(c_dist <= rad)
        if len(cand) == 0:
            continue
        pb = _transform_points(np.linalg.inv(b["T_world_box"]), pw[cand])
        half = b["size_lwh_m"] * 0.5
        excess = np.max(np.abs(pb) - half[None, :], axis=1)
        hit = excess <= tol_m
        if hit.any():
            h_idx = cand[hit]
            better = excess[hit] < best_dist[h_idx]
            if better.any():
                u_idx = h_idx[better]
                best_dist[u_idx] = excess[hit][better]
                best_uid[u_idx] = np.uint32(uid)
                best_is_level[u_idx] = True

    rec_m = best_uid != MISSING_INSTANCE_ID
    out_inst[miss_idx[rec_m]] = best_uid[rec_m]
    n_rec_level = int((rec_m & best_is_level).sum())
    n_rec_actor = int((rec_m & (~best_is_level)).sum())
    return out_inst, n_rec_actor, n_rec_level


def _compute_native_flow(
    pts_w: np.ndarray,
    bsem: np.ndarray,
    inst: np.ndarray,
    t: int,
    R_ego_w: np.ndarray,
    actor_boxes: dict[int, dict[int, dict[str, Any]]],
    level_boxes: dict[int, dict[int, dict[str, Any]]],
    timestamps: dict[int, float],
    num_frames: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-voxel instantaneous velocity (m/s) & 0.5 s exact SE(3) displacement (m) in ego-t axes."""
    n = len(pts_w)
    vel_w = np.zeros((n, 3), dtype=np.float64)
    disp05_w = np.zeros((n, 3), dtype=np.float64)

    # Static background & Obstacle (unmatched static props) & static level:* boxes have verified 0 velocity
    is_bg_or_obs = np.isin(bsem, BACKGROUND_CLASSES) | (bsem == 13)
    flow_valid = is_bg_or_obs.copy()
    fwd05_valid = is_bg_or_obs.copy()

    cur_actors = actor_boxes[t]
    cur_levels = level_boxes[t]
    prev_actors = actor_boxes.get(t - 1, {})
    next_actors = actor_boxes.get(t + 1, {})
    fwd5_actors = actor_boxes.get(t + 5, {})

    has_id = inst != MISSING_INSTANCE_ID
    if has_id.any():
        for uid_np in np.unique(inst[has_id]):
            uid = int(uid_np)
            m = inst == uid_np

            # Static level:* parked vehicle -> exact 0 flow & valid
            if uid in cur_levels:
                flow_valid[m] = True
                fwd05_valid[m] = True
                continue

            if uid not in cur_actors:
                # Static obstacle prop or unrecorded actor; if Obstacle keep 0, if Thing keep invalid
                continue

            T_cur = cur_actors[uid]["T_world_box"]
            T_cur_inv = np.linalg.inv(T_cur)
            pw = pts_w[m]

            has_prev = uid in prev_actors
            has_next = uid in next_actors

            if has_prev and has_next:
                dt = timestamps[t + 1] - timestamps[t - 1]
                p_prev = _transform_points(prev_actors[uid]["T_world_box"] @ T_cur_inv, pw)
                p_next = _transform_points(next_actors[uid]["T_world_box"] @ T_cur_inv, pw)
                vel_w[m] = (p_next - p_prev) / dt
                flow_valid[m] = True
            elif has_next:
                dt = timestamps[t + 1] - timestamps[t]
                p_next = _transform_points(next_actors[uid]["T_world_box"] @ T_cur_inv, pw)
                vel_w[m] = (p_next - pw) / dt
                flow_valid[m] = True
            elif has_prev:
                dt = timestamps[t] - timestamps[t - 1]
                p_prev = _transform_points(prev_actors[uid]["T_world_box"] @ T_cur_inv, pw)
                vel_w[m] = (pw - p_prev) / dt
                flow_valid[m] = True
            else:
                # Single-frame isolated actor (rare) -> leave invalid unless Obstacle
                pass

            # Exact 0.5 s SE(3) forward displacement (t -> t+5)
            if (t + 5 < num_frames) and (uid in fwd5_actors):
                p_f5 = _transform_points(fwd5_actors[uid]["T_world_box"] @ T_cur_inv, pw)
                disp05_w[m] = p_f5 - pw
                fwd05_valid[m] = True
            elif flow_valid[m].all():
                # Fallback linear 0.5 s displacement (e.g. last anchor t=195), mark fwd05_valid=False
                disp05_w[m] = 0.5 * vel_w[m]
                fwd05_valid[m] = False

    # Rotate world vectors into ego-t axes
    vel_ego = (vel_w @ R_ego_w.T).astype(np.float32)
    disp05_ego = (disp05_w @ R_ego_w.T).astype(np.float32)
    return vel_ego, disp05_ego, flow_valid, fwd05_valid


def _coarsen_4d_aligned(
    xyz_valid: np.ndarray,
    bsem_valid: np.ndarray,
    inst_valid: np.ndarray,
    vel_valid: np.ndarray,
    disp05_valid: np.ndarray,
    fvalid_valid: np.ndarray,
    dvalid_valid: np.ndarray,
    stride: int,
    out_shape: tuple[int, int, int],
) -> dict[str, np.ndarray]:
    """Coarsen native valid voxels to 0.2 m or 0.4 m matching the 2 Hz anchor cache's exact canonical ordering."""
    nx, ny, nz = out_shape
    xyz_dtype = np.uint8 if max(out_shape) <= 255 else np.uint16

    if len(xyz_valid) == 0:
        return {
            "xyz": np.zeros((0, 3), dtype=xyz_dtype),
            "sem": np.zeros((0,), dtype=np.uint8),
            "inst": np.zeros((0,), dtype=np.uint32),
            "flow_vel": np.zeros((0, 3), dtype=np.float16),
            "flow_fwd05": np.zeros((0, 3), dtype=np.float16),
            "flow_valid": np.zeros((0,), dtype=bool),
            "flow_fwd05_valid": np.zeros((0,), dtype=bool),
        }

    gx = xyz_valid[:, 0] // stride
    gy = xyz_valid[:, 1] // stride
    gz = xyz_valid[:, 2] // stride
    flat = (gx * ny + gy) * nz + gz

    uniq_g, inv = np.unique(flat, return_inverse=True)
    n_u = len(uniq_g)
    counts = np.zeros((n_u, NUM_CLASSES), dtype=np.int32)
    np.add.at(counts, (inv, bsem_valid), 1)

    occ_counts = counts[:, 1:]
    scores = np.where(
        occ_counts > 0,
        occ_counts * 16 + CLASS_TIE_PRIORITY[1:][None, :],
        -1,
    )
    win_sem = (np.argmax(scores, axis=1) + 1).astype(np.uint8)
    win_match = bsem_valid == win_sem[inv]

    coarse_inst = np.full(n_u, MISSING_INSTANCE_ID, dtype=np.uint32)
    coarse_vel = np.zeros((n_u, 3), dtype=np.float32)
    coarse_disp05 = np.zeros((n_u, 3), dtype=np.float32)
    # Default valid for background/obstacle cells without instance IDs
    coarse_fvalid = np.isin(win_sem, BACKGROUND_CLASSES) | (win_sem == 13)
    coarse_dvalid = coarse_fvalid.copy()

    wm_idx = np.flatnonzero(win_match)
    wm_inv = inv[wm_idx]
    wm_inst = inst_valid[wm_idx]

    has_inst_m = wm_inst != MISSING_INSTANCE_ID
    if has_inst_m.any():
        ci_idx = wm_idx[has_inst_m]
        ci_inv = wm_inv[has_inst_m]
        ci_inst = wm_inst[has_inst_m]

        pair_key = (ci_inv.astype(np.uint64) << np.uint64(32)) | ci_inst.astype(np.uint64)
        uniq_pair, pair_cnt = np.unique(pair_key, return_counts=True)
        pair_cell = (uniq_pair >> np.uint64(32)).astype(np.int64)
        pair_id = (uniq_pair & np.uint64(0xFFFFFFFF)).astype(np.uint32)

        order = np.lexsort((pair_id, -pair_cnt, pair_cell))
        scell = pair_cell[order]
        sid = pair_id[order]
        first = np.concatenate([[True], scell[1:] != scell[:-1]])
        coarse_inst[scell[first]] = sid[first]

        # Average velocity & displacement among winning-class voxels matching the winning instance
        flow_match = ci_inst == coarse_inst[ci_inv]
        fm_orig = ci_idx[flow_match]
        fm_cells = ci_inv[flow_match]

        fm_fv = fvalid_valid[fm_orig]
        if fm_fv.any():
            fc_v = fm_cells[fm_fv]
            vel_sum = np.zeros((n_u, 3), dtype=np.float64)
            vel_cnt = np.zeros(n_u, dtype=np.int32)
            np.add.at(vel_sum, fc_v, vel_valid[fm_orig[fm_fv]])
            np.add.at(vel_cnt, fc_v, 1)
            nz_v = vel_cnt > 0
            coarse_vel[nz_v] = (vel_sum[nz_v] / vel_cnt[nz_v, None]).astype(np.float32)
            coarse_fvalid[nz_v] = True

        fm_dv = dvalid_valid[fm_orig]
        if fm_dv.any():
            fc_d = fm_cells[fm_dv]
            disp_sum = np.zeros((n_u, 3), dtype=np.float64)
            disp_cnt = np.zeros(n_u, dtype=np.int32)
            np.add.at(disp_sum, fc_d, disp05_valid[fm_orig[fm_dv]])
            np.add.at(disp_cnt, fc_d, 1)
            nz_d = disp_cnt > 0
            coarse_disp05[nz_d] = (disp_sum[nz_d] / disp_cnt[nz_d, None]).astype(np.float32)
            coarse_dvalid[nz_d] = True
        else:
            # Populate fallback linear disp05 for cells with valid vel
            pass

        # If velocity is valid but exact fwd05 wasn't (e.g. final anchor t=195), fill linear 0.5*vel
        need_lin = coarse_fvalid & (~coarse_dvalid) & (coarse_inst != MISSING_INSTANCE_ID)
        if need_lin.any():
            coarse_disp05[need_lin] = 0.5 * coarse_vel[need_lin]

    ux = uniq_g // (ny * nz)
    rem = uniq_g % (ny * nz)
    uy = rem // nz
    uz = rem % nz
    occ_xyz = np.stack([ux, uy, uz], axis=1).astype(xyz_dtype)

    return {
        "xyz": occ_xyz,
        "sem": win_sem,
        "inst": coarse_inst,
        "flow_vel": coarse_vel.astype(np.float16),
        "flow_fwd05": coarse_disp05.astype(np.float16),
        "flow_valid": coarse_fvalid,
        "flow_fwd05_valid": coarse_dvalid,
    }


def _compute_kinematics(
    idx: int,
    timestamps: dict[int, float],
    frame_metas: dict[int, dict[str, Any]],
    num_frames: int = 200,
) -> dict[str, np.ndarray]:
    """Compute exact 10 Hz ego linear/angular velocity, articulation rate, and 5-radar sensor velocities."""
    t_prev = idx - 1 if idx > 0 else idx
    t_next = idx + 1 if idx + 1 < num_frames else idx
    dt = float(timestamps[t_next] - timestamps[t_prev])

    T_cur = np.array(frame_metas[idx]["platform"]["tractor"]["T_world_actor"], dtype=np.float64)
    T_prev = np.array(frame_metas[t_prev]["platform"]["tractor"]["T_world_actor"], dtype=np.float64)
    T_next = np.array(frame_metas[t_next]["platform"]["tractor"]["T_world_actor"], dtype=np.float64)

    R_cur = T_cur[:3, :3]
    v_ego_w = (T_next[:3, 3] - T_prev[:3, 3]) / dt
    ego_vel_ego = (R_cur.T @ v_ego_w).astype(np.float32)

    # Angular velocity in ego frame: log(R_prev^T R_next) / dt (already in local body frame!)
    R_rel = T_prev[:3, :3].T @ T_next[:3, :3]
    ego_omega_ego = (_so3_log_vec(R_rel) / dt).astype(np.float32)

    yaw_prev = float(frame_metas[t_prev]["platform"]["coupling"]["yaw_deg"])
    yaw_next = float(frame_metas[t_next]["platform"]["coupling"]["yaw_deg"])
    art_rate_dps = np.float32((yaw_next - yaw_prev) / dt)

    # Exact 5-radar sensor origins and linear velocities in ego-t axes
    rad_pos_ego = np.zeros((len(RADAR_NAMES), 3), dtype=np.float32)
    rad_vel_ego = np.zeros((len(RADAR_NAMES), 3), dtype=np.float32)
    for ri, rname in enumerate(RADAR_NAMES):
        T_e_s = np.array(frame_metas[idx]["sensors"][rname]["T_ego_sensor"], dtype=np.float64)
        orig_e = T_e_s[:3, 3]
        rad_pos_ego[ri] = orig_e.astype(np.float32)
        orig_prev_w = T_prev[:3, :3] @ orig_e + T_prev[:3, 3]
        orig_next_w = T_next[:3, :3] @ orig_e + T_next[:3, 3]
        v_s_w = (orig_next_w - orig_prev_w) / dt
        rad_vel_ego[ri] = (R_cur.T @ v_s_w).astype(np.float32)

    return {
        "T_world_ego": T_cur,
        "ego_vel_ego": ego_vel_ego,
        "ego_omega_ego": ego_omega_ego,
        "articulation_rate_dps": art_rate_dps,
        "radar_sensor_pos_ego": rad_pos_ego,
        "radar_sensor_vel_ego": rad_vel_ego,
    }


def _compute_hist_vis_bits(
    cur_xyz: np.ndarray,
    cur_inst: np.ndarray,
    cur_T_ego_w: np.ndarray,
    hist_cab_pts_w: list[np.ndarray],
    hist_cab_insts: list[set[int]],
    grid_shape: tuple[int, int, int],
    voxel_m: float,
) -> np.ndarray:
    """Compute uint8 bitmask where bit k (0..HIST_MAX_K-1) = 1 iff voxel was cab-observed (k+1) anchors ago.

    For static voxels: project past cab-observed world points into current ego grid.
    For Thing/Foreground instance voxels: also mark visible if that actor ID had cab-observed voxels at t-(k+1).
    """
    n = len(cur_xyz)
    out = np.zeros(n, dtype=np.uint8)
    if n == 0 or not hist_cab_pts_w:
        return out

    nx, ny, nz = grid_shape
    xyz64 = cur_xyz.astype(np.int64)
    cur_flat = (xyz64[:, 0] * ny + xyz64[:, 1]) * nz + xyz64[:, 2]
    gmin = GRID_MIN_M.astype(np.float64)

    for k, (pw_prev, prev_inst_set) in enumerate(zip(hist_cab_pts_w, hist_cab_insts)):
        if k >= HIST_MAX_K:
            break
        bit = np.uint8(1 << k)
        hit = np.zeros(n, dtype=bool)

        if len(pw_prev) > 0:
            pe = _transform_points(cur_T_ego_w, pw_prev)
            g = np.floor((pe - gmin) / voxel_m).astype(np.int64)
            in_b = (
                (g[:, 0] >= 0) & (g[:, 0] < nx)
                & (g[:, 1] >= 0) & (g[:, 1] < ny)
                & (g[:, 2] >= 0) & (g[:, 2] < nz)
            )
            if in_b.any():
                gin = g[in_b]
                prev_flat = (gin[:, 0] * ny + gin[:, 1]) * nz + gin[:, 2]
                # Fast flat lookup via boolean grid (384*256*74 = 7.27 MB bool, ~2 ms)
                occ_prev = np.zeros(nx * ny * nz, dtype=bool)
                occ_prev[prev_flat] = True
                hit |= occ_prev[cur_flat]

        if prev_inst_set:
            # For moving dynamic instances, mark voxel history-visible if its instance was cab-seen at t-(k+1)
            valid_i = cur_inst != MISSING_INSTANCE_ID
            if valid_i.any():
                arr_ids = np.fromiter(prev_inst_set, dtype=np.uint32)
                hit[valid_i] |= np.isin(cur_inst[valid_i], arr_ids)

        out[hit] |= bit

    return out


def process_scene(
    scene_meta: dict[str, Any],
    verify_parity: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    sid = scene_meta["scene_id"]
    scene_dir = SCENES_ROOT / sid
    out_dir = CACHE_4D_ROOT / "sup_2hz" / sid
    out_dir.mkdir(parents=True, exist_ok=True)

    # Only need 10 Hz frames around anchors: idx-1, idx, idx+1 (t+5 is already another anchor!)
    needed_set = set()
    for idx in ANCHOR_INDICES:
        needed_set.add(idx)
        if idx > 0:
            needed_set.add(idx - 1)
        if idx + 1 < 200:
            needed_set.add(idx + 1)
    needed_frames = sorted(needed_set)

    timestamps, actor_boxes, level_boxes, frame_metas = _load_needed_detections_and_meta(
        scene_dir, needed_frames
    )

    # First pass across 40 anchors: coarsen + parity check + gather cab-observed pts for hist_vis_bits
    anchor_data: list[dict[str, Any]] = []
    hist_cab_pts_w_02: list[np.ndarray] = []
    hist_cab_pts_w_04: list[np.ndarray] = []
    hist_cab_insts_02: list[set[int]] = []
    hist_cab_insts_04: list[set[int]] = []

    stats = {
        "n_anchors": 0,
        "parity_02_ok": 0,
        "parity_04_ok": 0,
        "obb_rec_actor_vox": 0,
        "obb_rec_level_vox": 0,
        "thing_02_vox": 0,
        "thing_02_has_inst": 0,
        "thing_02_flow_valid": 0,
        "moving_02_vox": 0,
        "cab_hidden_02_vox": 0,
        "cab_hidden_02_rec_1_5s": 0,
        "cab_hidden_02_rec_2_5s": 0,
        "unique_thing_actors": set(),
        "total_bytes": 0,
    }

    for ai, idx in enumerate(ANCHOR_INDICES):
        occ_native = np.load(scene_dir / "occupancy" / "observed_native_v1" / f"{idx:05d}.npz")
        xyz_n = occ_native["xyz"]
        sem_n = occ_native["semantic"]
        inst_n = occ_native["instance"]
        smask_n = occ_native["self_mask"]
        bits_n = occ_native["source_bits"]

        kin = _compute_kinematics(idx, timestamps, frame_metas, num_frames=200)
        T_w_e = kin["T_world_ego"]
        R_e_w = T_w_e[:3, :3].T

        # Filter to the 2 Hz anchor cache's exact valid non-self cropped native voxels
        crop = xyz_n[:, 2] < 148
        xyz_c = xyz_n[crop].astype(np.int32)
        sem_c = sem_n[crop]
        inst_c = inst_n[crop]
        smask_c = smask_n[crop]
        mapped_c = NATIVE_TO_BENCH[sem_c]
        valid = (~smask_c) & (mapped_c != IGNORE_INDEX)

        vxyz = xyz_c[valid]
        vbsem = mapped_c[valid]
        vinst_raw = inst_c[valid]

        pts_w = _transform_points(T_w_e, _voxel_centers_ego(vxyz, NATIVE_VOXEL_M))
        vinst, n_rec_a, n_rec_l = _recover_missing_thing_instances_obb(
            pts_w, vbsem, vinst_raw, actor_boxes[idx], level_boxes[idx], tol_m=0.15
        )
        stats["obb_rec_actor_vox"] += n_rec_a
        stats["obb_rec_level_vox"] += n_rec_l

        vvel, vdisp05, vfvalid, vdvalid = _compute_native_flow(
            pts_w, vbsem, vinst, idx, R_e_w, actor_boxes, level_boxes, timestamps, num_frames=200
        )

        c02 = _coarsen_4d_aligned(vxyz, vbsem, vinst, vvel, vdisp05, vfvalid, vdvalid, stride=2, out_shape=GRID_02_SHAPE)
        c04 = _coarsen_4d_aligned(vxyz, vbsem, vinst, vvel, vdisp05, vfvalid, vdvalid, stride=4, out_shape=GRID_04_SHAPE)

        # Load anchor cached bits & verify exact bit-for-bit parity
        p1_02_path = ANCHOR_CACHE_ROOT / "occ_02" / sid / f"{idx:05d}.npz"
        p1_04_path = ANCHOR_CACHE_ROOT / "anchors" / sid / f"{idx:05d}.npz"
        z02 = np.load(p1_02_path)
        z04 = np.load(p1_04_path)

        if verify_parity:
            if not (np.array_equal(c02["xyz"], z02["occ02_xyz"]) and np.array_equal(c02["sem"], z02["occ02_sem"])):
                raise RuntimeError(f"0.2 m parity mismatch on {sid}/{idx:05d}!")
            if not (np.array_equal(c04["xyz"], z04["occ04_xyz"]) and np.array_equal(c04["sem"], z04["occ04_sem"])):
                raise RuntimeError(f"0.4 m parity mismatch on {sid}/{idx:05d}!")
            stats["parity_02_ok"] += 1
            stats["parity_04_ok"] += 1

        bits02 = z02["occ02_bits"]
        bits04 = z04["occ04_bits"]

        # History cab-visible bitmasks using recent past anchors (latest first: k=0 -> t-1, k=1 -> t-2, ...)
        T_e_w = np.linalg.inv(T_w_e)
        hist_pts_02_recent = list(reversed(hist_cab_pts_w_02[-HIST_MAX_K:]))
        hist_inst_02_recent = list(reversed(hist_cab_insts_02[-HIST_MAX_K:]))
        hist_bits_02 = _compute_hist_vis_bits(
            c02["xyz"], c02["inst"], T_e_w, hist_pts_02_recent, hist_inst_02_recent, GRID_02_SHAPE, GRID_02_VOXEL_M
        )

        hist_pts_04_recent = list(reversed(hist_cab_pts_w_04[-HIST_MAX_K:]))
        hist_inst_04_recent = list(reversed(hist_cab_insts_04[-HIST_MAX_K:]))
        hist_bits_04 = _compute_hist_vis_bits(
            c04["xyz"], c04["inst"], T_e_w, hist_pts_04_recent, hist_inst_04_recent, GRID_04_SHAPE, GRID_04_VOXEL_M
        )

        # Push current anchor's cab-observed points & instances for future anchors
        cab02_m = (bits02 & 3) != 0
        hist_cab_pts_w_02.append(
            _transform_points(T_w_e, _voxel_centers_ego(c02["xyz"][cab02_m], GRID_02_VOXEL_M))
        )
        cab02_i = c02["inst"][cab02_m]
        hist_cab_insts_02.append(set(int(u) for u in np.unique(cab02_i[cab02_i != MISSING_INSTANCE_ID])))

        cab04_m = (bits04 & 3) != 0
        hist_cab_pts_w_04.append(
            _transform_points(T_w_e, _voxel_centers_ego(c04["xyz"][cab04_m], GRID_04_VOXEL_M))
        )
        cab04_i = c04["inst"][cab04_m]
        hist_cab_insts_04.append(set(int(u) for u in np.unique(cab04_i[cab04_i != MISSING_INSTANCE_ID])))

        # Build compact active foreground actor table for this anchor
        obs_fg_ids = np.unique(c02["inst"][c02["inst"] != MISSING_INSTANCE_ID])
        a_ids, a_sem, a_T, a_lwh, a_vel = [], [], [], [], []
        for uid_np in obs_fg_ids:
            uid = int(uid_np)
            b = actor_boxes[idx].get(uid) or level_boxes[idx].get(uid)
            if b is None:
                continue
            um = c02["inst"] == uid_np
            # Majority semantic class for this actor
            s_vals, s_cnts = np.unique(c02["sem"][um], return_counts=True)
            dom_sem = int(s_vals[np.argmax(s_cnts)])
            mean_v = c02["flow_vel"][um].astype(np.float32).mean(axis=0)
            a_ids.append(uid)
            a_sem.append(dom_sem)
            a_T.append((T_e_w @ b["T_world_box"]).astype(np.float32))
            a_lwh.append(b["size_lwh_m"].astype(np.float32))
            a_vel.append(mean_v.astype(np.float32))
            if dom_sem in THING_CLASSES:
                stats["unique_thing_actors"].add(uid)

        n_act = len(a_ids)
        actor_ids_arr = np.array(a_ids, dtype=np.uint32)
        actor_sem_arr = np.array(a_sem, dtype=np.uint8)
        actor_T_arr = np.stack(a_T, axis=0) if n_act > 0 else np.zeros((0, 4, 4), dtype=np.float32)
        actor_lwh_arr = np.stack(a_lwh, axis=0) if n_act > 0 else np.zeros((0, 3), dtype=np.float32)
        actor_vel_arr = np.stack(a_vel, axis=0) if n_act > 0 else np.zeros((0, 3), dtype=np.float32)

        out_path = out_dir / f"{idx:05d}.npz"
        if overwrite or (not out_path.exists()):
            np.savez_compressed(
                out_path,
                frame_index=np.int32(idx),
                timestamp_s=np.float64(timestamps[idx]),
                T_world_ego=kin["T_world_ego"],
                ego_vel_ego=kin["ego_vel_ego"],
                ego_omega_ego=kin["ego_omega_ego"],
                articulation_rate_dps=kin["articulation_rate_dps"],
                radar_sensor_pos_ego=kin["radar_sensor_pos_ego"],
                radar_sensor_vel_ego=kin["radar_sensor_vel_ego"],
                occ02_inst=c02["inst"],
                occ02_flow_vel=c02["flow_vel"],
                occ02_flow_fwd05=c02["flow_fwd05"],
                occ02_flow_valid=c02["flow_valid"],
                occ02_flow_fwd05_valid=c02["flow_fwd05_valid"],
                occ02_hist_vis_bits=hist_bits_02,
                occ04_inst=c04["inst"],
                occ04_flow_vel=c04["flow_vel"],
                occ04_flow_fwd05=c04["flow_fwd05"],
                occ04_flow_valid=c04["flow_valid"],
                occ04_flow_fwd05_valid=c04["flow_fwd05_valid"],
                occ04_hist_vis_bits=hist_bits_04,
                actor_ids=actor_ids_arr,
                actor_sem=actor_sem_arr,
                actor_T_ego_box=actor_T_arr,
                actor_size_lwh=actor_lwh_arr,
                actor_vel_ego=actor_vel_arr,
            )

        stats["n_anchors"] += 1
        stats["total_bytes"] += out_path.stat().st_size

        thing_m = np.isin(c02["sem"], THING_CLASSES)
        spd02 = np.linalg.norm(c02["flow_vel"].astype(np.float32), axis=1)
        mov_m = thing_m & c02["flow_valid"] & (spd02 > 0.3)
        stats["thing_02_vox"] += int(thing_m.sum())
        stats["thing_02_has_inst"] += int((thing_m & (c02["inst"] != MISSING_INSTANCE_ID)).sum())
        stats["thing_02_flow_valid"] += int((thing_m & c02["flow_valid"]).sum())
        stats["moving_02_vox"] += int(mov_m.sum())

        if ai >= 5:
            hid_m = (bits02 & 3) == 0
            stats["cab_hidden_02_vox"] += int(hid_m.sum())
            stats["cab_hidden_02_rec_1_5s"] += int((hid_m & ((hist_bits_02 & 0b000111) != 0)).sum())
            stats["cab_hidden_02_rec_2_5s"] += int((hid_m & ((hist_bits_02 & 0b011111) != 0)).sum())

        coup = z04["coupling"]
        anchor_data.append({
            "scene_id": sid,
            "frame_index": idx,
            "anchor_pos": ai,
            "split": scene_meta["split"],
            "category": scene_meta["category"],
            "family": scene_meta["family"],
            "map": scene_meta["map"],
            "weather_profile": scene_meta["weather_profile"],
            "yaw_deg": float(coup[0]),
            "abs_yaw_deg": float(abs(coup[0])),
            "art_rate_dps": float(kin["articulation_rate_dps"]),
            "speed_mps": float(z04["forward_speed_mps"]),
            "occ04_n": int(len(c04["sem"])),
            "occ02_n": int(len(c02["sem"])),
            "num_fg_actors": n_act,
            "moving_02_vox": int(mov_m.sum()),
            "p1_anchor_rel": f"anchors/{sid}/{idx:05d}.npz",
            "p1_occ02_rel": f"occ_02/{sid}/{idx:05d}.npz",
            "sup4d_rel": f"sup_2hz/{sid}/{idx:05d}.npz",
        })

    stats["unique_thing_actors"] = len(stats["unique_thing_actors"])
    return {
        "scene_id": sid,
        "split": scene_meta["split"],
        "stats": stats,
        "anchors": anchor_data,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit-scenes", type=int, default=0, help="If >0, process first N scenes (smoke test)")
    parser.add_argument("--no-verify-parity", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    CACHE_4D_ROOT.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_PATH) as f:
        manifest = yaml.safe_load(f)
    scenes = manifest["scenes"]
    if args.limit_scenes > 0:
        scenes = scenes[: args.limit_scenes]

    print(
        f"Building ArtMem4D incremental 4D cache for {len(scenes)} scenes "
        f"({len(scenes) * len(ANCHOR_INDICES)} anchors), workers={args.workers}, "
        f"verify_parity={not args.no_verify_parity}"
    )

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(process_scene, sm, not args.no_verify_parity, args.overwrite): sm["scene_id"]
            for sm in scenes
        }
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            if i % 10 == 0 or i == len(scenes):
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (len(scenes) - i) / max(rate, 1e-6)
                print(f"  [{i:3d}/{len(scenes)}] elapsed={elapsed:.1f}s, eta={eta:.1f}s")

    order_map = {sm["scene_id"]: i for i, sm in enumerate(scenes)}
    results.sort(key=lambda r: order_map[r["scene_id"]])

    all_anchors = []
    agg = {
        "n_anchors": 0,
        "parity_02_ok": 0,
        "parity_04_ok": 0,
        "obb_rec_actor_vox": 0,
        "obb_rec_level_vox": 0,
        "thing_02_vox": 0,
        "thing_02_has_inst": 0,
        "thing_02_flow_valid": 0,
        "moving_02_vox": 0,
        "cab_hidden_02_vox": 0,
        "cab_hidden_02_rec_1_5s": 0,
        "cab_hidden_02_rec_2_5s": 0,
        "unique_thing_actors_sum": 0,
        "total_bytes": 0,
    }
    split_stats = {
        sp: {"scenes": 0, "anchors": 0, "thing_02_vox": 0, "moving_02_vox": 0}
        for sp in ("train", "val", "test")
    }

    for r in results:
        all_anchors.extend(r["anchors"])
        st = r["stats"]
        sp = r["split"]
        split_stats[sp]["scenes"] += 1
        split_stats[sp]["anchors"] += st["n_anchors"]
        split_stats[sp]["thing_02_vox"] += st["thing_02_vox"]
        split_stats[sp]["moving_02_vox"] += st["moving_02_vox"]
        for k in agg:
            if k == "unique_thing_actors_sum":
                agg[k] += st["unique_thing_actors"]
            else:
                agg[k] += st[k]

    health = {
        "parity_02_exact": f"{agg['parity_02_ok']}/{agg['n_anchors']}",
        "parity_04_exact": f"{agg['parity_04_ok']}/{agg['n_anchors']}",
        "thing_02_inst_coverage_pct": round(100.0 * agg["thing_02_has_inst"] / max(agg["thing_02_vox"], 1), 4),
        "thing_02_flow_valid_pct": round(100.0 * agg["thing_02_flow_valid"] / max(agg["thing_02_vox"], 1), 4),
        "thing_02_moving_pct": round(100.0 * agg["moving_02_vox"] / max(agg["thing_02_vox"], 1), 2),
        "obb_recovered_native_actor_voxels": agg["obb_rec_actor_vox"],
        "obb_recovered_native_level_voxels": agg["obb_rec_level_vox"],
        "cab_hidden_02_recoverable_1_5s_pct": round(
            100.0 * agg["cab_hidden_02_rec_1_5s"] / max(agg["cab_hidden_02_vox"], 1), 2
        ),
        "cab_hidden_02_recoverable_2_5s_pct": round(
            100.0 * agg["cab_hidden_02_rec_2_5s"] / max(agg["cab_hidden_02_vox"], 1), 2
        ),
        "total_scene_thing_tracks": agg["unique_thing_actors_sum"],
        "total_cache_4d_mb": round(agg["total_bytes"] / (1024.0 * 1024.0), 2),
        "mean_kb_per_anchor": round(agg["total_bytes"] / max(agg["n_anchors"], 1) / 1024.0, 2),
    }

    index_obj = {
        "schema": "artmem4d_cache_4d_v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "anchor_cache_root": str(ANCHOR_CACHE_ROOT),
        "cache_4d_root": str(CACHE_4D_ROOT),
        "num_scenes": len(scenes),
        "num_anchors": len(all_anchors),
        "anchor_indices": ANCHOR_INDICES,
        "hist_max_k": HIST_MAX_K,
        "grid_min_m": GRID_MIN_M.tolist(),
        "grid_04_shape": list(GRID_04_SHAPE),
        "grid_02_shape": list(GRID_02_SHAPE),
        "class_names": CLASS_NAMES,
        "thing_classes": THING_CLASSES,
        "foreground_classes": FOREGROUND_CLASSES,
        "background_classes": BACKGROUND_CLASSES,
        "split_stats": split_stats,
        "health_audit": health,
        "anchors": all_anchors,
    }

    idx_name = "index_4d.json" if args.limit_scenes == 0 else f"index_4d_smoke_{args.limit_scenes}.json"
    out_idx = CACHE_4D_ROOT / idx_name
    with open(out_idx, "w") as f:
        json.dump(index_obj, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    print(f"\nFinished in {elapsed:.1f}s! Saved {out_idx}")
    print("Health audit:", json.dumps(health, indent=2))
    print("Split stats:", json.dumps(split_stats, indent=2))


if __name__ == "__main__":
    main()
