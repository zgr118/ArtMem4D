#!/usr/bin/env python3
"""Phase 0 Single-Scene Probe for ArtMem4D (HaulRig3D-4D).

Performs 7 end-to-end verification checks on a single raw 10 Hz scene:
  1. Temporal synchrony, dt continuity, and T_world_ego vs frame_meta pose parity.
  2. Native 0.1 m occupancy `instance (uint32)` <-> `boxes_3d` matching, unmatched ID audit,
     missing-instance OBB fallback check, and temporal ID persistence (0.1 s & 0.5 s).
  3. OBB geometric containment sanity check (voxel centers transformed into actor box frame).
  4. Rigid-body 3D voxel scene flow extraction & forward-warping self-consistency (0.1 s & 0.5 s),
     comparing exact SE(3) warp vs linear velocity extrapolation across Car / HeavyVehicle / VRU / Static.
  5. 5-Radar Doppler radial velocity cross-check (verifying sign convention & physical accuracy).
  6. 0.2 m & 0.4 m coarsening with instance ID + 3D flow aggregation, bit-for-bit parity check
     against the 2 Hz anchor cache's cached `occ_02` and `anchors`, conflict rate, and incremental storage estimate.
  7. Dynamic trailer occlusion & pre-turn cab memory recoverability audit (core ArtMem4D thesis).
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

# Allow running directly as a script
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

SCENES_ROOT = Path("data/haulrig3d/raw_scenes")
ANCHOR_CACHE_ROOT = Path("data/haulrig3d/cache_2hz")


def _voxel_centers_ego(xyz: np.ndarray, voxel_m: float) -> np.ndarray:
    return xyz.astype(np.float64) * voxel_m + (GRID_MIN_M.astype(np.float64) + 0.5 * voxel_m)


def _transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def _load_scene_metadata(scene_dir: Path, num_frames: int = 200):
    """Load all 200 frames of detection boxes_3d and frame_meta.

    Splits boxes_3d into:
      - det_by_id[t]: int CARLA actor IDs (spawned vehicles, walkers, props, ego)
      - level_boxes[t]: string 'level:*' map-baked static parked vehicles
    """
    dets: list[dict[str, Any]] = []
    det_by_id: list[dict[int, dict[str, Any]]] = []
    level_boxes: list[dict[str, dict[str, Any]]] = []
    fms: list[dict[str, Any]] = []

    for idx in range(num_frames):
        with gzip.open(scene_dir / "perception_v1" / "detection" / f"{idx:05d}.json.gz", "rt") as f:
            d = json.load(f)
        dets.append(d)
        by_id: dict[int, dict[str, Any]] = {}
        lvl: dict[str, dict[str, Any]] = {}
        for b in d["boxes_3d"]:
            raw_id = b["id"]
            rec = {
                "raw_id": raw_id,
                "category": b["category"],
                "type_id": b.get("type_id"),
                "is_ego": bool(b.get("is_ego", False)),
                "T_world_box": np.array(b["T_world_box"], dtype=np.float64),
                "size_lwh_m": np.array(b["size_lwh_m"], dtype=np.float64),
                "center_world_m": np.array(b["center_world_m"], dtype=np.float64),
            }
            if isinstance(raw_id, int):
                rec["id"] = raw_id
                by_id[raw_id] = rec
            else:
                rec["id"] = str(raw_id)
                lvl[str(raw_id)] = rec
        det_by_id.append(by_id)
        level_boxes.append(lvl)

        with open(scene_dir / "perception_v1" / "frame_meta" / f"{idx:05d}.json") as f:
            fm = json.load(f)
        fms.append(fm)

    return dets, det_by_id, level_boxes, fms


def _compute_instance_rigid_vel_world(
    pts_w: np.ndarray,
    inst_ids: np.ndarray,
    t: int,
    det_by_id: list[dict[int, dict[str, Any]]],
    timestamps: np.ndarray,
    num_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-voxel instantaneous world velocity (m/s) via central/forward/backward SE(3) rigid diff.

    Returns:
      vel_w: (N, 3) float64 world-frame velocity (0 for static / unmatched)
      has_flow: (N,) bool True if rigid velocity was computed from >=2 frames of boxes_3d
    """
    n = len(pts_w)
    vel_w = np.zeros((n, 3), dtype=np.float64)
    has_flow = np.zeros(n, dtype=bool)
    cur_map = det_by_id[t]

    valid_mask = inst_ids != MISSING_INSTANCE_ID
    if not valid_mask.any():
        return vel_w, has_flow

    prev_map = det_by_id[t - 1] if t > 0 else {}
    next_map = det_by_id[t + 1] if t + 1 < num_frames else {}

    uniq_ids = np.unique(inst_ids[valid_mask])
    for uid_np in uniq_ids:
        uid = int(uid_np)
        if uid not in cur_map:
            continue
        T_cur = cur_map[uid]["T_world_box"]
        T_cur_inv = np.linalg.inv(T_cur)

        has_prev = uid in prev_map
        has_next = uid in next_map
        if not has_prev and not has_next:
            continue

        m = inst_ids == uid_np
        pw = pts_w[m]

        if has_prev and has_next:
            dt = float(timestamps[t + 1] - timestamps[t - 1])
            M_prev = prev_map[uid]["T_world_box"] @ T_cur_inv
            M_next = next_map[uid]["T_world_box"] @ T_cur_inv
            p_prev = _transform_points(M_prev, pw)
            p_next = _transform_points(M_next, pw)
            vel_w[m] = (p_next - p_prev) / dt
            has_flow[m] = True
        elif has_next:
            dt = float(timestamps[t + 1] - timestamps[t])
            M_next = next_map[uid]["T_world_box"] @ T_cur_inv
            p_next = _transform_points(M_next, pw)
            vel_w[m] = (p_next - pw) / dt
            has_flow[m] = True
        elif has_prev:
            dt = float(timestamps[t] - timestamps[t - 1])
            M_prev = prev_map[uid]["T_world_box"] @ T_cur_inv
            p_prev = _transform_points(M_prev, pw)
            vel_w[m] = (pw - p_prev) / dt
            has_flow[m] = True

    return vel_w, has_flow


def _coarsen_occupancy_4d(
    xyz_native: np.ndarray,
    sem_native: np.ndarray,
    inst_native: np.ndarray,
    flow_ego_native: np.ndarray,
    self_mask_native: np.ndarray,
    bits_native: np.ndarray,
    free_packed_native: np.ndarray,
    stride: int,
    out_shape: tuple[int, int, int],
) -> dict[str, Any]:
    """Coarsen native 0.1 m occupancy + instance IDs + 3D flow to 0.2 m or 0.4 m.

    Preserves the 2 Hz anchor cache's exact semantic voting, tie-breaking, provenance bits, and free mask.
    """
    nx, ny, nz = out_shape

    crop = xyz_native[:, 2] < 148
    xyz = xyz_native[crop].astype(np.int32)
    sem = sem_native[crop]
    inst = inst_native[crop]
    flow = flow_ego_native[crop]
    smask = self_mask_native[crop]
    bits = bits_native[crop]

    self_grid = np.zeros(out_shape, dtype=bool)
    if smask.any():
        sxyz = xyz[smask]
        self_grid[sxyz[:, 0] // stride, sxyz[:, 1] // stride, sxyz[:, 2] // stride] = True

    mapped = NATIVE_TO_BENCH[sem]
    valid = (~smask) & (mapped != IGNORE_INDEX)
    xyz_dtype = np.uint8 if max(out_shape) <= 255 else np.uint16

    if valid.any():
        vxyz = xyz[valid]
        vsem = mapped[valid]
        vinst = inst[valid]
        vflow = flow[valid]
        vbits = bits[valid]

        gx = vxyz[:, 0] // stride
        gy = vxyz[:, 1] // stride
        gz = vxyz[:, 2] // stride
        flat = (gx * ny + gy) * nz + gz

        uniq_g, inv = np.unique(flat, return_inverse=True)
        n_u = len(uniq_g)
        counts = np.zeros((n_u, NUM_CLASSES), dtype=np.int32)
        np.add.at(counts, (inv, vsem), 1)

        occ_counts = counts[:, 1:]
        mixed = (occ_counts > 0).sum(axis=1) >= 2

        scores = np.where(
            occ_counts > 0,
            occ_counts * 16 + CLASS_TIE_PRIORITY[1:][None, :],
            -1,
        )
        win_sem = (np.argmax(scores, axis=1) + 1).astype(np.uint8)

        # Aggregate provenance bits over fine voxels voting for winning semantic class
        win_match = vsem == win_sem[inv]
        coarse_bits = np.zeros(n_u, dtype=np.uint8)
        np.bitwise_or.at(coarse_bits, inv[win_match], vbits[win_match])

        # Aggregate instance ID & 3D voxel flow among winning-class voxels
        coarse_inst = np.full(n_u, MISSING_INSTANCE_ID, dtype=np.uint32)
        coarse_flow = np.zeros((n_u, 3), dtype=np.float32)
        inst_conflict = np.zeros(n_u, dtype=bool)

        # Vectorized majority instance voting for cells that have any valid instance
        wm_idx = np.flatnonzero(win_match)
        wm_inv = inv[wm_idx]
        wm_inst = vinst[wm_idx]
        wm_flow = vflow[wm_idx]

        has_inst_m = wm_inst != MISSING_INSTANCE_ID
        if has_inst_m.any():
            ci_inv = wm_inv[has_inst_m]
            ci_inst = wm_inst[has_inst_m]
            ci_flow = wm_flow[has_inst_m]

            # Pair (cell_idx, inst_id) counts via 64-bit packed key
            pair_key = (ci_inv.astype(np.uint64) << np.uint64(32)) | ci_inst.astype(np.uint64)
            uniq_pair, pair_inv, pair_cnt = np.unique(pair_key, return_inverse=True, return_counts=True)
            pair_cell = (uniq_pair >> np.uint64(32)).astype(np.int64)
            pair_id = (uniq_pair & np.uint64(0xFFFFFFFF)).astype(np.uint32)

            # Check conflict: >1 unique valid instance ID in the same coarse cell
            cell_num_inst = np.zeros(n_u, dtype=np.int32)
            np.add.at(cell_num_inst, pair_cell, 1)
            inst_conflict = cell_num_inst > 1

            # Sort pairs by (cell ASC, count DESC, id ASC) to pick majority instance per cell
            order = np.lexsort((pair_id, -pair_cnt, pair_cell))
            scell = pair_cell[order]
            sid = pair_id[order]
            first_of_cell = np.concatenate([[True], scell[1:] != scell[:-1]])
            coarse_inst[scell[first_of_cell]] = sid[first_of_cell]

            # Mean flow over winning-class voxels matching the winning instance
            flow_match = ci_inst == coarse_inst[ci_inv]
            fm_cells = ci_inv[flow_match]
            fm_flows = ci_flow[flow_match]
            flow_sum = np.zeros((n_u, 3), dtype=np.float64)
            flow_cnt = np.zeros(n_u, dtype=np.int32)
            np.add.at(flow_sum, fm_cells, fm_flows)
            np.add.at(flow_cnt, fm_cells, 1)
            nz_f = flow_cnt > 0
            coarse_flow[nz_f] = (flow_sum[nz_f] / flow_cnt[nz_f, None]).astype(np.float32)

        ux = uniq_g // (ny * nz)
        rem = uniq_g % (ny * nz)
        uy = rem // nz
        uz = rem % nz
        occ_xyz = np.stack([ux, uy, uz], axis=1).astype(xyz_dtype)
    else:
        occ_xyz = np.zeros((0, 3), dtype=xyz_dtype)
        win_sem = np.zeros((0,), dtype=np.uint8)
        coarse_bits = np.zeros((0,), dtype=np.uint8)
        mixed = np.zeros((0,), dtype=bool)
        coarse_inst = np.zeros((0,), dtype=np.uint32)
        coarse_flow = np.zeros((0, 3), dtype=np.float32)
        inst_conflict = np.zeros((0,), dtype=bool)

    n_native_total = 768 * 512 * 149
    free_3d = np.unpackbits(free_packed_native, bitorder="little")[:n_native_total].reshape(768, 512, 149)
    free_crop = free_3d[:, :, :148]
    free_coarse = free_crop.reshape(nx, stride, ny, stride, nz, stride).any(axis=(1, 3, 5))

    if len(occ_xyz) > 0:
        free_coarse[occ_xyz[:, 0], occ_xyz[:, 1], occ_xyz[:, 2]] = False
    free_coarse &= ~self_grid

    free_packed = np.packbits(free_coarse.reshape(-1), bitorder="little")
    self_packed = np.packbits(self_grid.reshape(-1), bitorder="little")

    return {
        "xyz": occ_xyz,
        "sem": win_sem,
        "bits": coarse_bits,
        "mixed": mixed,
        "inst": coarse_inst,
        "flow": coarse_flow.astype(np.float16),
        "inst_conflict": inst_conflict,
        "free_packed": free_packed,
        "self_packed": self_packed,
        "free_count": int(free_coarse.sum()),
        "self_count": int(self_grid.sum()),
    }


def _extract_radar_sensor_points(raw_npz: Any, fm_sensors: dict[str, Any]):
    """Extract per-radar points in ego coords along with sensor origin in ego coords."""
    pts_ego_list, orig_ego_list, vel_list, sid_list = [], [], [], []
    for sid, rname in enumerate(RADAR_NAMES):
        arr = raw_npz[rname].astype(np.float64)
        if len(arr) == 0:
            continue
        vel, az, alt, depth = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        cos_alt = np.cos(alt)
        p_s = np.stack([
            depth * cos_alt * np.cos(az),
            depth * cos_alt * np.sin(az),
            depth * np.sin(alt),
        ], axis=1)
        T_ego_s = np.array(fm_sensors[rname]["T_ego_sensor"], dtype=np.float64)
        p_e = _transform_points(T_ego_s, p_s)
        orig_e = np.broadcast_to(T_ego_s[:3, 3], p_e.shape).copy()

        pts_ego_list.append(p_e)
        orig_ego_list.append(orig_e)
        vel_list.append(vel)
        sid_list.append(np.full(len(p_e), sid, dtype=np.int32))

    if not pts_ego_list:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int32),
        )
    return (
        np.concatenate(pts_ego_list, axis=0),
        np.concatenate(orig_ego_list, axis=0),
        np.concatenate(vel_list, axis=0),
        np.concatenate(sid_list, axis=0),
    )


def run_probe(scene_id: str, out_json: Path) -> dict[str, Any]:
    t0 = time.time()
    scene_dir = SCENES_ROOT / scene_id
    assert scene_dir.exists(), f"Scene not found: {scene_dir}"
    num_frames = 200

    print(f"==================================================================")
    print(f"ArtMem4D Phase 0 Single-Scene Probe: {scene_id}")
    print(f"==================================================================")

    dets, det_by_id, level_boxes, fms = _load_scene_metadata(scene_dir, num_frames=num_frames)
    timestamps = np.array([float(d["timestamp_s"]) for d in dets], dtype=np.float64)
    dts = np.diff(timestamps)

    # Verify whether level:* boxes are strictly static across all 200 frames
    level_max_disp_m = 0.0
    level_ref = level_boxes[0]
    for idx in range(1, num_frames):
        for lid, b in level_boxes[idx].items():
            if lid in level_ref:
                disp = float(np.linalg.norm(b["center_world_m"] - level_ref[lid]["center_world_m"]))
                level_max_disp_m = max(level_max_disp_m, disp)
    print(
        f"[Load] Loaded {num_frames} detection & frame_meta JSONs in {time.time() - t0:.2f}s "
        f"(frame0: {len(det_by_id[0])} actor boxes + {len(level_boxes[0])} level:* static boxes, "
        f"level_max_disp={level_max_disp_m:.2e}m)"
    )

    # ------------------------------------------------------------------
    # Check 1: Synchrony, dt continuity, T_world_ego vs frame_meta parity
    # ------------------------------------------------------------------
    T_world_ego_all = np.zeros((num_frames, 4, 4), dtype=np.float64)
    max_pose_diff = 0.0
    frame_sync_errors = 0
    yaws = []
    speeds = []
    with open(scene_dir / "native_frames.jsonl") as f:
        nf_rows = {int(r["index"]): r for r in (json.loads(line) for line in f)}

    # Load all 40 anchors + neighbors needed for Checks 1..7 (we check all 200 frames for Check 1 & 2!)
    class_vox_total = np.zeros(NUM_CLASSES, dtype=np.int64)
    class_vox_has_inst = np.zeros(NUM_CLASSES, dtype=np.int64)
    class_vox_in_det = np.zeros(NUM_CLASSES, dtype=np.int64)
    unmatched_id_sems: dict[str, int] = defaultdict(int)
    unmatched_ids_set: set[int] = set()

    # Check 2b: OBB fallback for Thing voxels missing instance ID (split by level:* static vs actor boxes)
    thing_missing_inst_total = 0
    thing_missing_inst_in_level_obb = 0
    thing_missing_inst_in_actor_obb = 0
    thing_missing_inst_in_any_obb = 0

    # Check 2c: Temporal persistence of dynamic instances seen in occupancy
    persist_10hz_total = 0
    persist_10hz_both = 0
    persist_10hz_any = 0
    persist_2hz_total = 0
    persist_2hz_next = 0

    # Check 3: OBB geometric containment on anchors
    obb_in_00 = 0
    obb_in_10 = 0
    obb_in_20 = 0
    obb_total = 0
    obb_signed_dists = []

    # Cache native occupancy for anchor frames AND anchor+1 / anchor+5 needed for warp verification
    anchor_set = set(ANCHOR_INDICES)
    needed_native_frames = set(ANCHOR_INDICES) | {min(199, i + 1) for i in ANCHOR_INDICES}
    native_cache: dict[int, dict[str, np.ndarray]] = {}

    for idx in range(num_frames):
        occ = np.load(scene_dir / "occupancy" / "observed_native_v1" / f"{idx:05d}.npz")
        T_occ = occ["T_world_ego"].astype(np.float64)
        T_fm = np.array(fms[idx]["platform"]["tractor"]["T_world_actor"], dtype=np.float64)
        T_world_ego_all[idx] = T_occ
        max_pose_diff = max(max_pose_diff, float(np.max(np.abs(T_occ - T_fm))))

        if not (int(occ["carla_frame"]) == int(dets[idx]["carla_frame"]) == int(fms[idx]["frame"])):
            frame_sync_errors += 1

        yaws.append(float(fms[idx]["platform"]["coupling"]["yaw_deg"]))
        speeds.append(float(nf_rows[idx].get("forward_speed_mps", 0.0)))

        xyz = occ["xyz"]
        sem_n = occ["semantic"]
        inst = occ["instance"]
        smask = occ["self_mask"]
        bits = occ["source_bits"]

        if idx in needed_native_frames:
            native_cache[idx] = {
                "xyz": xyz.copy(),
                "sem": sem_n.copy(),
                "inst": inst.copy(),
                "smask": smask.copy(),
                "bits": bits.copy(),
                "free_packed": occ["free_mask_packed"].copy() if idx in anchor_set else None,
            }

        # Check 2 across ALL 200 frames
        crop = (xyz[:, 2] < 148) & (~smask)
        bsem = NATIVE_TO_BENCH[sem_n[crop]]
        cinst = inst[crop]
        cxyz = xyz[crop]
        det_ids_t = set(det_by_id[idx].keys())

        for c in range(1, NUM_CLASSES):
            cm = bsem == c
            if not cm.any():
                continue
            cnt = int(cm.sum())
            class_vox_total[c] += cnt
            ci = cinst[cm]
            hi = ci != MISSING_INSTANCE_ID
            class_vox_has_inst[c] += int(hi.sum())
            if hi.any():
                uids = np.unique(ci[hi])
                matched_uids = [u for u in uids if int(u) in det_ids_t]
                unmatched_uids = [u for u in uids if int(u) not in det_ids_t]
                if matched_uids:
                    class_vox_in_det[c] += int(np.isin(ci, matched_uids).sum())
                for u in unmatched_uids:
                    unmatched_ids_set.add(int(u))
                    unmatched_id_sems[CLASS_NAMES[c]] += int((ci == u).sum())

            # Check OBB fallback for Thing classes missing instance ID (on anchors to stay fast)
            if idx in anchor_set and c in THING_CLASSES:
                miss_m = cm & (cinst == MISSING_INSTANCE_ID)
                if miss_m.any():
                    thing_missing_inst_total += int(miss_m.sum())
                    pts_w = _transform_points(T_occ, _voxel_centers_ego(cxyz[miss_m], NATIVE_VOXEL_M))
                    rec_actor = np.zeros(len(pts_w), dtype=bool)
                    for b in det_by_id[idx].values():
                        if b["is_ego"]:
                            continue
                        pb = _transform_points(np.linalg.inv(b["T_world_box"]), pts_w)
                        half = b["size_lwh_m"] * 0.5 + 0.15
                        rec_actor |= np.all(np.abs(pb) <= half[None, :], axis=1)
                    rec_level = np.zeros(len(pts_w), dtype=bool)
                    for b in level_boxes[idx].values():
                        pb = _transform_points(np.linalg.inv(b["T_world_box"]), pts_w)
                        half = b["size_lwh_m"] * 0.5 + 0.15
                        rec_level |= np.all(np.abs(pb) <= half[None, :], axis=1)
                    thing_missing_inst_in_actor_obb += int(rec_actor.sum())
                    thing_missing_inst_in_level_obb += int(rec_level.sum())
                    thing_missing_inst_in_any_obb += int((rec_actor | rec_level).sum())

        # Check 2c & Check 3 on 40 anchors
        if idx in anchor_set:
            thing_m = np.isin(bsem, THING_CLASSES) & (cinst != MISSING_INSTANCE_ID)
            if thing_m.any():
                t_uids = np.unique(cinst[thing_m])
                t_pts_w = _transform_points(T_occ, _voxel_centers_ego(cxyz[thing_m], NATIVE_VOXEL_M))
                t_inst = cinst[thing_m]
                for u_np in t_uids:
                    u = int(u_np)
                    if u not in det_by_id[idx]:
                        continue
                    # Persistence
                    persist_10hz_total += 1
                    in_prev = (idx > 0) and (u in det_by_id[idx - 1])
                    in_next = (idx + 1 < num_frames) and (u in det_by_id[idx + 1])
                    if (idx == 0 and in_next) or (idx == num_frames - 1 and in_prev) or (in_prev and in_next):
                        persist_10hz_both += 1
                    if in_prev or in_next:
                        persist_10hz_any += 1
                    if idx + 5 < num_frames:
                        persist_2hz_total += 1
                        if u in det_by_id[idx + 5]:
                            persist_2hz_next += 1

                    # OBB containment
                    b = det_by_id[idx][u]
                    pw_u = t_pts_w[t_inst == u_np]
                    pb_u = _transform_points(np.linalg.inv(b["T_world_box"]), pw_u)
                    half = b["size_lwh_m"] * 0.5
                    # Signed max-axis distance outside box (>0 means outside)
                    excess = np.max(np.abs(pb_u) - half[None, :], axis=1)
                    obb_total += len(excess)
                    obb_in_00 += int((excess <= 0.0).sum())
                    obb_in_10 += int((excess <= 0.10).sum())
                    obb_in_20 += int((excess <= 0.20).sum())
                    obb_signed_dists.append(excess)

    obb_signed_all = np.concatenate(obb_signed_dists) if obb_signed_dists else np.zeros((0,), dtype=np.float64)

    check1 = {
        "num_frames": num_frames,
        "frame_sync_errors": frame_sync_errors,
        "max_T_world_ego_vs_frame_meta_diff": max_pose_diff,
        "dt_min_s": float(dts.min()),
        "dt_max_s": float(dts.max()),
        "dt_mean_s": float(dts.mean()),
        "yaw_range_deg": [float(min(yaws)), float(max(yaws))],
        "speed_range_mps": [float(min(speeds)), float(max(speeds))],
    }

    check2_per_class = {}
    for c in range(1, NUM_CLASSES):
        tot = int(class_vox_total[c])
        if tot == 0:
            continue
        hi = int(class_vox_has_inst[c])
        ind = int(class_vox_in_det[c])
        check2_per_class[CLASS_NAMES[c]] = {
            "voxels_200f": tot,
            "with_inst_pct": round(100.0 * hi / tot, 3),
            "matched_in_boxes3d_pct": round(100.0 * ind / tot, 3),
            "matched_of_has_inst_pct": round(100.0 * ind / hi, 3) if hi > 0 else None,
        }

    check2 = {
        "per_class_200f": check2_per_class,
        "level_static_boxes_frame0": len(level_boxes[0]),
        "level_static_boxes_max_disp_m": level_max_disp_m,
        "unmatched_inst_ids_count": len(unmatched_ids_set),
        "unmatched_inst_voxels_by_class": dict(unmatched_id_sems),
        "thing_missing_inst_on_anchors": thing_missing_inst_total,
        "thing_missing_inst_in_level_obb": thing_missing_inst_in_level_obb,
        "thing_missing_inst_in_actor_obb": thing_missing_inst_in_actor_obb,
        "thing_missing_inst_in_any_obb": thing_missing_inst_in_any_obb,
        "thing_missing_inst_obb_recovery_pct": round(
            100.0 * thing_missing_inst_in_any_obb / max(thing_missing_inst_total, 1), 2
        ) if thing_missing_inst_total > 0 else 100.0,
        "persistence_10hz_pct": round(100.0 * persist_10hz_any / max(persist_10hz_total, 1), 3),
        "persistence_10hz_both_neighbors_pct": round(100.0 * persist_10hz_both / max(persist_10hz_total, 1), 3),
        "persistence_2hz_next_anchor_pct": round(100.0 * persist_2hz_next / max(persist_2hz_total, 1), 3),
        "persist_10hz_pairs": persist_10hz_total,
        "persist_2hz_pairs": persist_2hz_total,
    }

    check3 = {
        "thing_voxels_tested": obb_total,
        "inside_tol_0.00m_pct": round(100.0 * obb_in_00 / max(obb_total, 1), 3),
        "inside_tol_0.10m_pct": round(100.0 * obb_in_10 / max(obb_total, 1), 3),
        "inside_tol_0.20m_pct": round(100.0 * obb_in_20 / max(obb_total, 1), 3),
        "median_signed_excess_m": round(float(np.median(obb_signed_all)), 4) if len(obb_signed_all) else None,
        "p95_signed_excess_m": round(float(np.percentile(obb_signed_all, 95)), 4) if len(obb_signed_all) else None,
        "p99_signed_excess_m": round(float(np.percentile(obb_signed_all, 99)), 4) if len(obb_signed_all) else None,
    }

    print(f"[Check 1] Pose max diff={max_pose_diff:.2e}, sync_err={frame_sync_errors}, dt=[{dts.min():.5f}, {dts.max():.5f}]s, yaw={check1['yaw_range_deg']}")
    print(f"[Check 2] Unmatched IDs={len(unmatched_ids_set)} -> classes={dict(unmatched_id_sems)}, 10Hz persist={check2['persistence_10hz_pct']}%, 2Hz persist={check2['persistence_2hz_next_anchor_pct']}%")
    print(f"[Check 3] OBB containment (N={obb_total}): tol=0.0m {check3['inside_tol_0.00m_pct']}%, tol=0.1m {check3['inside_tol_0.10m_pct']}%, tol=0.2m {check3['inside_tol_0.20m_pct']}%, p95={check3['p95_signed_excess_m']}m")

    # ------------------------------------------------------------------
    # Check 4: Rigid-body 3D scene flow & forward-warp self-consistency
    # ------------------------------------------------------------------
    warp_errors = {
        "0.1s_se3": defaultdict(list),
        "0.1s_lin": defaultdict(list),
        "0.1s_nowarp": defaultdict(list),
        "0.5s_se3": defaultdict(list),
        "0.5s_lin": defaultdict(list),
        "0.5s_nowarp": defaultdict(list),
    }
    speed_stats = defaultdict(list)

    for idx in ANCHOR_INDICES:
        nc = native_cache[idx]
        crop = (nc["xyz"][:, 2] < 148) & (~nc["smask"])
        xyz = nc["xyz"][crop]
        bsem = NATIVE_TO_BENCH[nc["sem"][crop]]
        inst = nc["inst"][crop]
        pts_e = _voxel_centers_ego(xyz, NATIVE_VOXEL_M)
        pts_w = _transform_points(T_world_ego_all[idx], pts_e)

        vel_w, has_flow = _compute_instance_rigid_vel_world(
            pts_w, inst, idx, det_by_id, timestamps, num_frames
        )
        spd = np.linalg.norm(vel_w, axis=1)

        # Record speed distribution per Thing class
        for c in THING_CLASSES:
            cm = (bsem == c) & has_flow
            if cm.any():
                speed_stats[CLASS_NAMES[c]].append(spd[cm])

        # Forward warp verification at delta = 1 (0.1 s) and delta = 5 (0.5 s)
        for delta, tag in ((1, "0.1s"), (5, "0.5s")):
            t2 = idx + delta
            if t2 >= num_frames or t2 not in native_cache:
                continue
            dt = float(timestamps[t2] - timestamps[idx])
            nc2 = native_cache[t2]
            crop2 = (nc2["xyz"][:, 2] < 148) & (~nc2["smask"])
            xyz2 = nc2["xyz"][crop2]
            bsem2 = NATIVE_TO_BENCH[nc2["sem"][crop2]]
            inst2 = nc2["inst"][crop2]
            pts_w2 = _transform_points(T_world_ego_all[t2], _voxel_centers_ego(xyz2, NATIVE_VOXEL_M))

            # 4a) Static background warp check (subsample 5000 pts per anchor for speed)
            bg_m1 = np.isin(bsem, BACKGROUND_CLASSES)
            bg_m2 = np.isin(bsem2, BACKGROUND_CLASSES)
            if bg_m1.any() and bg_m2.any():
                tree_bg2 = cKDTree(pts_w2[bg_m2])
                p1_bg = pts_w[bg_m1]
                if len(p1_bg) > 3000:
                    step = len(p1_bg) // 3000
                    p1_bg = p1_bg[::step]
                # Static world point stays at pts_w; compare to ego-unwarped (no ego compensation)
                d_se3, _ = tree_bg2.query(p1_bg, k=1)
                warp_errors[f"{tag}_se3"]["StaticBG"].append(d_se3)
                # Compare if NOT ego-compensated (pts_e placed directly into t2 world frame)
                p1_bg_e = pts_e[bg_m1][::step] if len(pts_w[bg_m1]) > 3000 else pts_e[bg_m1]
                p1_bg_noego = _transform_points(T_world_ego_all[t2], p1_bg_e)
                d_no, _ = tree_bg2.query(p1_bg_noego, k=1)
                warp_errors[f"{tag}_nowarp"]["StaticBG"].append(d_no)

            # 4b) Dynamic Thing instances (only moving instances with speed > 0.3 m/s)
            for c in THING_CLASSES:
                cname = CLASS_NAMES[c]
                cm1 = (bsem == c) & (inst != MISSING_INSTANCE_ID)
                if not cm1.any():
                    continue
                for u_np in np.unique(inst[cm1]):
                    u = int(u_np)
                    if u not in det_by_id[idx] or u not in det_by_id[t2]:
                        continue
                    m2_u = (inst2 == u_np)
                    if m2_u.sum() < 10:
                        continue
                    m1_u = cm1 & (inst == u_np)
                    p1_u = pts_w[m1_u]
                    v1_u = vel_w[m1_u]
                    if float(np.mean(np.linalg.norm(v1_u, axis=1))) < 0.3:
                        continue
                    p2_u = pts_w2[m2_u]
                    tree_u2 = cKDTree(p2_u)

                    # Exact SE(3) rigid warp
                    M_rel = det_by_id[t2][u]["T_world_box"] @ np.linalg.inv(det_by_id[idx][u]["T_world_box"])
                    p1_se3 = _transform_points(M_rel, p1_u)
                    d_se3, _ = tree_u2.query(p1_se3, k=1)

                    # Linear extrapolation using instantaneous 10 Hz flow
                    p1_lin = p1_u + dt * v1_u
                    d_lin, _ = tree_u2.query(p1_lin, k=1)

                    # No object flow (static assumption in world frame)
                    d_no, _ = tree_u2.query(p1_u, k=1)

                    warp_errors[f"{tag}_se3"][cname].append(d_se3)
                    warp_errors[f"{tag}_lin"][cname].append(d_lin)
                    warp_errors[f"{tag}_nowarp"][cname].append(d_no)

    check4: dict[str, Any] = {"speed_mps_stats": {}, "warp_nn_error_cm": {}}
    for cname, arrs in speed_stats.items():
        all_s = np.concatenate(arrs)
        check4["speed_mps_stats"][cname] = {
            "voxels": int(len(all_s)),
            "moving_gt0.3_pct": round(100.0 * float((all_s > 0.3).mean()), 2),
            "mean_mps": round(float(all_s.mean()), 3),
            "p95_mps": round(float(np.percentile(all_s, 95)), 3),
            "max_mps": round(float(all_s.max()), 3),
        }

    for mode, cmap in warp_errors.items():
        check4["warp_nn_error_cm"][mode] = {}
        for cname, arrs in cmap.items():
            d_all = np.concatenate(arrs) * 100.0  # cm
            check4["warp_nn_error_cm"][mode][cname] = {
                "n_pts": int(len(d_all)),
                "median_cm": round(float(np.median(d_all)), 2),
                "mean_cm": round(float(d_all.mean()), 2),
                "p90_cm": round(float(np.percentile(d_all, 90)), 2),
            }

    print("[Check 4] Forward-warp NN error (median cm):")
    for tag in ("0.1s", "0.5s"):
        for cname in ("Car", "HeavyVehicle", "VRU", "StaticBG"):
            se3 = check4["warp_nn_error_cm"].get(f"{tag}_se3", {}).get(cname)
            lin = check4["warp_nn_error_cm"].get(f"{tag}_lin", {}).get(cname)
            now = check4["warp_nn_error_cm"].get(f"{tag}_nowarp", {}).get(cname)
            if se3:
                lin_s = f"{lin['median_cm']:.2f}cm" if lin else "N/A"
                now_s = f"{now['median_cm']:.2f}cm" if now else "N/A"
                print(f"  [{tag}] {cname:12s}: SE3={se3['median_cm']:.2f}cm (p90={se3['p90_cm']:.2f}cm), LinFlow={lin_s}, NoWarp={now_s}")

    # ------------------------------------------------------------------
    # Check 5: 5-Radar Doppler Radial Velocity Cross-Check
    # ------------------------------------------------------------------
    rad_static_obs, rad_static_pred_pos = [], []
    rad_dyn_obs, rad_dyn_pred_pos = [], []
    rad_dyn_zero_obj_pred_pos = []

    for idx in ANCHOR_INDICES:
        if idx == 0 or idx == num_frames - 1:
            continue
        raw_npz = np.load(scene_dir / "perception_v1" / "raw" / f"{idx:05d}.npz")
        r_pts_e, r_orig_e, r_vel, r_sid = _extract_radar_sensor_points(raw_npz, fms[idx]["sensors"])
        if len(r_pts_e) == 0:
            continue

        # World coords of radar points & radar sensor origins, plus sensor world velocity via central diff
        T_prev = T_world_ego_all[idx - 1]
        T_cur = T_world_ego_all[idx]
        T_next = T_world_ego_all[idx + 1]
        dt_cen = float(timestamps[idx + 1] - timestamps[idx - 1])

        r_pts_w = _transform_points(T_cur, r_pts_e)
        r_orig_w = _transform_points(T_cur, r_orig_e)
        r_orig_prev_w = _transform_points(T_prev, r_orig_e)
        r_orig_next_w = _transform_points(T_next, r_orig_e)
        v_sens_w = (r_orig_next_w - r_orig_prev_w) / dt_cen

        ray_w = r_pts_w - r_orig_w
        ray_norm = np.linalg.norm(ray_w, axis=1, keepdims=True)
        valid_ray = ray_norm[:, 0] > 0.5
        u_ray_w = np.zeros_like(ray_w)
        u_ray_w[valid_ray] = ray_w[valid_ray] / ray_norm[valid_ray]

        # Match radar points to nearest non-self 0.1 m occupancy voxel
        nc = native_cache[idx]
        crop = (nc["xyz"][:, 2] < 148) & (~nc["smask"])
        occ_pts_w = _transform_points(T_cur, _voxel_centers_ego(nc["xyz"][crop], NATIVE_VOXEL_M))
        occ_bsem = NATIVE_TO_BENCH[nc["sem"][crop]]
        occ_inst = nc["inst"][crop]
        occ_vel_w, occ_has_flow = _compute_instance_rigid_vel_world(
            occ_pts_w, occ_inst, idx, det_by_id, timestamps, num_frames
        )

        tree_occ = cKDTree(occ_pts_w)
        dists, nn_idx = tree_occ.query(r_pts_w, k=1)
        matched = valid_ray & (dists <= 0.35)
        if not matched.any():
            continue

        m_occ = nn_idx[matched]
        m_u = u_ray_w[matched]
        m_vsens = v_sens_w[matched]
        m_vobj = occ_vel_w[m_occ]
        m_rvel = r_vel[matched]
        m_bsem = occ_bsem[m_occ]
        m_hflow = occ_has_flow[m_occ]

        # Convention A (+): u_ray . (v_obj - v_sens)  (positive = receding)
        # Convention B (-): -u_ray . (v_obj - v_sens) (positive = approaching)
        pred_pos = np.sum(m_u * (m_vobj - m_vsens), axis=1)
        pred_zero_obj = np.sum(m_u * (0.0 - m_vsens), axis=1)

        is_static = np.isin(m_bsem, BACKGROUND_CLASSES)
        is_moving_dyn = np.isin(m_bsem, THING_CLASSES) & m_hflow & (np.linalg.norm(m_vobj, axis=1) > 0.5)

        if is_static.any():
            rad_static_obs.append(m_rvel[is_static])
            rad_static_pred_pos.append(pred_pos[is_static])
        if is_moving_dyn.any():
            rad_dyn_obs.append(m_rvel[is_moving_dyn])
            rad_dyn_pred_pos.append(pred_pos[is_moving_dyn])
            rad_dyn_zero_obj_pred_pos.append(pred_zero_obj[is_moving_dyn])

    def _radar_metrics(obs_l, pred_l):
        if not obs_l:
            return {"n_pts": 0}
        obs = np.concatenate(obs_l)
        pred = np.concatenate(pred_l)
        mae_pos = float(np.mean(np.abs(obs - pred)))
        mae_neg = float(np.mean(np.abs(obs + pred)))
        sign = +1 if mae_pos <= mae_neg else -1
        best_pred = sign * pred
        err = np.abs(obs - best_pred)
        corr = float(np.corrcoef(obs, best_pred)[0, 1]) if len(obs) > 2 and np.std(obs) > 1e-6 and np.std(best_pred) > 1e-6 else None
        return {
            "n_pts": int(len(obs)),
            "best_sign": "+1 (u . (v_obj - v_sens), receding+)" if sign == 1 else "-1 (-u . (v_obj - v_sens), approaching+)",
            "mae_pos_sign_mps": round(mae_pos, 4),
            "mae_neg_sign_mps": round(mae_neg, 4),
            "best_mae_mps": round(float(err.mean()), 4),
            "best_median_err_mps": round(float(np.median(err)), 4),
            "pearson_r": round(corr, 4) if corr is not None else None,
        }

    check5 = {
        "static_returns": _radar_metrics(rad_static_obs, rad_static_pred_pos),
        "moving_dynamic_returns_with_gt_flow": _radar_metrics(rad_dyn_obs, rad_dyn_pred_pos),
        "moving_dynamic_returns_assuming_static_obj": _radar_metrics(rad_dyn_obs, rad_dyn_zero_obj_pred_pos),
    }
    print(f"[Check 5] Radar static: {check5['static_returns']}")
    print(f"[Check 5] Radar moving (with GT flow): {check5['moving_dynamic_returns_with_gt_flow']}")
    print(f"[Check 5] Radar moving (if static obj): {check5['moving_dynamic_returns_assuming_static_obj']}")

    # ------------------------------------------------------------------
    # Check 6: 0.2 m & 0.4 m Coarsening, anchor Bit-for-Bit Parity, Disk Size
    # ------------------------------------------------------------------
    parity_02_exact = 0
    parity_02_checked = 0
    parity_04_exact = 0
    parity_04_checked = 0
    conflict_02_cells = 0
    inst_02_cells = 0
    conflict_04_cells = 0
    inst_04_cells = 0
    inc_bytes_list = []

    coarsened_02_anchors: dict[int, dict[str, Any]] = {}

    for idx in ANCHOR_INDICES:
        nc = native_cache[idx]
        T_cur = T_world_ego_all[idx]
        R_ego_w = T_cur[:3, :3].T  # rotate world vector -> ego-aligned axes

        pts_e = _voxel_centers_ego(nc["xyz"], NATIVE_VOXEL_M)
        pts_w = _transform_points(T_cur, pts_e)
        vel_w, _ = _compute_instance_rigid_vel_world(
            pts_w, nc["inst"], idx, det_by_id, timestamps, num_frames
        )
        flow_ego_axes = (vel_w @ R_ego_w.T).astype(np.float32)

        c02 = _coarsen_occupancy_4d(
            nc["xyz"], nc["sem"], nc["inst"], flow_ego_axes,
            nc["smask"], nc["bits"], nc["free_packed"],
            stride=2, out_shape=GRID_02_SHAPE,
        )
        c04 = _coarsen_occupancy_4d(
            nc["xyz"], nc["sem"], nc["inst"], flow_ego_axes,
            nc["smask"], nc["bits"], nc["free_packed"],
            stride=4, out_shape=GRID_04_SHAPE,
        )
        coarsened_02_anchors[idx] = c02

        has_i02 = c02["inst"] != MISSING_INSTANCE_ID
        inst_02_cells += int(has_i02.sum())
        conflict_02_cells += int(c02["inst_conflict"].sum())

        has_i04 = c04["inst"] != MISSING_INSTANCE_ID
        inst_04_cells += int(has_i04.sum())
        conflict_04_cells += int(c04["inst_conflict"].sum())

        # Bit-for-bit parity check vs the 2 Hz anchor pre-built cache
        p1_02 = ANCHOR_CACHE_ROOT / "occ_02" / scene_id / f"{idx:05d}.npz"
        if p1_02.exists():
            parity_02_checked += 1
            z2 = np.load(p1_02)
            ok2 = (
                np.array_equal(c02["xyz"], z2["occ02_xyz"])
                and np.array_equal(c02["sem"], z2["occ02_sem"])
                and np.array_equal(c02["bits"], z2["occ02_bits"])
                and np.array_equal(c02["mixed"], z2["occ02_mixed"])
                and np.array_equal(c02["free_packed"], z2["occ02_free_packed"])
                and np.array_equal(c02["self_packed"], z2["occ02_self_packed"])
            )
            if ok2:
                parity_02_exact += 1

        p1_04 = ANCHOR_CACHE_ROOT / "anchors" / scene_id / f"{idx:05d}.npz"
        if p1_04.exists():
            parity_04_checked += 1
            z4 = np.load(p1_04)
            ok4 = (
                np.array_equal(c04["xyz"], z4["occ04_xyz"])
                and np.array_equal(c04["sem"], z4["occ04_sem"])
                and np.array_equal(c04["bits"], z4["occ04_bits"])
                and np.array_equal(c04["mixed"], z4["occ04_mixed"])
                and np.array_equal(c04["free_packed"], z4["occ04_free_packed"])
                and np.array_equal(c04["self_packed"], z4["occ04_self_packed"])
            )
            if ok4:
                parity_04_exact += 1

        # Measure incremental 4D supervision compressed size (no duplication of the 2 Hz anchor cache!)
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            occ02_inst=c02["inst"],
            occ02_flow=c02["flow"],
            occ04_inst=c04["inst"],
            occ04_flow=c04["flow"],
            T_world_ego=T_cur,
            timestamp_s=np.float64(timestamps[idx]),
        )
        inc_bytes_list.append(buf.tell())

    mean_kb = float(np.mean(inc_bytes_list)) / 1024.0
    check6 = {
        "parity_02_exact": f"{parity_02_exact}/{parity_02_checked}",
        "parity_04_exact": f"{parity_04_exact}/{parity_04_checked}",
        "inst_conflict_02_pct": round(100.0 * conflict_02_cells / max(inst_02_cells, 1), 4),
        "inst_conflict_04_pct": round(100.0 * conflict_04_cells / max(inst_04_cells, 1), 4),
        "mean_incremental_4d_npz_kb": round(mean_kb, 2),
        "estimated_188_scenes_7520_anchors_gb": round(mean_kb * 7520 / (1024.0 * 1024.0), 3),
    }
    print(
        f"[Check 6] Anchor parity: 0.2m={check6['parity_02_exact']}, 0.4m={check6['parity_04_exact']} | "
        f"inst_conflict: 0.2m={check6['inst_conflict_02_pct']}%, 0.4m={check6['inst_conflict_04_pct']}% | "
        f"inc_4d_size={mean_kb:.1f} KB/anchor (~{check6['estimated_188_scenes_7520_anchors_gb']:.2f} GB for 7,520 anchors)"
    )

    # ------------------------------------------------------------------
    # Check 7: Trailer Occlusion & Pre-Turn Cab Memory Recoverability Audit
    # ------------------------------------------------------------------
    # At each anchor a_i (i >= 5), look at currently cab-hidden voxels ((bits & 3) == 0)
    # and check what fraction were directly cab-observed ((bits & 3) != 0) at t-1..t-K!
    recover_stats = {k: {"hidden_total": 0, "recovered_by_hist": 0} for k in (1, 2, 3, 4, 5)}
    bg_recover_stats = {k: {"hidden_total": 0, "recovered_by_hist": 0} for k in (1, 2, 3, 4, 5)}

    # Precompute cab-observed world-voxel integer keys (0.2 m quantization in world? Better: project hist cab-obs pts into cur ego 0.2 m grid!)
    anchor_cab_pts_w: dict[int, np.ndarray] = {}
    actor_vis_timeline: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for idx in ANCHOR_INDICES:
        c02 = coarsened_02_anchors[idx]
        T_cur = T_world_ego_all[idx]
        cab_m = (c02["bits"] & 3) != 0
        pts_w_cab = _transform_points(T_cur, _voxel_centers_ego(c02["xyz"][cab_m], GRID_02_VOXEL_M))
        anchor_cab_pts_w[idx] = pts_w_cab

        # Track Thing actor cab-visibility fraction across anchors
        thing_m = np.isin(c02["sem"], THING_CLASSES) & (c02["inst"] != MISSING_INSTANCE_ID)
        for u_np in np.unique(c02["inst"][thing_m]):
            u = int(u_np)
            um = thing_m & (c02["inst"] == u_np)
            n_tot = int(um.sum())
            n_cab = int(((c02["bits"][um] & 3) != 0).sum())
            actor_vis_timeline[u].append({
                "anchor_idx": idx,
                "yaw_deg": round(yaws[idx], 2),
                "total_02_vox": n_tot,
                "cab_vis_02_vox": n_cab,
                "cab_vis_ratio": round(n_cab / max(n_tot, 1), 3),
            })

    nx2, ny2, nz2 = GRID_02_SHAPE
    for ai in range(5, len(ANCHOR_INDICES)):
        idx = ANCHOR_INDICES[ai]
        c02 = coarsened_02_anchors[idx]
        T_ego_w = np.linalg.inv(T_world_ego_all[idx])

        hid_m = (c02["bits"] & 3) == 0
        if not hid_m.any():
            continue
        hid_xyz = c02["xyz"][hid_m].astype(np.int64)
        hid_flat = (hid_xyz[:, 0] * ny2 + hid_xyz[:, 1]) * nz2 + hid_xyz[:, 2]
        hid_is_bg = np.isin(c02["sem"][hid_m], BACKGROUND_CLASSES)

        seen_grid = np.zeros(nx2 * ny2 * nz2, dtype=bool)
        for k in range(1, 6):
            prev_idx = ANCHOR_INDICES[ai - k]
            pw_prev = anchor_cab_pts_w[prev_idx]
            if len(pw_prev) > 0:
                pe_in_cur = _transform_points(T_ego_w, pw_prev)
                g_xyz = np.floor((pe_in_cur - GRID_MIN_M.astype(np.float64)) / GRID_02_VOXEL_M).astype(np.int64)
                in_b = (
                    (g_xyz[:, 0] >= 0) & (g_xyz[:, 0] < nx2)
                    & (g_xyz[:, 1] >= 0) & (g_xyz[:, 1] < ny2)
                    & (g_xyz[:, 2] >= 0) & (g_xyz[:, 2] < nz2)
                )
                g_in = g_xyz[in_b]
                seen_grid[(g_in[:, 0] * ny2 + g_in[:, 1]) * nz2 + g_in[:, 2]] = True

            rec_mask = seen_grid[hid_flat]
            recover_stats[k]["hidden_total"] += int(len(hid_flat))
            recover_stats[k]["recovered_by_hist"] += int(rec_mask.sum())
            bg_recover_stats[k]["hidden_total"] += int(hid_is_bg.sum())
            bg_recover_stats[k]["recovered_by_hist"] += int(rec_mask[hid_is_bg].sum())

    # Summarize dynamic actors that experience occlusion transitions (had both >=50% cab visible AND <=10% cab visible frames)
    occluded_actor_events = []
    for u, tl in actor_vis_timeline.items():
        ratios = [x["cab_vis_ratio"] for x in tl]
        if len(tl) >= 3 and max(ratios) >= 0.4 and min(ratios) <= 0.15:
            # Find type_id from first detection frame where u appears
            t_type = "unknown"
            for idx_d in range(num_frames):
                if u in det_by_id[idx_d]:
                    t_type = det_by_id[idx_d][u]["type_id"]
                    break
            occluded_actor_events.append({
                "actor_id": u,
                "type_id": t_type,
                "anchors_present": len(tl),
                "min_cab_vis_ratio": min(ratios),
                "max_cab_vis_ratio": max(ratios),
                "fully_occluded_anchors": sum(1 for r in ratios if r == 0.0),
                "sample_timeline": tl[:8],
            })

    check7 = {
        "cab_hidden_02_recovery_by_history_K": {
            f"K={k} ({0.5*k:.1f}s)": {
                "all_occ_pct": round(100.0 * recover_stats[k]["recovered_by_hist"] / max(recover_stats[k]["hidden_total"], 1), 2),
                "static_bg_pct": round(100.0 * bg_recover_stats[k]["recovered_by_hist"] / max(bg_recover_stats[k]["hidden_total"], 1), 2),
                "hidden_voxels_sum": recover_stats[k]["hidden_total"],
            }
            for k in (1, 2, 3, 4, 5)
        },
        "dynamic_actors_tracked": len(actor_vis_timeline),
        "dynamic_actors_with_occlusion_transition": len(occluded_actor_events),
        "occlusion_transition_examples": occluded_actor_events[:6],
    }

    print("[Check 7] Cab-hidden 0.2 m voxel recovery from past K anchors:")
    for k_lbl, vals in check7["cab_hidden_02_recovery_by_history_K"].items():
        print(f"  {k_lbl}: all={vals['all_occ_pct']}%, static_bg={vals['static_bg_pct']}%")
    print(f"[Check 7] Dynamic actors tracked={len(actor_vis_timeline)}, with visible<->occluded transitions={len(occluded_actor_events)}")
    for ev in occluded_actor_events[:4]:
        print(f"  actor {ev['actor_id']} ({ev['type_id']}): anchors={ev['anchors_present']}, cab_vis=[{ev['min_cab_vis_ratio']}, {ev['max_cab_vis_ratio']}], full_occ_frames={ev['fully_occluded_anchors']}")

    report = {
        "scene_id": scene_id,
        "elapsed_s": round(time.time() - t0, 2),
        "check1_synchrony_and_pose": check1,
        "check2_instance_matching_and_persistence": check2,
        "check3_obb_containment": check3,
        "check4_rigid_flow_and_warp_consistency": check4,
        "check5_radar_doppler_crosscheck": check5,
        "check6_coarsening_parity_and_storage": check6,
        "check7_trailer_occlusion_and_memory_recovery": check7,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full Phase 0 probe report -> {out_json} (elapsed {report['elapsed_s']:.2f}s)")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=str, default="HR-R08-05")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()
    out_path = Path(args.out) if args.out else (ARTMEM_ROOT / "probes" / f"phase0_probe_{args.scene}.json")
    run_probe(args.scene, out_path)


if __name__ == "__main__":
    main()
