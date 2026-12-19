"""Unified PyTorch 4D Dataset for ArtMem4D (HaulRig3D-4D).

Combines the read-only 2 Hz multimodal anchor cache (data/haulrig3d/cache_2hz)
with ArtMem4D's incremental 4D supervision cache (./cache_4d)
to serve streaming temporal windows [t-K .. t] + future forecasting targets [t+1 .. t+H]
at 0.4 m and/or 0.2 m resolution, with exact ego-compensated 5-Radar Doppler velocities
and articulation kinematics.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from artmem4d.taxonomy import (
    FREE_CLASS,
    GRID_02_SHAPE,
    GRID_02_VOXEL_M,
    GRID_04_SHAPE,
    GRID_04_VOXEL_M,
    GRID_MIN_M,
    IGNORE_INDEX,
    MISSING_INSTANCE_ID,
)

IMG_H = 256
IMG_W = 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def unpack_occ_dense(
    xyz: np.ndarray,
    sem: np.ndarray,
    bits: np.ndarray,
    mixed: np.ndarray,
    free_packed: np.ndarray,
    self_packed: np.ndarray,
    shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct dense (gt_sem, source_bits, mixed_mask, self_mask) grids."""
    n_tot = int(np.prod(shape))
    free_mask = np.unpackbits(free_packed, bitorder="little")[:n_tot].reshape(shape).astype(bool)
    self_mask = np.unpackbits(self_packed, bitorder="little")[:n_tot].reshape(shape).astype(bool)

    gt = np.full(shape, IGNORE_INDEX, dtype=np.uint8)
    gt[free_mask] = FREE_CLASS

    src_bits = np.zeros(shape, dtype=np.uint8)
    mixed_grid = np.zeros(shape, dtype=bool)

    if len(xyz) > 0:
        ix, iy, iz = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        gt[ix, iy, iz] = sem
        src_bits[ix, iy, iz] = bits
        mixed_grid[ix, iy, iz] = mixed

    gt[self_mask] = IGNORE_INDEX
    return gt, src_bits, mixed_grid, self_mask


def unpack_4d_aux_dense(
    xyz: np.ndarray,
    inst: np.ndarray,
    flow_vel: np.ndarray,
    flow_fwd05: np.ndarray,
    flow_valid: np.ndarray,
    flow_fwd05_valid: np.ndarray,
    hist_vis_bits: np.ndarray,
    shape: tuple[int, int, int],
) -> dict[str, np.ndarray]:
    """Unpack sparse 4D supervision arrays onto dense 3D grids (for 0.4 m training or 0.2 m evaluation)."""
    inst_g = np.full(shape, MISSING_INSTANCE_ID, dtype=np.uint32)
    vel_g = np.zeros(shape + (3,), dtype=np.float32)
    disp_g = np.zeros(shape + (3,), dtype=np.float32)
    fv_g = np.zeros(shape, dtype=bool)
    dv_g = np.zeros(shape, dtype=bool)
    hb_g = np.zeros(shape, dtype=np.uint8)

    if len(xyz) > 0:
        ix, iy, iz = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        inst_g[ix, iy, iz] = inst
        vel_g[ix, iy, iz] = flow_vel.astype(np.float32)
        disp_g[ix, iy, iz] = flow_fwd05.astype(np.float32)
        fv_g[ix, iy, iz] = flow_valid
        dv_g[ix, iy, iz] = flow_fwd05_valid
        hb_g[ix, iy, iz] = hist_vis_bits

    return {
        "gt_inst": inst_g,
        "gt_flow_vel": vel_g,
        "gt_flow_fwd05": disp_g,
        "flow_valid": fv_g,
        "flow_fwd05_valid": dv_g,
        "hist_vis_bits": hb_g,
    }


def compute_ego_compensated_radar(
    radar_xyzv_sid: np.ndarray,
    radar_sensor_pos_ego: np.ndarray,
    radar_sensor_vel_ego: np.ndarray,
) -> np.ndarray:
    """Append ego-compensated dynamic radial velocity v_r_dyn to radar points.

    Input:  (N, 5) [x, y, z, v_r_raw, sid]
    Output: (N, 6) [x, y, z, v_r_raw, v_r_dyn, sid]

    Using CARLA's verified Doppler sign convention:
      v_r_raw = +u_ray . (v_obj - v_sensor)  (positive = receding)
      => v_r_dyn = v_r_raw + u_ray . v_sensor = u_ray . v_obj
    Static clutter collapses to ~0.00 +/- 0.05 m/s; moving objects stand out cleanly.
    """
    if len(radar_xyzv_sid) == 0:
        return np.zeros((0, 6), dtype=np.float32)

    pts = radar_xyzv_sid[:, :3].astype(np.float32)
    v_raw = radar_xyzv_sid[:, 3].astype(np.float32)
    sid = np.clip(np.rint(radar_xyzv_sid[:, 4]).astype(np.int64), 0, len(radar_sensor_pos_ego) - 1)

    orig = radar_sensor_pos_ego[sid]
    v_sens = radar_sensor_vel_ego[sid]
    ray = pts - orig
    rn = np.linalg.norm(ray, axis=1, keepdims=True)
    u_ray = ray / np.maximum(rn, 1e-4)
    v_dyn = v_raw + np.sum(u_ray * v_sens, axis=1)

    return np.concatenate([pts, v_raw[:, None], v_dyn[:, None], radar_xyzv_sid[:, 4:5].astype(np.float32)], axis=1)


def compute_trailer_prior_grid(
    T_world_tractor: np.ndarray,
    T_world_trailer_box: np.ndarray,
    trailer_extent_m: np.ndarray,
    grid_shape: tuple[int, int, int] = GRID_04_SHAPE,
    voxel_size: float = GRID_04_VOXEL_M,
) -> np.ndarray:
    """Compute 4-channel Articulation-Aware Trailer Geometry Prior in tractor frame."""
    nx, ny, nz = grid_shape
    xs = GRID_MIN_M[0] + (np.arange(nx, dtype=np.float32) + 0.5) * voxel_size
    ys = GRID_MIN_M[1] + (np.arange(ny, dtype=np.float32) + 0.5) * voxel_size
    zs = GRID_MIN_M[2] + (np.arange(nz, dtype=np.float32) + 0.5) * voxel_size

    T_tb_c = (np.linalg.inv(T_world_trailer_box) @ T_world_tractor).astype(np.float32)
    R, t = T_tb_c[:3, :3], T_tb_c[:3, 3]

    px = xs[:, None, None] * R[0, 0] + ys[None, :, None] * R[0, 1] + zs[None, None, :] * R[0, 2] + t[0]
    py = xs[:, None, None] * R[1, 0] + ys[None, :, None] * R[1, 1] + zs[None, None, :] * R[1, 2] + t[1]
    pz = xs[:, None, None] * R[2, 0] + ys[None, :, None] * R[2, 1] + zs[None, None, :] * R[2, 2] + t[2]

    ex, ey, ez = [float(v) for v in trailer_extent_m]
    in_box = (np.abs(px) <= ex) & (np.abs(py) <= ey) & (np.abs(pz) <= ez)

    o_c = np.array([1.0, 0.0, 4.46], dtype=np.float32)
    o_tb = R @ o_c + t
    dx, dy, dz = px - o_tb[0], py - o_tb[1], pz - o_tb[2]
    tmin = np.full(grid_shape, 1e-4, dtype=np.float32)
    tmax = np.full(grid_shape, 1.0 - 1e-4, dtype=np.float32)
    for d_axis, o_axis, h_axis in [(dx, o_tb[0], ex), (dy, o_tb[1], ey), (dz, o_tb[2], ez)]:
        safe_d = np.where(np.abs(d_axis) < 1e-6, 1e-6, d_axis)
        t1 = (-h_axis - o_axis) / safe_d
        t2 = (h_axis - o_axis) / safe_d
        tmin = np.maximum(tmin, np.minimum(t1, t2))
        tmax = np.minimum(tmax, np.maximum(t1, t2))
    shadow = (tmin <= tmax) & (~in_box)

    lat_norm = np.clip(py / (ey + 8.0), -1.0, 1.0)
    z_band = (pz >= -ez - 0.5) & (pz <= -ez + 3.0)
    rear_zone = z_band & (px >= -(ex + 8.0)) & (px < -ex) & (np.abs(py) <= ey + 3.0)

    return np.stack(
        [in_box.astype(np.float32), shadow.astype(np.float32), lat_norm, rear_zone.astype(np.float32)],
        axis=0,
    )


class HaulRig3D4DDataset(Dataset):
    """Streaming 4D Multimodal Dataset for ArtMem4D & baselines."""

    def __init__(
        self,
        cache_4d_root: str | Path = "./cache_4d",
        anchor_cache_root: str | Path = "data/haulrig3d/cache_2hz",
        split: str = "train",
        index_file: str = "index_4d.json",
        num_history: int = 3,
        num_future: int = 4,
        eval_start_pos: int | None = None,
        eval_end_pos: int | None = None,
        load_rgb: bool = True,
        load_lidar: bool = True,
        load_radar: bool = True,
        load_occ02: bool = True,
        unpack_dense_02_aux: bool = False,
        unpack_dense_04_aux: bool = True,
        load_future_02: bool = False,
        build_articulation_prior: bool = False,
        augment: bool = False,
    ) -> None:
        self.cache_4d_root = Path(cache_4d_root)
        self.anchor_cache_root = Path(anchor_cache_root)
        self.split = split
        self.num_history = num_history
        self.num_future = num_future
        self.load_rgb = load_rgb
        self.load_lidar = load_lidar
        self.load_radar = load_radar
        self.load_occ02 = load_occ02
        self.unpack_dense_02_aux = unpack_dense_02_aux
        self.unpack_dense_04_aux = unpack_dense_04_aux
        self.load_future_02 = load_future_02
        self.build_articulation_prior = build_articulation_prior
        self.augment = augment and (split == "train")

        with open(self.cache_4d_root / index_file) as f:
            idx_obj = json.load(f)

        by_scene: dict[str, list[dict[str, Any]]] = {}
        for a in idx_obj["anchors"]:
            if a["split"] != split:
                continue
            by_scene.setdefault(a["scene_id"], []).append(a)

        self.samples: list[dict[str, Any]] = []
        for sid, alist in sorted(by_scene.items()):
            alist.sort(key=lambda x: x["frame_index"])
            n_s = len(alist)
            lo = max(num_history, eval_start_pos if eval_start_pos is not None else 0)
            hi = min(n_s - num_future, (eval_end_pos + 1) if eval_end_pos is not None else n_s)
            for i in range(lo, hi):
                entry = dict(alist[i])
                # History sequence ordered chronologically: [t-K, ..., t-1, t]
                entry["seq_entries"] = [alist[i - k] for k in range(num_history, -1, -1)]
                # Future sequence ordered [t+1, ..., t+H]
                entry["fut_entries"] = [alist[i + h] for h in range(1, num_future + 1)]
                entry["prev_entry"] = alist[i - 1] if i > 0 else None
                self.samples.append(entry)

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _decode_rgbs(z: Any) -> np.ndarray:
        imgs = np.empty((8, 3, IMG_H, IMG_W), dtype=np.float32)
        for ci in range(8):
            with Image.open(io.BytesIO(z[f"rgb_{ci}"].tobytes())) as im:
                arr = np.asarray(im, dtype=np.float32) / 255.0
            imgs[ci] = (arr.transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD
        return imgs

    def __getitem__(self, idx: int) -> dict[str, Any]:
        meta = self.samples[idx]
        z_cur = np.load(self.anchor_cache_root / meta["p1_anchor_rel"])
        s_cur = np.load(self.cache_4d_root / meta["sup4d_rel"])

        T_w_c = z_cur["T_world_tractor"].astype(np.float64)
        T_c_w = np.linalg.inv(T_w_c)
        T_w_tb = z_cur["T_world_trailer_box"].astype(np.float64)
        T_w_cb = z_cur["T_world_tractor_box"].astype(np.float64)
        t_ext = z_cur["trailer_extent_m"].astype(np.float32)
        c_ext = z_cur["tractor_extent_m"].astype(np.float32)
        coupling = z_cur["coupling"].astype(np.float32)

        # Current 0.4 m GT
        gt04, bits04, mixed04, self04 = unpack_occ_dense(
            z_cur["occ04_xyz"], z_cur["occ04_sem"], z_cur["occ04_bits"],
            z_cur["occ04_mixed"], z_cur["occ04_free_packed"], z_cur["occ04_self_packed"],
            GRID_04_SHAPE,
        )

        item: dict[str, Any] = {
            "scene_id": meta["scene_id"],
            "frame_index": int(meta["frame_index"]),
            "anchor_pos": int(meta["anchor_pos"]),
            "family": meta["family"],
            "category": meta["category"],
            "weather_profile": meta["weather_profile"],
            "map": meta["map"],
            "yaw_deg": float(coupling[0]),
            "coupling": torch.from_numpy(coupling),
            "ego_vel_ego": torch.from_numpy(s_cur["ego_vel_ego"].astype(np.float32)),
            "ego_omega_ego": torch.from_numpy(s_cur["ego_omega_ego"].astype(np.float32)),
            "articulation_rate_dps": torch.tensor(float(s_cur["articulation_rate_dps"]), dtype=torch.float32),
            "T_world_tractor": torch.from_numpy(T_w_c),
            "T_world_trailer_box": torch.from_numpy(T_w_tb),
            "T_world_tractor_box": torch.from_numpy(T_w_cb),
            "trailer_extent_m": torch.from_numpy(t_ext),
            "tractor_extent_m": torch.from_numpy(c_ext),
            "gt_sem_04": torch.from_numpy(gt04),
            "source_bits_04": torch.from_numpy(bits04),
            "mixed_mask_04": torch.from_numpy(mixed04),
            "self_mask_04": torch.from_numpy(self04),
        }

        if meta["prev_entry"] is not None:
            z_prev = np.load(self.anchor_cache_root / meta["prev_entry"]["p1_anchor_rel"])
            item["prev_T_world_trailer_box"] = torch.from_numpy(z_prev["T_world_trailer_box"].astype(np.float64))
        else:
            item["prev_T_world_trailer_box"] = torch.from_numpy(T_w_tb.copy())

        if self.unpack_dense_04_aux:
            aux04 = unpack_4d_aux_dense(
                z_cur["occ04_xyz"], s_cur["occ04_inst"], s_cur["occ04_flow_vel"],
                s_cur["occ04_flow_fwd05"], s_cur["occ04_flow_valid"],
                s_cur["occ04_flow_fwd05_valid"], s_cur["occ04_hist_vis_bits"],
                GRID_04_SHAPE,
            )
            item["gt_inst_04"] = torch.from_numpy(aux04["gt_inst"].astype(np.int64))
            item["gt_flow_vel_04"] = torch.from_numpy(aux04["gt_flow_vel"])
            item["gt_flow_fwd05_04"] = torch.from_numpy(aux04["gt_flow_fwd05"])
            item["flow_valid_04"] = torch.from_numpy(aux04["flow_valid"])
            item["flow_fwd05_valid_04"] = torch.from_numpy(aux04["flow_fwd05_valid"])
            item["hist_vis_bits_04"] = torch.from_numpy(aux04["hist_vis_bits"])

        if self.load_occ02:
            z02 = np.load(self.anchor_cache_root / meta["p1_occ02_rel"])
            gt02, bits02, mixed02, self02 = unpack_occ_dense(
                z02["occ02_xyz"], z02["occ02_sem"], z02["occ02_bits"],
                z02["occ02_mixed"], z02["occ02_free_packed"], z02["occ02_self_packed"],
                GRID_02_SHAPE,
            )
            item["gt_sem_02"] = torch.from_numpy(gt02)
            item["source_bits_02"] = torch.from_numpy(bits02)
            item["mixed_mask_02"] = torch.from_numpy(mixed02)
            item["self_mask_02"] = torch.from_numpy(self02)
            # Compact sparse 0.2 m flow/inst supervision (always tiny!)
            item["occ02_xyz"] = torch.from_numpy(z02["occ02_xyz"].astype(np.int32))
            item["occ02_inst"] = torch.from_numpy(s_cur["occ02_inst"].astype(np.int64))
            item["occ02_flow_vel"] = torch.from_numpy(s_cur["occ02_flow_vel"].astype(np.float32))
            item["occ02_flow_fwd05"] = torch.from_numpy(s_cur["occ02_flow_fwd05"].astype(np.float32))
            item["occ02_flow_valid"] = torch.from_numpy(s_cur["occ02_flow_valid"])
            item["occ02_hist_vis_bits"] = torch.from_numpy(s_cur["occ02_hist_vis_bits"])

            if self.unpack_dense_02_aux:
                aux02 = unpack_4d_aux_dense(
                    z02["occ02_xyz"], s_cur["occ02_inst"], s_cur["occ02_flow_vel"],
                    s_cur["occ02_flow_fwd05"], s_cur["occ02_flow_valid"],
                    s_cur["occ02_flow_fwd05_valid"], s_cur["occ02_hist_vis_bits"],
                    GRID_02_SHAPE,
                )
                item["gt_inst_02"] = torch.from_numpy(aux02["gt_inst"].astype(np.int64))
                item["gt_flow_vel_02"] = torch.from_numpy(aux02["gt_flow_vel"])
                item["gt_flow_fwd05_02"] = torch.from_numpy(aux02["gt_flow_fwd05"])
                item["flow_valid_02"] = torch.from_numpy(aux02["flow_valid"])
                item["flow_fwd05_valid_02"] = torch.from_numpy(aux02["flow_fwd05_valid"])
                item["hist_vis_bits_02"] = torch.from_numpy(aux02["hist_vis_bits"])

        # Streaming history sequence [t-K, ..., t] (oldest -> newest)
        seq_lidar: list[torch.Tensor] = []
        seq_radar: list[torch.Tensor] = []
        seq_rgb: list[np.ndarray] = []
        seq_P: list[np.ndarray] = []
        seq_T_cur_from_k: list[np.ndarray] = []
        seq_T_w_tractor: list[np.ndarray] = []
        seq_T_w_trailer: list[np.ndarray] = []
        seq_coupling: list[np.ndarray] = []
        seq_ego_kin: list[np.ndarray] = []
        seq_rad_pos: list[np.ndarray] = []

        for si, sent in enumerate(meta["seq_entries"]):
            is_cur = (si == len(meta["seq_entries"]) - 1)
            zs = z_cur if is_cur else np.load(self.anchor_cache_root / sent["p1_anchor_rel"])
            ss = s_cur if is_cur else np.load(self.cache_4d_root / sent["sup4d_rel"])

            Tw_k = zs["T_world_tractor"].astype(np.float64)
            seq_T_cur_from_k.append((T_c_w @ Tw_k).astype(np.float32))
            seq_T_w_tractor.append(Tw_k)
            seq_T_w_trailer.append(zs["T_world_trailer_box"].astype(np.float64))
            seq_coupling.append(zs["coupling"].astype(np.float32))
            kin_vec = np.concatenate([
                ss["ego_vel_ego"].astype(np.float32),
                ss["ego_omega_ego"].astype(np.float32),
                np.array([float(ss["articulation_rate_dps"])], dtype=np.float32),
            ])
            seq_ego_kin.append(kin_vec)
            seq_rad_pos.append(ss["radar_sensor_pos_ego"].astype(np.float32))

            if self.load_lidar:
                pts = zs["lidar_xyzi_sid"].astype(np.float32)
                if self.augment and len(pts) > 100:
                    keep = np.random.rand(len(pts)) > 0.05
                    pts = pts[keep]
                    pts[:, :3] += np.random.normal(0.0, 0.02, size=(len(pts), 3)).astype(np.float32)
                seq_lidar.append(torch.from_numpy(pts))

            if self.load_radar:
                rpts = compute_ego_compensated_radar(
                    zs["radar_xyzv_sid"],
                    ss["radar_sensor_pos_ego"],
                    ss["radar_sensor_vel_ego"],
                )
                seq_radar.append(torch.from_numpy(rpts))

            if self.load_rgb:
                seq_rgb.append(self._decode_rgbs(zs))
                seq_P.append(zs["P_img_ego"].astype(np.float32))

        item["seq_T_cur_from_k"] = torch.from_numpy(np.stack(seq_T_cur_from_k, axis=0))      # (T, 4, 4)
        item["seq_T_world_tractor"] = torch.from_numpy(np.stack(seq_T_w_tractor, axis=0))    # (T, 4, 4)
        item["seq_T_world_trailer_box"] = torch.from_numpy(np.stack(seq_T_w_trailer, axis=0))# (T, 4, 4)
        item["seq_coupling"] = torch.from_numpy(np.stack(seq_coupling, axis=0))              # (T, 4)
        item["seq_ego_kin"] = torch.from_numpy(np.stack(seq_ego_kin, axis=0))                # (T, 7)
        item["seq_radar_sensor_pos_ego"] = torch.from_numpy(np.stack(seq_rad_pos, axis=0))   # (T, 5, 3)

        if self.load_lidar:
            item["seq_lidar"] = seq_lidar
            item["lidar"] = seq_lidar[-1]
        if self.load_radar:
            item["seq_radar"] = seq_radar
            item["radar"] = seq_radar[-1]
        if self.load_rgb:
            item["seq_rgb"] = torch.from_numpy(np.stack(seq_rgb, axis=0))                    # (T, 8, 3, H, W)
            item["seq_P_img_ego"] = torch.from_numpy(np.stack(seq_P, axis=0))                # (T, 8, 3, 4)
            item["rgb"] = item["seq_rgb"][-1]
            item["P_img_ego"] = item["seq_P_img_ego"][-1]

        # Future forecasting targets [t+1 .. t+H]
        if self.num_future > 0:
            fut_sem_04 = []
            fut_sem_02 = []
            fut_T_h_from_cur = []
            fut_T_w_trailer = []
            fut_coupling = []
            for fent in meta["fut_entries"]:
                zf = np.load(self.anchor_cache_root / fent["p1_anchor_rel"])
                Tw_h = zf["T_world_tractor"].astype(np.float64)
                fut_T_h_from_cur.append((np.linalg.inv(Tw_h) @ T_w_c).astype(np.float32))
                fut_T_w_trailer.append(zf["T_world_trailer_box"].astype(np.float64))
                fut_coupling.append(zf["coupling"].astype(np.float32))
                gt_f04, _, _, _ = unpack_occ_dense(
                    zf["occ04_xyz"], zf["occ04_sem"], zf["occ04_bits"],
                    zf["occ04_mixed"], zf["occ04_free_packed"], zf["occ04_self_packed"],
                    GRID_04_SHAPE,
                )
                fut_sem_04.append(gt_f04)
                if self.load_future_02:
                    zf02 = np.load(self.anchor_cache_root / fent["p1_occ02_rel"])
                    gt_f02, _, _, _ = unpack_occ_dense(
                        zf02["occ02_xyz"], zf02["occ02_sem"], zf02["occ02_bits"],
                        zf02["occ02_mixed"], zf02["occ02_free_packed"], zf02["occ02_self_packed"],
                        GRID_02_SHAPE,
                    )
                    fut_sem_02.append(gt_f02)

            item["future_gt_sem_04"] = torch.from_numpy(np.stack(fut_sem_04, axis=0))        # (H, 192, 128, 37)
            item["future_T_h_from_cur"] = torch.from_numpy(np.stack(fut_T_h_from_cur, axis=0))# (H, 4, 4)
            item["future_T_world_trailer_box"] = torch.from_numpy(np.stack(fut_T_w_trailer, axis=0))
            item["future_coupling"] = torch.from_numpy(np.stack(fut_coupling, axis=0))       # (H, 4)
            if self.load_future_02:
                item["future_gt_sem_02"] = torch.from_numpy(np.stack(fut_sem_02, axis=0))    # (H, 384, 256, 74)

        if self.build_articulation_prior:
            item["articulation_prior_04"] = torch.from_numpy(
                compute_trailer_prior_grid(T_w_c, T_w_tb, t_ext, GRID_04_SHAPE, GRID_04_VOXEL_M)
            )

        return item


def artmem4d_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Custom collate preserving variable-length sparse point/voxel tensors as lists."""
    var_len_keys = {
        "lidar", "radar", "seq_lidar", "seq_radar",
        "occ02_xyz", "occ02_inst", "occ02_flow_vel", "occ02_flow_fwd05",
        "occ02_flow_valid", "occ02_hist_vis_bits",
    }
    out: dict[str, Any] = {}
    for k in batch[0].keys():
        if k in var_len_keys:
            out[k] = [b[k] for b in batch]
        elif isinstance(batch[0][k], torch.Tensor):
            out[k] = torch.stack([b[k] for b in batch], dim=0)
        else:
            out[k] = [b[k] for b in batch]
    return out
