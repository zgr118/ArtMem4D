"""Occ3D-nuScenes 4D Multimodal Dataset (6-Cam + 1-LiDAR + 5-Radar + 4D Future Forecasting + Velocity)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from pyquaternion import Quaternion
from torch.utils.data import Dataset
from nuscenes.utils.data_classes import RadarPointCloud

NUSC_ROOT = Path("data/nuscenes")
RADAR_INDEX_PKL = Path("./cache_nusc/radar_index_trainval.pkl")

NUSC_CLASS_NAMES = [
    "others",               # 0
    "barrier",              # 1
    "bicycle",              # 2 (FG)
    "bus",                  # 3 (FG)
    "car",                  # 4 (FG)
    "construction_vehicle", # 5 (FG)
    "motorcycle",           # 6 (FG)
    "pedestrian",           # 7 (FG)
    "traffic_cone",         # 8
    "trailer",              # 9 (FG)
    "truck",                # 10 (FG)
    "driveable_surface",    # 11
    "other_flat",           # 12
    "sidewalk",             # 13
    "terrain",              # 14
    "manmade",              # 15
    "vegetation",           # 16
    "free",                 # 17 (FREE)
]
NUSC_NUM_CLASSES = 18
NUSC_FREE_CLASS = 17
NUSC_FG_CLASSES = (2, 3, 4, 5, 6, 7, 9, 10)

NUSC_GRID_SHAPE = (200, 200, 16)
NUSC_GRID_MIN_M = (-40.0, -40.0, -1.0)
NUSC_GRID_MAX_M = (40.0, 40.0, 5.4)
NUSC_VOXEL_M = 0.4

NUSC_CAM_ORDER = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)
REAR_CAM_INDICES = (3, 4, 5)

IMG_H = 256
IMG_W = 512
ORIG_W = 1600.0
ORIG_H = 900.0
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def _make_T(rot_quat: Any, trans: Any) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Quaternion(rot_quat).rotation_matrix
    T[:3, 3] = np.asarray(trans, dtype=np.float64)
    return T


def _resolve_nusc_path(rel_or_dot: str, root: Path = NUSC_ROOT) -> Path:
    s = rel_or_dot
    for prefix in ("./data/nuscenes/", "data/nuscenes/"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    return root / s


def rear_sector_mask_ego(shape: tuple[int, int, int] = NUSC_GRID_SHAPE) -> np.ndarray:
    """Boolean mask of a realistic rear blind cone in ego frame: x < -1.0 and |y| <= 0.7*(-x) + 2.0."""
    nx, ny, nz = shape
    xs = NUSC_GRID_MIN_M[0] + (np.arange(nx, dtype=np.float32) + 0.5) * NUSC_VOXEL_M
    ys = NUSC_GRID_MIN_M[1] + (np.arange(ny, dtype=np.float32) + 0.5) * NUSC_VOXEL_M
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    m2d = (gx < -1.0) & (np.abs(gy) <= 0.7 * (-gx) + 2.0)
    return np.broadcast_to(m2d[:, :, None], (nx, ny, nz)).copy()


def _rasterize_gt_flow_ego(
    sem_ego: np.ndarray,       # (200, 200, 16) uint8
    gt_boxes_lidar: np.ndarray,# (N, 7) [x, y, z, dx, dy, dz, yaw] in lidar frame
    gt_vel_lidar: np.ndarray,  # (N, 2) [vx, vy] in lidar frame (may contain NaN)
    T_ego_lidar: np.ndarray,   # (4, 4)
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize 3D ego-frame velocity field (200, 200, 16, 3) & flow_valid mask from nuScenes boxes."""
    vel_grid = np.zeros(NUSC_GRID_SHAPE + (3,), dtype=np.float32)
    fg_mask = np.isin(sem_ego, NUSC_FG_CLASSES)
    occ_mask = sem_ego != NUSC_FREE_CLASS
    # Static background voxels have exact 0 velocity; FG voxels start invalid until matched to a valid box
    flow_valid = occ_mask & (~fg_mask)

    if len(gt_boxes_lidar) == 0 or not fg_mask.any():
        return vel_grid, flow_valid

    R_l2e = T_ego_lidar[:3, :3].astype(np.float32)
    t_l2e = T_ego_lidar[:3, 3].astype(np.float32)
    yaw_l2e = float(np.arctan2(R_l2e[1, 0], R_l2e[0, 0]))

    # Active foreground voxel coordinates in ego meters
    fx, fy, fz = np.nonzero(fg_mask)
    fpts = np.stack([
        NUSC_GRID_MIN_M[0] + (fx + 0.5) * NUSC_VOXEL_M,
        NUSC_GRID_MIN_M[1] + (fy + 0.5) * NUSC_VOXEL_M,
        NUSC_GRID_MIN_M[2] + (fz + 0.5) * NUSC_VOXEL_M,
    ], axis=1).astype(np.float32)

    valid_b = np.isfinite(gt_vel_lidar).all(axis=1)
    boxes = gt_boxes_lidar[valid_b].astype(np.float32)
    vels = gt_vel_lidar[valid_b].astype(np.float32)
    if len(boxes) == 0:
        return vel_grid, flow_valid

    # Transform box centers, headings, and velocities to ego frame
    centers_e = boxes[:, :3] @ R_l2e.T + t_l2e
    v3_l = np.concatenate([vels, np.zeros((len(vels), 1), dtype=np.float32)], axis=1)
    v3_e = v3_l @ R_l2e.T
    yaws_e = boxes[:, 6] + yaw_l2e
    half_ext = boxes[:, 3:6] * 0.5 + 0.25  # +0.25 m voxelization tolerance

    for bi in range(len(boxes)):
        c = centers_e[bi]
        he = half_ext[bi]
        rad = float(np.sqrt(he[0] ** 2 + he[1] ** 2))
        # Fast AABB prefilter
        cand = (
            (np.abs(fpts[:, 0] - c[0]) <= rad)
            & (np.abs(fpts[:, 1] - c[1]) <= rad)
            & (np.abs(fpts[:, 2] - c[2]) <= he[2])
        )
        if not cand.any():
            continue
        dp = fpts[cand] - c
        cy, sy = float(np.cos(-yaws_e[bi])), float(np.sin(-yaws_e[bi]))
        lx = dp[:, 0] * cy - dp[:, 1] * sy
        ly = dp[:, 0] * sy + dp[:, 1] * cy
        inside = (np.abs(lx) <= he[0]) & (np.abs(ly) <= he[1])
        if not inside.any():
            continue
        idx_hit = np.nonzero(cand)[0][inside]
        vel_grid[fx[idx_hit], fy[idx_hit], fz[idx_hit]] = v3_e[bi]
        flow_valid[fx[idx_hit], fy[idx_hit], fz[idx_hit]] = True

    return vel_grid, flow_valid


class Occ3DNuScenes4DDataset(Dataset):
    """Streaming 4D Multimodal Dataset over official Occ3D-nuScenes (700 Train / 150 Val scenes)."""

    def __init__(
        self,
        split: str = "train",
        num_history: int = 3,
        num_future: int = 4,
        nusc_root: str | Path = NUSC_ROOT,
        radar_index_pkl: str | Path = RADAR_INDEX_PKL,
        augment: bool = False,
        rear_occlusion_eval: bool = False,
    ) -> None:
        assert split in ("train", "val")
        self.split = split
        self.num_history = num_history
        self.num_future = num_future
        self.nusc_root = Path(nusc_root)
        self.augment = augment and (split == "train")
        self.rear_occlusion_eval = rear_occlusion_eval

        pkl_name = f"bevdetv2-nuscenes_infos_{split}.pkl"
        with open(self.nusc_root / pkl_name, "rb") as f:
            infos = pickle.load(f)["infos"]

        with open(radar_index_pkl, "rb") as f:
            self.radar_by_sample = pickle.load(f)

        # Group frames strictly by scene_name in ascending timestamp order
        by_scene: dict[str, list[dict[str, Any]]] = {}
        for info in infos:
            by_scene.setdefault(info["scene_name"], []).append(info)
        for sname in by_scene:
            by_scene[sname].sort(key=lambda x: x["timestamp"])

        self.by_scene = by_scene
        self.samples: list[tuple[str, int]] = []
        for sname in sorted(by_scene.keys()):
            n = len(by_scene[sname])
            start = num_history
            end = n - num_future
            for pos in range(start, end):
                self.samples.append((sname, pos))

    def __len__(self) -> int:
        return len(self.samples)

    def _load_frame_sensors(
        self,
        info: dict[str, Any],
        mask_rear_sector: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (rgb(6,3,H,W), P_img_ego(6,3,4), lidar_ego(N,5), radar_ego(M,6), radar_pos_ego(5,3), T_w_ego(4,4))."""
        T_w_ego = _make_T(info["ego2global_rotation"], info["ego2global_translation"])
        T_ego_lidar = _make_T(info["lidar2ego_rotation"], info["lidar2ego_translation"])

        # 1. 6 Cameras
        rgbs = np.zeros((6, 3, IMG_H, IMG_W), dtype=np.float32)
        Ps = np.zeros((6, 3, 4), dtype=np.float32)
        sx = IMG_W / ORIG_W
        sy = IMG_H / ORIG_H

        for ci, cname in enumerate(NUSC_CAM_ORDER):
            cam = info["cams"][cname]
            T_ego_cam = _make_T(cam["sensor2ego_rotation"], cam["sensor2ego_translation"])
            T_cam_ego = np.linalg.inv(T_ego_cam)
            K = np.asarray(cam["cam_intrinsic"], dtype=np.float64).copy()
            K[0, :] *= sx
            K[1, :] *= sy
            P = (K @ T_cam_ego[:3, :]).astype(np.float32)

            if mask_rear_sector and ci in REAR_CAM_INDICES:
                # Zero out rear cameras & push projection out of bounds so cam_cov=0 in rear sector!
                Ps[ci] = np.array([[0, 0, 0, -1e4], [0, 0, 0, -1e4], [0, 0, 0, -1.0]], dtype=np.float32)
                continue

            img_p = _resolve_nusc_path(cam["data_path"], self.nusc_root)
            with Image.open(img_p) as im:
                im_r = im.resize((IMG_W, IMG_H), Image.BILINEAR)
                arr = np.asarray(im_r, dtype=np.float32) / 255.0
            rgbs[ci] = (arr.transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD
            Ps[ci] = P

        # 2. LIDAR_TOP transformed to ego frame
        lp = _resolve_nusc_path(info["lidar_path"], self.nusc_root)
        raw_l = np.fromfile(lp, dtype=np.float32).reshape(-1, 5)
        R_l2e = T_ego_lidar[:3, :3].astype(np.float32)
        t_l2e = T_ego_lidar[:3, 3].astype(np.float32)
        xyz_e = raw_l[:, :3] @ R_l2e.T + t_l2e
        inten = np.clip(raw_l[:, 3:4] / 255.0, 0.0, 1.0)
        sid_l = np.zeros((len(xyz_e), 1), dtype=np.float32)
        lid_e = np.concatenate([xyz_e, inten, sid_l], axis=1)

        if mask_rear_sector and len(lid_e) > 0:
            in_rear = (lid_e[:, 0] < -1.0) & (np.abs(lid_e[:, 1]) <= 0.7 * (-lid_e[:, 0]) + 2.0)
            lid_e = lid_e[~in_rear]
        if self.augment and len(lid_e) > 100:
            keep = np.random.rand(len(lid_e)) > 0.05
            lid_e = lid_e[keep]
            lid_e[:, :3] += np.random.normal(0.0, 0.02, size=(len(lid_e), 3)).astype(np.float32)

        # 3. 5 Radars transformed to ego frame with ego-compensated Doppler vr_dyn
        radar_pos = np.zeros((5, 3), dtype=np.float32)
        r_parts = []
        for sid, rel_p, R_r2e, t_r2e in self.radar_by_sample.get(info["token"], []):
            radar_pos[sid] = t_r2e
            pc = RadarPointCloud.from_file(str(self.nusc_root / rel_p)).points
            if pc.shape[1] == 0:
                continue
            r_xyz = pc[:3].T.astype(np.float32) @ R_r2e.T + t_r2e
            v_raw_e = np.stack([pc[6], pc[7], np.zeros_like(pc[6])], axis=1).astype(np.float32) @ R_r2e.T
            v_cmp_e = np.stack([pc[8], pc[9], np.zeros_like(pc[8])], axis=1).astype(np.float32) @ R_r2e.T
            ray = r_xyz - t_r2e[None, :]
            u_ray = ray / np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-4)
            vr_raw = np.sum(v_raw_e * u_ray, axis=1, keepdims=True)
            vr_dyn = np.sum(v_cmp_e * u_ray, axis=1, keepdims=True)
            sid_col = np.full((len(r_xyz), 1), float(sid), dtype=np.float32)
            r_parts.append(np.concatenate([r_xyz, vr_raw, vr_dyn, sid_col], axis=1))
        rad_e = np.concatenate(r_parts, axis=0) if r_parts else np.zeros((0, 6), dtype=np.float32)
        if mask_rear_sector and len(rad_e) > 0:
            in_rear_r = (rad_e[:, 0] < -1.0) & (np.abs(rad_e[:, 1]) <= 0.7 * (-rad_e[:, 0]) + 2.0)
            rad_e = rad_e[~in_rear_r]

        return rgbs, Ps, lid_e, rad_e, radar_pos, T_w_ego

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sname, pos = self.samples[idx]
        slist = self.by_scene[sname]
        cur_info = slist[pos]

        T_w_cur = _make_T(cur_info["ego2global_rotation"], cur_info["ego2global_translation"])
        T_cur_w = np.linalg.inv(T_w_cur)
        T_ego_lidar = _make_T(cur_info["lidar2ego_rotation"], cur_info["lidar2ego_translation"])

        # Historical + current frames [t-K .. t]
        seq_rgb, seq_P, seq_lid, seq_rad, seq_rpos, seq_T_cur_k = [], [], [], [], [], []
        T_w_seq = []
        ts_seq = []
        for k in range(pos - self.num_history, pos + 1):
            is_cur = (k == pos)
            inf_k = slist[k]
            rgbs, Ps, lid_e, rad_e, rpos, T_w_k = self._load_frame_sensors(
                inf_k, mask_rear_sector=(self.rear_occlusion_eval and is_cur)
            )
            seq_rgb.append(rgbs)
            seq_P.append(Ps)
            seq_lid.append(torch.from_numpy(lid_e))
            seq_rad.append(torch.from_numpy(rad_e))
            seq_rpos.append(rpos)
            seq_T_cur_k.append((T_cur_w @ T_w_k).astype(np.float32))
            T_w_seq.append(T_w_k)
            ts_seq.append(float(inf_k["timestamp"]) * 1e-6)

        # Ego kinematics [vx, vy, vz, yaw_rate, 0, 0, 0] (7-d, matching ArtMem4D kin_dim=7)
        ego_kin = np.zeros(7, dtype=np.float32)
        if len(T_w_seq) >= 2:
            dt = max(ts_seq[-1] - ts_seq[-2], 0.1)
            T_prev_cur = np.linalg.inv(T_w_seq[-2]) @ T_w_seq[-1]
            ego_kin[0:3] = (T_prev_cur[:3, 3] / dt).astype(np.float32)
            ego_kin[3] = float(np.arctan2(T_prev_cur[1, 0], T_prev_cur[0, 0]) / dt)

        # Current Occ3D GT + camera mask + 3D velocity field
        occ_cur = np.load(_resolve_nusc_path(cur_info["occ_path"], self.nusc_root) / "labels.npz")
        gt_sem = occ_cur["semantics"].astype(np.uint8)
        mask_cam = occ_cur["mask_camera"].astype(bool)
        gt_flow, flow_valid = _rasterize_gt_flow_ego(
            gt_sem, cur_info["gt_boxes"], cur_info["gt_velocity"], T_ego_lidar
        )

        # Future frames [t+1 .. t+H]
        fut_sems, fut_masks, fut_Ts = [], [], []
        for h in range(1, self.num_future + 1):
            inf_h = slist[pos + h]
            T_w_h = _make_T(inf_h["ego2global_rotation"], inf_h["ego2global_translation"])
            T_h_cur = (np.linalg.inv(T_w_h) @ T_w_cur).astype(np.float32)
            occ_h = np.load(_resolve_nusc_path(inf_h["occ_path"], self.nusc_root) / "labels.npz")
            fut_sems.append(occ_h["semantics"].astype(np.uint8))
            fut_masks.append(occ_h["mask_camera"].astype(bool))
            fut_Ts.append(T_h_cur)

        return {
            "scene_name": sname,
            "sample_pos": pos,
            "token": cur_info["token"],
            "seq_rgb": torch.from_numpy(np.stack(seq_rgb, axis=0)),            # (T, 6, 3, 256, 512)
            "seq_P_img_ego": torch.from_numpy(np.stack(seq_P, axis=0)),        # (T, 6, 3, 4)
            "seq_lidar": seq_lid,                                              # list[T] of (N, 5)
            "seq_radar": seq_rad,                                              # list[T] of (M, 6)
            "seq_radar_sensor_pos_ego": torch.from_numpy(np.stack(seq_rpos, axis=0)),  # (T, 5, 3)
            "seq_T_cur_from_k": torch.from_numpy(np.stack(seq_T_cur_k, axis=0)),       # (T, 4, 4)
            "ego_kin": torch.from_numpy(ego_kin),                              # (7,)
            "gt_sem": torch.from_numpy(gt_sem),                                # (200, 200, 16) uint8
            "mask_camera": torch.from_numpy(mask_cam),                         # (200, 200, 16) bool
            "gt_flow_vel": torch.from_numpy(gt_flow),                          # (200, 200, 16, 3)
            "flow_valid": torch.from_numpy(flow_valid),                        # (200, 200, 16) bool
            "future_gt_sem": torch.from_numpy(np.stack(fut_sems, axis=0)),     # (H, 200, 200, 16) uint8
            "future_mask_camera": torch.from_numpy(np.stack(fut_masks, axis=0)),       # (H, 200, 200, 16) bool
            "future_T_h_from_cur": torch.from_numpy(np.stack(fut_Ts, axis=0)),         # (H, 4, 4)
        }


def nusc_4d_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in batch[0].keys():
        if k in ("seq_lidar", "seq_radar"):
            out[k] = [b[k] for b in batch]
        elif isinstance(batch[0][k], torch.Tensor):
            out[k] = torch.stack([b[k] for b in batch], dim=0)
        else:
            out[k] = [b[k] for b in batch]
    return out
