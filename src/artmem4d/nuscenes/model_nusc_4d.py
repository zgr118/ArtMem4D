"""Phase 3 External Generalization Models on Occ3D-nuScenes: Naive Warp-4D vs. ArtMem4D-Gen.

Reuses ArtMem4D's exact ResNet-34 FPN, Sparse 3D LiDAR/Radar encoders, CrossModalGatedFusion3D,
visibility-gated 4D static memory (generalized TSM-Bank), ego-compensated 5-Radar R-DFlow,
and flow-advected motion-decoupled 4D forecaster on Occ3D-nuScenes' (200, 200, 16) ego grid.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import spconv.pytorch as spconv

from artmem4d.models.common import (
    CrossModalGatedFusion3D,
    DenseResBlock3D,
    ResNet34FPN,
    SparseResBlock,
    safe_trilinear_upsample,
)
from artmem4d.nuscenes.dataset_nusc_4d import (
    IMG_H,
    IMG_W,
    NUSC_GRID_MAX_M,
    NUSC_GRID_MIN_M,
    NUSC_GRID_SHAPE,
    NUSC_NUM_CLASSES,
    NUSC_VOXEL_M,
)

_NUSC_GRID_CACHE: dict[tuple[tuple[int, int, int], str], torch.Tensor] = {}


def _get_nusc_grid_pts_h(shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    key = (shape, str(device))
    if key not in _NUSC_GRID_CACHE:
        nx, ny, nz = shape
        gmin, gmax = NUSC_GRID_MIN_M, NUSC_GRID_MAX_M
        xs = torch.linspace(gmin[0] + (gmax[0] - gmin[0]) / (2 * nx), gmax[0] - (gmax[0] - gmin[0]) / (2 * nx), nx, device=device)
        ys = torch.linspace(gmin[1] + (gmax[1] - gmin[1]) / (2 * ny), gmax[1] - (gmax[1] - gmin[1]) / (2 * ny), ny, device=device)
        zs = torch.linspace(gmin[2] + (gmax[2] - gmin[2]) / (2 * nz), gmax[2] - (gmax[2] - gmin[2]) / (2 * nz), nz, device=device)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        _NUSC_GRID_CACHE[key] = torch.stack([gx, gy, gz, torch.ones_like(gx)], dim=-1).reshape(-1, 4)
    return _NUSC_GRID_CACHE[key]


def _norm_nusc_grid(pts: torch.Tensor) -> torch.Tensor:
    gmin, gmax = NUSC_GRID_MIN_M, NUSC_GRID_MAX_M
    xn = 2.0 * (pts[..., 0] - gmin[0]) / (gmax[0] - gmin[0]) - 1.0
    yn = 2.0 * (pts[..., 1] - gmin[1]) / (gmax[1] - gmin[1]) - 1.0
    zn = 2.0 * (pts[..., 2] - gmin[2]) / (gmax[2] - gmin[2]) - 1.0
    return torch.stack([zn, yn, xn], dim=-1)


def warp_nusc_3d(src_vol: torch.Tensor, T_dst_src: torch.Tensor) -> torch.Tensor:
    B, C, nx, ny, nz = src_vol.shape
    pts_dst = _get_nusc_grid_pts_h((nx, ny, nz), src_vol.device)
    with torch.cuda.amp.autocast(enabled=False):
        T_src_dst = torch.linalg.inv(T_dst_src.float())
        pts_src = torch.einsum("bij,nj->bni", T_src_dst[:, :3, :], pts_dst).reshape(B, nx, ny, nz, 3)
        grid = _norm_nusc_grid(pts_src)
    return F.grid_sample(src_vol, grid.to(src_vol.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)


def warp_nusc_flow_3d(src_vol: torch.Tensor, disp_m: torch.Tensor) -> torch.Tensor:
    B, C, nx, ny, nz = src_vol.shape
    pts_dst = _get_nusc_grid_pts_h((nx, ny, nz), src_vol.device)[:, :3].reshape(1, nx, ny, nz, 3)
    with torch.cuda.amp.autocast(enabled=False):
        pts_src = pts_dst + disp_m.permute(0, 2, 3, 4, 1).float()
        grid = _norm_nusc_grid(pts_src)
    return F.grid_sample(src_vol, grid.to(src_vol.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)


def warp_nusc_se3_flow_3d(src_vol: torch.Tensor, T_dst_src: torch.Tensor, disp_src_m: torch.Tensor) -> torch.Tensor:
    B, C, nx, ny, nz = src_vol.shape
    pts_dst = _get_nusc_grid_pts_h((nx, ny, nz), src_vol.device)
    with torch.cuda.amp.autocast(enabled=False):
        T_src_dst = torch.linalg.inv(T_dst_src.float())
        pts_prev = torch.einsum("bij,nj->bni", T_src_dst[:, :3, :], pts_dst).reshape(B, nx, ny, nz, 3)
        pts_src = pts_prev + disp_src_m.permute(0, 2, 3, 4, 1).float()
        grid = _norm_nusc_grid(pts_src)
    return F.grid_sample(src_vol, grid.to(src_vol.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)


def voxelize_nusc_points(
    point_list: list[torch.Tensor],
    device: torch.device,
    is_radar: bool = False,
    use_radar_dyn: bool = False,
    radar_sensor_pos_batch: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    nx, ny, nz = NUSC_GRID_SHAPE
    gmin = torch.tensor(NUSC_GRID_MIN_M, device=device, dtype=torch.float32)
    num_sids = 5 if is_radar else 1
    feat_dim = (16 if use_radar_dyn else 10) if is_radar else 7
    all_coords, all_feats = [], []

    for b, pts_cpu in enumerate(point_list):
        if len(pts_cpu) == 0:
            continue
        pts = pts_cpu.to(device, non_blocking=True).float()
        xyz = pts[:, :3]
        ix = torch.floor((xyz[:, 0] - gmin[0]) / NUSC_VOXEL_M).long()
        iy = torch.floor((xyz[:, 1] - gmin[1]) / NUSC_VOXEL_M).long()
        iz = torch.floor((xyz[:, 2] - gmin[2]) / NUSC_VOXEL_M).long()
        m = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        if not m.any():
            continue
        xyz, ix, iy, iz, pts_m = xyz[m], ix[m], iy[m], iz[m], pts[m]
        key = ix * (ny * nz) + iy * nz + iz
        uniq_keys, inv = torch.unique(key, return_inverse=True)
        M = uniq_keys.shape[0]
        counts = torch.bincount(inv, minlength=M).float().clamp_min(1.0).unsqueeze(1)

        if is_radar:
            vr_raw = pts_m[:, 3:4]
            vr_dyn = pts_m[:, 4:5]
            sid = pts_m[:, 5].long().clamp(0, num_sids - 1)
            sid_oh = F.one_hot(sid, num_classes=num_sids).float()
            if use_radar_dyn:
                if radar_sensor_pos_batch is not None:
                    orig = radar_sensor_pos_batch[b].to(device, dtype=torch.float32)[sid]
                    ray = xyz - orig
                    u_ray = ray / torch.linalg.norm(ray, dim=1, keepdim=True).clamp_min(1e-4)
                else:
                    u_ray = xyz / torch.linalg.norm(xyz, dim=1, keepdim=True).clamp_min(1e-4)
                v_ray = vr_dyn * u_ray
                p_feat = torch.cat([xyz, vr_raw, vr_dyn, vr_dyn.abs(), v_ray, sid_oh], dim=1)  # 14 ch
            else:
                p_feat = torch.cat([xyz, vr_raw, sid_oh], dim=1)  # 9 ch
        else:
            inten = pts_m[:, 3:4]
            sid_oh = torch.ones((len(xyz), 1), device=device, dtype=torch.float32)
            p_feat = torch.cat([xyz, inten, sid_oh], dim=1)  # 5 ch

        sum_f = torch.zeros((M, p_feat.shape[1]), device=device, dtype=torch.float32)
        sum_f.index_add_(0, inv, p_feat)
        mean_f = sum_f / counts
        vox_x = uniq_keys // (ny * nz)
        rem = uniq_keys % (ny * nz)
        vox_y = rem // nz
        vox_z = rem % nz
        cx = gmin[0] + (vox_x.float() + 0.5) * NUSC_VOXEL_M
        cy = gmin[1] + (vox_y.float() + 0.5) * NUSC_VOXEL_M
        cz = gmin[2] + (vox_z.float() + 0.5) * NUSC_VOXEL_M
        offset = mean_f[:, :3] - torch.stack([cx, cy, cz], dim=1)
        log_cnt = torch.log1p(counts)

        if is_radar and use_radar_dyn:
            vf = torch.cat([offset, mean_f[:, 2:3] / 5.0, mean_f[:, 3:9], log_cnt, mean_f[:, 9:]], dim=1)  # 16
        elif is_radar:
            vf = torch.cat([offset, mean_f[:, 2:3] / 5.0, mean_f[:, 3:4], log_cnt, mean_f[:, 4:]], dim=1)  # 11 -> trim/pad
            vf = vf[:, :10]
        else:
            vf = torch.cat([offset, mean_f[:, 2:3] / 5.0, mean_f[:, 3:4], log_cnt, mean_f[:, 4:]], dim=1)  # 7

        coords = torch.stack([torch.full_like(vox_x, b), vox_x, vox_y, vox_z], dim=1).int()
        all_coords.append(coords)
        all_feats.append(vf)

    if not all_coords:
        return torch.zeros((1, 4), device=device, dtype=torch.int32), torch.zeros((1, feat_dim), device=device, dtype=torch.float32)
    return torch.cat(all_coords, dim=0), torch.cat(all_feats, dim=0)


class NuScMultiViewLifter(nn.Module):
    def __init__(self, vol_shape: tuple[int, int, int] = (100, 100, 8)) -> None:
        super().__init__()
        self.vol_shape = vol_shape
        nx, ny, nz = vol_shape
        gmin, gmax = NUSC_GRID_MIN_M, NUSC_GRID_MAX_M
        xs = torch.linspace(gmin[0] + (gmax[0] - gmin[0]) / (2 * nx), gmax[0] - (gmax[0] - gmin[0]) / (2 * nx), nx)
        ys = torch.linspace(gmin[1] + (gmax[1] - gmin[1]) / (2 * ny), gmax[1] - (gmax[1] - gmin[1]) / (2 * ny), ny)
        zs = torch.linspace(gmin[2] + (gmax[2] - gmin[2]) / (2 * nz), gmax[2] - (gmax[2] - gmin[2]) / (2 * nz), nz)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        pts = torch.stack([gx, gy, gz, torch.ones_like(gx)], dim=-1).reshape(-1, 4)
        self.register_buffer("pts_h", pts, persistent=False)

    def forward(self, img_feats: torch.Tensor, img_confs: torch.Tensor, P_img_ego: torch.Tensor) -> torch.Tensor:
        B, V, C, Hf, Wf = img_feats.shape
        nx, ny, nz = self.vol_shape
        N_vox = self.pts_h.shape[0]
        with torch.cuda.amp.autocast(enabled=False):
            pts = self.pts_h.to(dtype=torch.float32)
            proj = torch.einsum("bvij,nj->bvni", P_img_ego.float(), pts)
            z = proj[..., 2]
            valid = z > 0.3
            u = proj[..., 0] / z.clamp(min=0.3)
            v = proj[..., 1] / z.clamp(min=0.3)
            valid = valid & (u >= 0.0) & (u <= IMG_W - 1.0) & (v >= 0.0) & (v <= IMG_H - 1.0)
            un = (2.0 * (u / (IMG_W - 1.0)) - 1.0).clamp(-2.0, 2.0)
            vn = (2.0 * (v / (IMG_H - 1.0)) - 1.0).clamp(-2.0, 2.0)
            grid = torch.stack([un, vn], dim=-1).view(B * V, N_vox, 1, 2)

        sampled_f = F.grid_sample(img_feats.reshape(B * V, C, Hf, Wf), grid.to(img_feats.dtype), mode="bilinear", padding_mode="zeros", align_corners=True).squeeze(-1).view(B, V, C, N_vox)
        sampled_c = F.grid_sample(img_confs.reshape(B * V, 1, Hf, Wf), grid.to(img_confs.dtype), mode="bilinear", padding_mode="zeros", align_corners=True).squeeze(-1).view(B, V, 1, N_vox)
        w = sampled_c * valid.unsqueeze(2).to(sampled_c.dtype)
        num = (sampled_f * w).sum(dim=1)
        den = w.sum(dim=1).clamp(min=1e-4)
        return (num / den).view(B, C, nx, ny, nz)


class NuScFrameEncoder(nn.Module):
    def __init__(self, base_ch: int = 32, cam_ch: int = 64, use_radar_dyn: bool = False, pretrained: bool = True) -> None:
        super().__init__()
        self.half_shape = (100, 100, 8)
        self.use_radar_dyn = use_radar_dyn
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

        self.img_enc = ResNet34FPN(out_ch=cam_ch, pretrained=pretrained)
        self.lifter = NuScMultiViewLifter(vol_shape=self.half_shape)

        self.l_stem = spconv.SparseSequential(
            spconv.SubMConv3d(7, c1, 3, padding=1, bias=False, indice_key="nu_subm1"),
            nn.BatchNorm1d(c1), nn.ReLU(inplace=True),
        )
        self.l_enc1 = SparseResBlock(c1, "nu_subm1")
        self.l_down2 = spconv.SparseSequential(
            spconv.SparseConv3d(c1, c2, 3, stride=2, padding=1, bias=False, indice_key="nu_sp2"),
            nn.BatchNorm1d(c2), nn.ReLU(inplace=True),
        )
        self.l_enc2 = SparseResBlock(c2, "nu_subm2")
        self.l_down3 = spconv.SparseSequential(
            spconv.SparseConv3d(c2, c3, 3, stride=2, padding=1, bias=False, indice_key="nu_sp3"),
            nn.BatchNorm1d(c3), nn.ReLU(inplace=True),
        )
        self.l_enc3 = SparseResBlock(c3, "nu_subm3")

        rad_in_ch = 16 if use_radar_dyn else 10
        self.r_stem = spconv.SparseSequential(
            spconv.SubMConv3d(rad_in_ch, 24, 3, padding=1, bias=False, indice_key="nur_subm1"),
            nn.BatchNorm1d(24), nn.ReLU(inplace=True),
            spconv.SparseConv3d(24, 32, 3, stride=2, padding=1, bias=False, indice_key="nur_sp2"),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True),
        )
        self.fuse = CrossModalGatedFusion3D(cam_ch + c2 + 32, c2)

    def forward(
        self,
        rgb: torch.Tensor,
        P_img_ego: torch.Tensor,
        lidar_list: list[torch.Tensor],
        radar_list: list[torch.Tensor],
        radar_sensor_pos: torch.Tensor | None = None,
        need_skips: bool = False,
        detach_img: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        device = rgb.device
        B, V, C, H, W = rgb.shape
        rgb_flat = rgb.reshape(B * V, C, H, W)
        if detach_img and self.training:
            with torch.no_grad():
                f2d, c2d = self.img_enc(rgb_flat)
        else:
            f2d, c2d = self.img_enc(rgb_flat)
        _, Cf, Hf, Wf = f2d.shape
        cam_vol = self.lifter(f2d.reshape(B, V, Cf, Hf, Wf), c2d.reshape(B, V, 1, Hf, Wf), P_img_ego)
        cam_cov = (cam_vol.detach().abs().sum(dim=1, keepdim=True) > 1e-5).float()

        lc, lf = voxelize_nusc_points(lidar_list, device, is_radar=False)
        ls1 = self.l_enc1(self.l_stem(spconv.SparseConvTensor(lf, lc, list(NUSC_GRID_SHAPE), B)))
        ls2 = self.l_enc2(self.l_down2(ls1))
        d2 = ls2.dense()
        if d2.shape[2:] != self.half_shape:
            d2 = safe_trilinear_upsample(d2, self.half_shape)
        lid_hit = (d2.detach().abs().sum(dim=1, keepdim=True) > 1e-5).float()

        d1, d3 = None, None
        if need_skips:
            d1 = ls1.dense()
            d3 = self.l_enc3(self.l_down3(ls2)).dense()

        rc, rf = voxelize_nusc_points(
            radar_list, device, is_radar=True, use_radar_dyn=self.use_radar_dyn, radar_sensor_pos_batch=radar_sensor_pos
        )
        rd = self.r_stem(spconv.SparseConvTensor(rf, rc, list(NUSC_GRID_SHAPE), B)).dense()
        if rd.shape[2:] != self.half_shape:
            rd = safe_trilinear_upsample(rd, self.half_shape)

        mid = self.fuse(torch.cat([cam_vol, d2, rd], dim=1))
        obs_vis = torch.cat([lid_hit, cam_cov], dim=1)
        return mid, d1, d3, obs_vis, rd


class VisGatedStaticMemory3D(nn.Module):
    """Generalized TSM-Bank (trailer_mask=0 on rigid passenger cars): visibility-gated 4D static memory."""

    def __init__(self, feat_ch: int = 64, decay: float = 0.92) -> None:
        super().__init__()
        self.feat_ch = feat_ch
        self.decay = decay
        self.write_gate = nn.Sequential(
            nn.Conv3d(feat_ch + 2, 32, 3, padding=1, bias=False), nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.Conv3d(32, 1, 1),
        )
        self.write_proj = nn.Sequential(
            nn.Conv3d(feat_ch, feat_ch, 1, bias=False), nn.BatchNorm3d(feat_ch), nn.ReLU(inplace=True),
        )
        self.read_gate = nn.Sequential(
            nn.Conv3d(feat_ch * 2 + 3, 32, 3, padding=1, bias=False), nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.Conv3d(32, feat_ch, 1), nn.Sigmoid(),
        )
        self.read_proj = nn.Sequential(
            nn.Conv3d(feat_ch, feat_ch, 3, padding=1, bias=False), nn.BatchNorm3d(feat_ch), nn.ReLU(inplace=True),
            nn.Conv3d(feat_ch, feat_ch, 1, bias=False), nn.BatchNorm3d(feat_ch),
        )
        nn.init.constant_(self.read_proj[-1].weight, 0.25)

    def write_step(self, f_k: torch.Tensor, obs_vis_k: torch.Tensor, mem_state: torch.Tensor | None, mem_conf: torch.Tensor | None, T_k_from_prev: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        # Only write where sensors actually observed the voxel (LiDAR hit or camera frustum)
        any_obs = (obs_vis_k[:, 0:1] + obs_vis_k[:, 1:2]).clamp(0.0, 1.0)
        w_k = any_obs * torch.sigmoid(self.write_gate(torch.cat([f_k, obs_vis_k], dim=1)))
        f_w = self.write_proj(f_k)
        if mem_state is None or mem_conf is None or T_k_from_prev is None:
            return f_w * w_k, w_k
        pack = warp_nusc_3d(torch.cat([mem_state, mem_conf], dim=1), T_k_from_prev)
        S_w = pack[:, : self.feat_ch]
        C_w = pack[:, self.feat_ch :] * self.decay
        with torch.cuda.amp.autocast(enabled=False):
            w_f = w_k.float()
            c_f = C_w.float()
            alpha = (w_f / (c_f + w_f + 1e-3)).clamp(0.0, 1.0)
            S_new = ((1.0 - alpha) * S_w.float() + alpha * f_w.float()).to(f_k.dtype)
            C_new = (c_f + w_f * (1.0 - c_f)).clamp(0.0, 1.0).to(f_k.dtype)
        return S_new, C_new

    def read_current(self, f_cur: torch.Tensor, obs_vis_cur: torch.Tensor, mem_state: torch.Tensor, mem_conf: torch.Tensor, T_cur_from_prev: torch.Tensor) -> torch.Tensor:
        pack = warp_nusc_3d(torch.cat([mem_state, mem_conf], dim=1), T_cur_from_prev)
        S_t = pack[:, : self.feat_ch]
        C_t = pack[:, self.feat_ch :] * self.decay
        gate = self.read_gate(torch.cat([f_cur, S_t, C_t, obs_vis_cur], dim=1)) * C_t
        return f_cur + self.read_proj(gate * S_t)


class NuScRDFlowModule(nn.Module):
    """5-Radar Ego-Compensated Doppler Dynamic Voxel Flow & Motion-Decoupled Alignment for nuScenes."""

    def __init__(self, feat_ch: int = 64, dec_ch: int = 32, rad_ch: int = 32, kin_dim: int = 7) -> None:
        super().__init__()
        self.kin_proj = nn.Sequential(nn.Linear(kin_dim, 16), nn.ReLU(inplace=True), nn.Linear(16, 16))
        self.motion_enc = nn.Sequential(DenseResBlock3D(feat_ch * 2 + rad_ch + 16, feat_ch), DenseResBlock3D(feat_ch, feat_ch))
        self.dyn_head_mid = nn.Conv3d(feat_ch, 1, 1)
        self.vel_head_mid = nn.Conv3d(feat_ch, 3, 1)
        nn.init.constant_(self.dyn_head_mid.bias, -2.0)
        self.dyn_fuse = DenseResBlock3D(feat_ch * 2 + rad_ch, feat_ch)

        self.mot_compress = nn.Sequential(nn.Conv3d(feat_ch, 16, 1, bias=False), nn.BatchNorm3d(16), nn.ReLU(inplace=True))
        self.full_refine = nn.Sequential(
            nn.Conv3d(dec_ch + 16 + 4, 24, 3, padding=1, bias=False), nn.BatchNorm3d(24), nn.ReLU(inplace=True),
            nn.Conv3d(24, 24, 3, padding=1, bias=False), nn.BatchNorm3d(24), nn.ReLU(inplace=True),
        )
        self.dyn_head_04 = nn.Conv3d(24, 1, 1)
        self.vel_delta_04 = nn.Conv3d(25, 3, 1)
        nn.init.constant_(self.dyn_head_04.bias, -2.0)

    def align_and_blend(self, f_cur: torch.Tensor, f_prev_w: torch.Tensor, f_static: torch.Tensor, rad_cur: torch.Tensor, ego_kin: torch.Tensor):
        B, _, nx, ny, nz = f_cur.shape
        kin_emb = self.kin_proj(ego_kin.float()).view(B, 16, 1, 1, 1).expand(B, 16, nx, ny, nz)
        mot_feat = self.motion_enc(torch.cat([f_cur, f_cur - f_prev_w, rad_cur, kin_emb.to(f_cur.dtype)], dim=1))
        dyn_logits_mid = self.dyn_head_mid(mot_feat)
        p_dyn_mid = torch.sigmoid(dyn_logits_mid)
        vel_mid = self.vel_head_mid(mot_feat)
        disp_bwd = (-0.5 * p_dyn_mid.detach() * vel_mid).clamp(-12.0, 12.0)
        f_prev_dyn = warp_nusc_flow_3d(f_prev_w, disp_bwd)
        f_dyn = self.dyn_fuse(torch.cat([f_cur, f_prev_dyn, rad_cur], dim=1))
        fused = (1.0 - p_dyn_mid) * f_static + p_dyn_mid * f_dyn
        return fused, mot_feat, dyn_logits_mid, p_dyn_mid, vel_mid

    def refine_full(self, m1: torch.Tensor, mot_feat: torch.Tensor, p_dyn_mid: torch.Tensor, vel_mid: torch.Tensor):
        mot_up = safe_trilinear_upsample(self.mot_compress(mot_feat), NUSC_GRID_SHAPE)
        vel_up = safe_trilinear_upsample(vel_mid, NUSC_GRID_SHAPE)
        pd_up = safe_trilinear_upsample(p_dyn_mid, NUSC_GRID_SHAPE)
        rf = self.full_refine(torch.cat([m1, mot_up, vel_up, pd_up], dim=1))
        dyn_logits_04 = self.dyn_head_04(rf)
        p_dyn_04 = torch.sigmoid(dyn_logits_04)
        flow_vel_04 = vel_up + self.vel_delta_04(torch.cat([rf, p_dyn_04], dim=1))
        return flow_vel_04, dyn_logits_04


class NuScForecaster(nn.Module):
    """Either generic ego-warped forecaster (N1) or flow-advected motion-decoupled forecaster (N2)."""

    def __init__(self, in_ch: int = 64, dec_ch: int = 32, use_flow_advect: bool = True, kin_dim: int = 7) -> None:
        super().__init__()
        self.use_flow_advect = use_flow_advect
        if use_flow_advect:
            self.kin_film = nn.Sequential(nn.Linear(kin_dim + 1, 64), nn.ReLU(inplace=True), nn.Linear(64, in_ch * 2))
            nn.init.zeros_(self.kin_film[-1].weight)
            nn.init.zeros_(self.kin_film[-1].bias)
            self.step_cell = DenseResBlock3D(in_ch + 4, in_ch)
            self.vel_step = nn.Conv3d(in_ch, 3, 1)
            nn.init.zeros_(self.vel_step.weight)
            nn.init.zeros_(self.vel_step.bias)
        else:
            self.step_cell = DenseResBlock3D(in_ch + 1, in_ch)

        self.to_dec = nn.Sequential(nn.Conv3d(in_ch, dec_ch, 3, padding=1, bias=False), nn.BatchNorm3d(dec_ch), nn.ReLU(inplace=True))
        self.head = nn.Conv3d(dec_ch, NUSC_NUM_CLASSES, 1)

    def forward(
        self,
        feat_cur: torch.Tensor,
        future_T_h_from_cur: torch.Tensor,
        vel_mid: torch.Tensor | None = None,
        p_dyn_mid: torch.Tensor | None = None,
        ego_kin: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        # Run 4-step recurrent rollout strictly in FP32 to prevent FP16 BN running_var drift/overflow
        with torch.cuda.amp.autocast(enabled=False):
            B, H = future_T_h_from_cur.shape[:2]
            device = feat_cur.device
            state = feat_cur.float()
            vel = vel_mid.detach().float().clamp(-30.0, 30.0) if vel_mid is not None else None
            pdyn = p_dyn_mid.detach().float().clamp(0.0, 1.0) if p_dyn_mid is not None else None
            T_prev_cur = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)
            preds = []

            for h in range(H):
                T_h_cur = future_T_h_from_cur[:, h].float()
                T_h_prev = torch.bmm(T_h_cur, torch.linalg.inv(T_prev_cur))
                R_h_prev = T_h_prev[:, :3, :3]

                if self.use_flow_advect and vel is not None and pdyn is not None:
                    disp_aux = (-0.5 * vel).clamp(-12.0, 12.0)
                    aux_w = warp_nusc_3d(warp_nusc_flow_3d(torch.cat([pdyn, vel], dim=1), disp_aux), T_h_prev)
                    pdyn_w = aux_w[:, 0:1].clamp(0.0, 1.0)
                    vel_prev_w = aux_w[:, 1:4].clamp(-30.0, 30.0)
                    vel_w = torch.einsum("bij,bjxyz->bixyz", R_h_prev, vel_prev_w)
                    disp_src = (-0.5 * pdyn_w * vel_prev_w).clamp(-12.0, 12.0)
                    warped = warp_nusc_se3_flow_3d(state, T_h_prev, disp_src)

                    hor_val = torch.full((B, 1), float(h + 1) / 4.0, device=device, dtype=torch.float32)
                    kin_c = ego_kin.float().clamp(-30.0, 30.0)
                    gb = self.kin_film(torch.cat([kin_c, hor_val], dim=1))
                    gamma, beta = gb.chunk(2, dim=1)
                    cond = warped * (1.0 + 0.5 * torch.tanh(gamma.view(B, -1, 1, 1, 1))) + beta.clamp(-5.0, 5.0).view(B, -1, 1, 1, 1)
                    state = self.step_cell(torch.cat([cond, vel_w, pdyn_w], dim=1))
                    vel = (vel_w + pdyn_w * self.vel_step(state)).clamp(-30.0, 30.0)
                    pdyn = pdyn_w
                else:
                    warped = warp_nusc_3d(state, T_h_prev)
                    h_ch = torch.full((B, 1) + warped.shape[2:], float(h + 1) / 4.0, device=device, dtype=torch.float32)
                    state = self.step_cell(torch.cat([warped, h_ch], dim=1))

                preds.append(self.head(self.to_dec(state)))
                T_prev_cur = T_h_cur
            return preds


class NuScArtMem4DNet(nn.Module):
    """Unified Phase 3 model: variant='naive_warp_4d' (N1) or 'artmem4d_gen' (N2)."""

    def __init__(
        self,
        variant: str = "artmem4d_gen",
        num_history: int = 3,
        base_ch: int = 32,
        cam_ch: int = 64,
        bptt_steps: int = 2,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        assert variant in ("naive_warp_4d", "artmem4d_gen")
        self.variant = variant
        self.is_artmem = (variant == "artmem4d_gen")
        self.num_history = num_history
        self.bptt_steps = bptt_steps
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.half_shape = (100, 100, 8)

        self.encoder = NuScFrameEncoder(base_ch=base_ch, cam_ch=cam_ch, use_radar_dyn=self.is_artmem, pretrained=pretrained)

        if self.is_artmem:
            self.vis_mem = VisGatedStaticMemory3D(feat_ch=c2, decay=0.92)
            self.rdflow = NuScRDFlowModule(feat_ch=c2, dec_ch=c1, rad_ch=32, kin_dim=7)
        else:
            self.naive_temp = nn.Sequential(
                DenseResBlock3D(c2 * (num_history + 1), c2),
                nn.Conv3d(c2, c2, 1, bias=False), nn.BatchNorm3d(c2),
            )
            nn.init.constant_(self.naive_temp[-1].weight, 0.05)
            self.generic_flow_head = nn.Sequential(
                nn.Conv3d(c1 + c2, c1, 3, padding=1, bias=False), nn.BatchNorm3d(c1), nn.ReLU(inplace=True),
                nn.Conv3d(c1, 3, 1),
            )

        self.down_bot = nn.Sequential(
            nn.Conv3d(c2, c3, 3, stride=2, padding=1, bias=False), nn.BatchNorm3d(c3), nn.ReLU(inplace=True),
            DenseResBlock3D(c3, c3),
        )
        self.dec_bot = DenseResBlock3D(c3 * 2, c3)
        self.dec_mid = DenseResBlock3D(c3 + c2, c2)
        self.dec_full = DenseResBlock3D(c2 + c1, c1)
        self.occ_head = nn.Conv3d(c1, NUSC_NUM_CLASSES, 1)
        self.forecaster = NuScForecaster(in_ch=c2, dec_ch=c1, use_flow_advect=self.is_artmem, kin_dim=7)

    @staticmethod
    def _slice_step(batch_seq: list[list[torch.Tensor]], t_idx: int) -> list[torch.Tensor]:
        return [s[t_idx] for s in batch_seq]

    def forward(self, batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
        seq_T_cur_k = batch["seq_T_cur_from_k"].to(device, non_blocking=True)
        seq_rgb = batch["seq_rgb"].to(device, non_blocking=True)
        seq_P = batch["seq_P_img_ego"].to(device, non_blocking=True)
        seq_rpos = batch["seq_radar_sensor_pos_ego"].to(device, non_blocking=True)
        ego_kin = batch["ego_kin"].to(device, non_blocking=True)
        seq_lid = batch["seq_lidar"]
        seq_rad = batch["seq_radar"]

        B, T = seq_T_cur_k.shape[:2]
        grad_start = max(0, T - self.bptt_steps)

        d1_cur, d3_cur, f_cur, obs_cur, rad_cur, f_prev_w = None, None, None, None, None, None

        if self.is_artmem:
            mem_s, mem_c = None, None
            for ti in range(T):
                is_cur = (ti == T - 1)
                if ti > 0:
                    with torch.cuda.amp.autocast(enabled=False):
                        T_now_prev = torch.bmm(torch.linalg.inv(seq_T_cur_k[:, ti].float()), seq_T_cur_k[:, ti - 1].float())
                else:
                    T_now_prev = None
                if ti < grad_start:
                    with torch.no_grad():
                        ft, _, _, obs_t, rd_t = self.encoder(seq_rgb[:, ti], seq_P[:, ti], self._slice_step(seq_lid, ti), self._slice_step(seq_rad, ti), seq_rpos[:, ti], need_skips=False)
                        if not is_cur:
                            mem_s, mem_c = self.vis_mem.write_step(ft, obs_t, mem_s, mem_c, T_now_prev)
                    if mem_s is not None:
                        mem_s, mem_c = mem_s.detach(), mem_c.detach()
                else:
                    ft, d1_t, d3_t, obs_t, rd_t = self.encoder(seq_rgb[:, ti], seq_P[:, ti], self._slice_step(seq_lid, ti), self._slice_step(seq_rad, ti), seq_rpos[:, ti], need_skips=is_cur, detach_img=(not is_cur))
                    if not is_cur:
                        if ti == T - 2:
                            f_prev_w = warp_nusc_3d(ft, seq_T_cur_k[:, ti])
                        mem_s, mem_c = self.vis_mem.write_step(ft, obs_t, mem_s, mem_c, T_now_prev)
                    else:
                        f_cur, d1_cur, d3_cur, obs_cur, rad_cur = ft, d1_t, d3_t, obs_t, rd_t

            f_static = self.vis_mem.read_current(f_cur, obs_cur, mem_s, mem_c, seq_T_cur_k[:, T - 2].float()) if (mem_s is not None and T >= 2) else f_cur
            fused_mid, mot_feat, dyn_lg_mid, p_dyn_mid, vel_mid = self.rdflow.align_and_blend(f_cur, f_prev_w, f_static, rad_cur, ego_kin)
        else:
            warped_vols = []
            for ti in range(T):
                is_cur = (ti == T - 1)
                if ti < grad_start:
                    with torch.no_grad():
                        ft, _, _, _, _ = self.encoder(seq_rgb[:, ti], seq_P[:, ti], self._slice_step(seq_lid, ti), self._slice_step(seq_rad, ti), seq_rpos[:, ti], need_skips=False)
                else:
                    ft, d1_t, d3_t, _, _ = self.encoder(seq_rgb[:, ti], seq_P[:, ti], self._slice_step(seq_lid, ti), self._slice_step(seq_rad, ti), seq_rpos[:, ti], need_skips=is_cur, detach_img=(not is_cur))
                    if is_cur:
                        f_cur, d1_cur, d3_cur = ft, d1_t, d3_t
                if not is_cur:
                    ft = warp_nusc_3d(ft, seq_T_cur_k[:, ti])
                if ti == T - 2:
                    f_prev_w = ft
                warped_vols.append(ft)
            fused_mid = f_cur + self.naive_temp(torch.cat(warped_vols, dim=1))
            mot_feat = dyn_lg_mid = p_dyn_mid = vel_mid = None

        bot_from_mid = self.down_bot(fused_mid)
        if d3_cur.shape[2:] != bot_from_mid.shape[2:]:
            d3_cur = safe_trilinear_upsample(d3_cur, bot_from_mid.shape[2:])
        bot = self.dec_bot(torch.cat([bot_from_mid, d3_cur], dim=1))
        m2 = self.dec_mid(torch.cat([safe_trilinear_upsample(bot, self.half_shape), fused_mid], dim=1))
        m1 = self.dec_full(torch.cat([safe_trilinear_upsample(m2, NUSC_GRID_SHAPE), d1_cur], dim=1))
        occ_logits = self.occ_head(m1)

        out: dict[str, Any] = {"occ_logits": occ_logits}
        if self.is_artmem:
            flow_vel, dyn_lg_04 = self.rdflow.refine_full(m1, mot_feat, p_dyn_mid, vel_mid)
            out["flow_vel"] = flow_vel
            out["dyn_logits_mid"] = dyn_lg_mid
            out["dyn_logits_04"] = dyn_lg_04
        else:
            diff_full = safe_trilinear_upsample(f_cur - f_prev_w, NUSC_GRID_SHAPE)
            out["flow_vel"] = self.generic_flow_head(torch.cat([m1, diff_full], dim=1))

        if "future_T_h_from_cur" in batch:
            fut_T = batch["future_T_h_from_cur"].to(device, non_blocking=True)
            out["future_logits"] = self.forecaster(m2, fut_T, vel_mid=vel_mid, p_dyn_mid=p_dyn_mid, ego_kin=ego_kin)
        return out
