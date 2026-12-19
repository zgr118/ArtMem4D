"""ArtMem4D: Trailer-Masked Spatiotemporal Memory & Motion-Decoupled 4D Occupancy Forecasting.

Supports exact progressive ablations via boolean module switches:
  - M0 (`m0_base`):         4f multimodal base + ATGE + PAWS + residual current skip (naive temporal concat)
  - M1 (`m1_tsm`):          M0 + TSM-Bank (Trailer-Masked & Visibility-Gated 4D Static Memory)
  - M2 (`m2_rdflow`):       M1 + R-DFlow (Ego-Compensated 5-Radar Doppler + Flow-Guided Dynamic Alignment)
  - M3 (`m3_sparse_c2f`):   M2 + Sparse-C2F (Uncertainty-Guided Sparse 0.4m -> 0.2m + Sparse 0.2m LiDAR skip)
  - M4 (`m4_artmem4d_full`):M3 + Art-Forecaster (Flow-Advected + Nonholonomic Fifth-Wheel Articulated Forecaster)

Also exposes `num_history` (K) and `c2f_rho` (sparsity ratio rho) for Phase 2 sensitivity sweeps.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
import spconv.pytorch as spconv

from artmem4d.models.common import (
    ATGEFiLMBlock,
    CrossModalGatedFusion3D,
    DenseResBlock3D,
    GenericFutureForecaster,
    MultiViewVoxelLifter,
    ResNet34FPN,
    SparseResBlock,
    compute_trailer_prior_grid_gpu,
    rollout_trailer_priors_kinematic_gpu,
    safe_trilinear_upsample,
    voxelize_point_batch,
    warp_volume_3d,
    warp_volume_by_flow_3d,
    warp_volume_se3_flow_3d,
)
from artmem4d.taxonomy import (
    FREE_CLASS,
    GRID_02_SHAPE,
    GRID_02_VOXEL_M,
    GRID_04_SHAPE,
    GRID_04_VOXEL_M,
    NUM_CLASSES,
)


class ArtMemFrameEncoder(nn.Module):
    """Per-frame 8C + 3L + 5R 3D encoder returning features + physical cab visibility + Doppler volume."""

    def __init__(
        self,
        base_ch: int = 32,
        cam_ch: int = 64,
        use_radar_dyn: bool = False,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.grid_shape = GRID_04_SHAPE
        self.voxel_size = GRID_04_VOXEL_M
        self.half_shape = (GRID_04_SHAPE[0] // 2, GRID_04_SHAPE[1] // 2, (GRID_04_SHAPE[2] + 1) // 2)  # (96, 64, 19)
        self.use_radar_dyn = use_radar_dyn

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4  # 32, 64, 128
        self.c1, self.c2, self.c3 = c1, c2, c3

        # 1. 8-Camera ResNet-34 FPN + 3D Lifter
        self.img_enc = ResNet34FPN(out_ch=cam_ch, pretrained=pretrained)
        self.lifter = MultiViewVoxelLifter(vol_shape=self.half_shape)

        # 2. 3-LiDAR Sparse 3D Encoder
        self.l_stem = spconv.SparseSequential(
            spconv.SubMConv3d(9, c1, 3, padding=1, bias=False, indice_key="am_subm1"),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
        )
        self.l_enc1 = SparseResBlock(c1, "am_subm1")
        self.l_down2 = spconv.SparseSequential(
            spconv.SparseConv3d(c1, c2, 3, stride=2, padding=1, bias=False, indice_key="am_sp2"),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
        )
        self.l_enc2 = SparseResBlock(c2, "am_subm2")
        self.l_down3 = spconv.SparseSequential(
            spconv.SparseConv3d(c2, c3, 3, stride=2, padding=1, bias=False, indice_key="am_sp3"),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
        )
        self.l_enc3 = SparseResBlock(c3, "am_subm3")

        # 3. 5-Radar Sparse 3D Encoder (16-ch physics-informed ego-compensated Doppler when use_radar_dyn=True)
        rad_in_ch = 16 if use_radar_dyn else 11
        self.r_stem = spconv.SparseSequential(
            spconv.SubMConv3d(rad_in_ch, 24, 3, padding=1, bias=False, indice_key="amr_subm1"),
            nn.BatchNorm1d(24),
            nn.ReLU(inplace=True),
            spconv.SparseConv3d(24, 32, 3, stride=2, padding=1, bias=False, indice_key="amr_sp2"),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        # 4. Cross-Modal Gated Fusion at 1/2 scale (96x64x19)
        self.fuse = CrossModalGatedFusion3D(cam_ch + c2 + 32, c2)

    def forward(
        self,
        rgb: torch.Tensor,
        P_img_ego: torch.Tensor,
        lidar_list: list[torch.Tensor],
        radar_list: list[torch.Tensor],
        radar_sensor_pos: torch.Tensor | None = None,
        need_skips: bool = False,
        checkpoint_img: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        device = rgb.device
        B, V, C, H, W = rgb.shape

        # Camera branch + explicit frustum coverage indicator
        # On historical frame t-1 (checkpoint_img=True), detach heavy 2D ResNet-34 backbone while keeping
        # full BPTT gradients through 3D lifting, LiDAR/Radar, fusion, TSM-Bank, and R-DFlow (BEVDet4D trick).
        rgb_flat = rgb.reshape(B * V, C, H, W)
        if checkpoint_img and self.training:
            with torch.no_grad():
                f2d, c2d = self.img_enc(rgb_flat)
        else:
            f2d, c2d = self.img_enc(rgb_flat)
        _, Cf, Hf, Wf = f2d.shape
        cam_vol = self.lifter(f2d.reshape(B, V, Cf, Hf, Wf), c2d.reshape(B, V, 1, Hf, Wf), P_img_ego)
        cam_cov = (cam_vol.detach().abs().sum(dim=1, keepdim=True) > 1e-5).float()

        # LiDAR branch + explicit LiDAR occupancy coverage at 1/2 scale
        lc, lf = voxelize_point_batch(lidar_list, self.grid_shape, self.voxel_size, device, is_radar=False)
        ls1 = self.l_enc1(self.l_stem(spconv.SparseConvTensor(lf, lc, list(self.grid_shape), B)))
        ls2 = self.l_enc2(self.l_down2(ls1))
        d2 = ls2.dense()
        if d2.shape[2:] != self.half_shape:
            d2 = F.interpolate(d2, size=self.half_shape, mode="trilinear", align_corners=False)
        lid_hit = (d2.detach().abs().sum(dim=1, keepdim=True) > 1e-5).float()

        d1, d3 = None, None
        if need_skips:
            d1 = ls1.dense()
            d3 = self.l_enc3(self.l_down3(ls2)).dense()

        # 5-Radar branch
        rc, rf = voxelize_point_batch(
            radar_list,
            self.grid_shape,
            self.voxel_size,
            device,
            is_radar=True,
            use_radar_dyn=self.use_radar_dyn,
            radar_sensor_pos_batch=radar_sensor_pos,
        )
        rd = self.r_stem(spconv.SparseConvTensor(rf, rc, list(self.grid_shape), B)).dense()
        if rd.shape[2:] != self.half_shape:
            rd = F.interpolate(rd, size=self.half_shape, mode="trilinear", align_corners=False)

        mid = self.fuse(torch.cat([cam_vol, d2, rd], dim=1))
        obs_vis = torch.cat([lid_hit, cam_cov], dim=1)  # (B, 2, 96, 64, 19)
        return mid, d1, d3, obs_vis, rd


class TSMBank3D(nn.Module):
    """Module 1: Trailer-Masked & Visibility-Gated 4D Static Memory Bank.

    1. Masks historical trailer OBB (+0.4 m skin margin) & trailer shadow cone out of static memory writes
       so zero trailer pixels ever enter memory (eliminating trailer ghosting at the source).
    2. Preserves pre-trailer static ground/environment memory intact as the trailer drives over it
       (when w_k=0 inside the trailer/shadow, alpha=0 -> S_new = S_w), enabling clean Rear & Swing recovery.
    3. Reads memory into current frame via a visibility-gated residual branch, masking only the
       current trailer interior while recovering occluded blind zones behind/beside the trailer.
    """

    def __init__(self, feat_ch: int = 64, decay: float = 0.92) -> None:
        super().__init__()
        self.feat_ch = feat_ch
        self.decay = decay

        # Learned write confidence gate conditioned on [f_k, obs_vis(2), trailer_prior(4)]
        self.write_gate = nn.Sequential(
            nn.Conv3d(feat_ch + 6, 32, 3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 1, 1),
        )
        self.write_proj = nn.Sequential(
            nn.Conv3d(feat_ch, feat_ch, 1, bias=False),
            nn.BatchNorm3d(feat_ch),
            nn.ReLU(inplace=True),
        )

        # Current-frame visibility-gated readout: [f_t, S_t, C_t(1), P_t(4), obs_vis_t(2)]
        self.read_gate = nn.Sequential(
            nn.Conv3d(feat_ch * 2 + 7, 32, 3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, feat_ch, 1),
            nn.Sigmoid(),
        )
        self.read_proj = nn.Sequential(
            nn.Conv3d(feat_ch, feat_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(feat_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(feat_ch, feat_ch, 1, bias=False),
            nn.BatchNorm3d(feat_ch),
        )
        # Mild residual BN gamma init for fast memory learning without disrupting current-frame features
        nn.init.constant_(self.read_proj[-1].weight, 0.25)

    def write_step(
        self,
        f_k: torch.Tensor,              # (B, C, 96, 64, 19)
        obs_vis_k: torch.Tensor,        # (B, 2, 96, 64, 19)
        prior_k: torch.Tensor,          # (B, 4, 96, 64, 19) [in_box, shadow, lat, rear]
        in_box_write_k: torch.Tensor,   # (B, 1, 96, 64, 19) trailer OBB + 0.4 m skin margin
        mem_state: torch.Tensor | None,
        mem_conf: torch.Tensor | None,
        T_k_from_prev: torch.Tensor | None,
        dyn_suppress: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shadow_k = prior_k[:, 1:2]
        # Strict geometric trailer (+margin) & shadow WRITE exclusion (never lets trailer pixels enter memory!)
        valid_write = (1.0 - in_box_write_k) * (1.0 - shadow_k)
        if dyn_suppress is not None:
            valid_write = valid_write * (1.0 - dyn_suppress.detach().clamp(0.0, 0.95))

        w_raw = torch.sigmoid(self.write_gate(torch.cat([f_k, obs_vis_k, prior_k], dim=1)))
        w_k = valid_write * w_raw
        f_write = self.write_proj(f_k)

        if mem_state is None or mem_conf is None or T_k_from_prev is None:
            return f_write * w_k, w_k

        # Warp accumulated static memory & confidence into frame k.
        # Do NOT erase S_w inside in_box_k: because trailer pixels are never written (w_k=0 -> alpha=0),
        # S_w under the sweeping trailer is clean pre-trailer ground/environment memory needed for Rear/Swing!
        mem_pack = torch.cat([mem_state, mem_conf], dim=1)
        warped_pack = warp_volume_3d(mem_pack, T_k_from_prev)
        S_w = warped_pack[:, : self.feat_ch]
        C_w = warped_pack[:, self.feat_ch :] * self.decay

        alpha = w_k / (C_w + w_k + 1e-4)
        S_new = (1.0 - alpha) * S_w + alpha * f_write
        C_new = (C_w + w_k * (1.0 - C_w)).clamp(0.0, 1.0)
        return S_new, C_new

    def read_current(
        self,
        f_cur: torch.Tensor,
        obs_vis_cur: torch.Tensor,
        prior_cur: torch.Tensor,
        mem_state: torch.Tensor,
        mem_conf: torch.Tensor,
        T_cur_from_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Warp static memory into current frame (preserving Rear/Swing pre-trailer ground) and fuse."""
        in_box_cur = prior_cur[:, 0:1]
        mem_pack = torch.cat([mem_state, mem_conf], dim=1)
        warped_pack = warp_volume_3d(mem_pack, T_cur_from_prev)
        S_t = warped_pack[:, : self.feat_ch]
        C_t = warped_pack[:, self.feat_ch :] * self.decay

        # Mask only current trailer interior; Rear & Swing blind zones keep clean pre-trailer static memory!
        no_cur_trailer = 1.0 - in_box_cur
        S_t = S_t * no_cur_trailer
        C_t = C_t * no_cur_trailer

        gate = self.read_gate(torch.cat([f_cur, S_t, C_t, prior_cur, obs_vis_cur], dim=1)) * C_t
        fused_static = f_cur + self.read_proj(gate * S_t)
        return fused_static, C_t


class RDFlowModule(nn.Module):
    """Module 2: Radar-Guided Dynamic Voxel Flow & Motion-Decoupled Feature Alignment.

    Uses ego-compensated 5-Radar Doppler features + temporal feature differences to:
      1. Predict dynamic foreground probability p_dyn (decoupling static vs dynamic).
      2. Predict coarse 3D velocity v_mid (m/s) and warp previous features along -0.5 * v_mid.
      3. Blend motion-aligned dynamic features with TSM-Bank static memory via p_dyn.
      4. Refine full-scale 0.4 m velocity flow_vel_04 + exact 0.5 s displacement flow_fwd05_04.
    """

    def __init__(self, feat_ch: int = 64, dec_ch: int = 32, rad_ch: int = 32, kin_dim: int = 7) -> None:
        super().__init__()
        self.kin_proj = nn.Sequential(
            nn.Linear(kin_dim, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 16),
        )
        # Mid-scale (96x64x19) motion analyzer: [f_cur(64), f_cur - f_prev_w(64), rad(32), kin(16)]
        self.motion_enc = nn.Sequential(
            DenseResBlock3D(feat_ch * 2 + rad_ch + 16, feat_ch),
            DenseResBlock3D(feat_ch, feat_ch),
        )
        self.dyn_head_mid = nn.Conv3d(feat_ch, 1, 1)
        self.vel_head_mid = nn.Conv3d(feat_ch, 3, 1)
        nn.init.constant_(self.dyn_head_mid.bias, -2.0)

        # Motion-aligned dynamic feature fusion: [f_cur(64), f_prev_dyn_aligned(64), rad(32)] -> 64
        self.dyn_fuse = DenseResBlock3D(feat_ch * 2 + rad_ch, feat_ch)

        # Full-scale (0.4 m) flow & 0.5 s SE(3) displacement refinement head (memory-lean 16-ch projection before upsample!)
        self.mot_compress = nn.Sequential(
            nn.Conv3d(feat_ch, 16, 1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
        )
        self.full_refine = nn.Sequential(
            nn.Conv3d(dec_ch + 16 + 4, 24, 3, padding=1, bias=False),
            nn.BatchNorm3d(24),
            nn.ReLU(inplace=True),
            nn.Conv3d(24, 24, 3, padding=1, bias=False),
            nn.BatchNorm3d(24),
            nn.ReLU(inplace=True),
        )
        self.dyn_head_04 = nn.Conv3d(24, 1, 1)
        self.vel_delta_04 = nn.Conv3d(25, 3, 1)
        self.disp_delta_04 = nn.Conv3d(25, 3, 1)
        nn.init.constant_(self.dyn_head_04.bias, -2.0)
        nn.init.zeros_(self.disp_delta_04.weight)
        nn.init.zeros_(self.disp_delta_04.bias)

    def align_and_blend(
        self,
        f_cur: torch.Tensor,            # (B, 64, 96, 64, 19)
        f_prev_warped: torch.Tensor,    # (B, 64, 96, 64, 19) ego-aligned previous frame
        f_static: torch.Tensor,         # (B, 64, 96, 64, 19) TSM-Bank static fused feature
        rad_cur: torch.Tensor,          # (B, 32, 96, 64, 19) ego-compensated Doppler feature
        ego_kin_cur: torch.Tensor,      # (B, 7)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, nx, ny, nz = f_cur.shape
        kin_emb = self.kin_proj(ego_kin_cur.float()).view(B, 16, 1, 1, 1).expand(B, 16, nx, ny, nz)
        diff = f_cur - f_prev_warped
        mot_feat = self.motion_enc(torch.cat([f_cur, diff, rad_cur, kin_emb.to(f_cur.dtype)], dim=1))

        dyn_logits_mid = self.dyn_head_mid(mot_feat)
        p_dyn_mid = torch.sigmoid(dyn_logits_mid)
        # Unchoked velocity prediction (no small-scalar multiplicative choke!)
        vel_mid = self.vel_head_mid(mot_feat)

        # Flow-guided backward warp of ego-aligned previous frame: sample prev at p - 0.5 * p_dyn * v
        disp_bwd = (-0.5 * p_dyn_mid.detach() * vel_mid).clamp(-12.0, 12.0)
        f_prev_dyn = warp_volume_by_flow_3d(f_prev_warped, disp_bwd)
        f_dyn = self.dyn_fuse(torch.cat([f_cur, f_prev_dyn, rad_cur], dim=1))

        # Motion-decoupled blend
        fused = (1.0 - p_dyn_mid) * f_static + p_dyn_mid * f_dyn
        return fused, mot_feat, dyn_logits_mid, p_dyn_mid, vel_mid

    def refine_full(
        self,
        m1: torch.Tensor,          # (B, 32, 192, 128, 37)
        mot_feat: torch.Tensor,    # (B, 64, 96, 64, 19)
        p_dyn_mid: torch.Tensor,   # (B, 1, 96, 64, 19)
        vel_mid: torch.Tensor,     # (B, 3, 96, 64, 19)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mot_low = self.mot_compress(mot_feat)
        mot_up = safe_trilinear_upsample(mot_low, GRID_04_SHAPE)
        vel_up = safe_trilinear_upsample(vel_mid, GRID_04_SHAPE)
        pd_up = safe_trilinear_upsample(p_dyn_mid, GRID_04_SHAPE)

        rf = self.full_refine(torch.cat([m1, mot_up, vel_up, pd_up], dim=1))
        dyn_logits_04 = self.dyn_head_04(rf)
        p_dyn_04 = torch.sigmoid(dyn_logits_04)
        rf_p = torch.cat([rf, p_dyn_04], dim=1)
        # Unchoked residual velocity & 0.5 s SE(3) displacement (static voxels cleanly pinned by FlowLoss3D!)
        flow_vel_04 = vel_up + self.vel_delta_04(rf_p)
        flow_fwd05_04 = 0.5 * flow_vel_04 + self.disp_delta_04(rf_p)
        return flow_vel_04, flow_fwd05_04, dyn_logits_04


class SparseC2FHead(nn.Module):
    """Module 3: Learned Surface-Guided Sparse 0.4 m -> 0.2 m Refinement Head (Sparse-C2F).

    1. Predicts a zero-leakage observable-surface selector p_sel across all 909K 0.4 m cells
       (explicitly suppressing unobserved underground/sky IGNORE cells so top-rho captures ~98% of
       real occupied surfaces instead of wasting budget on unobserved space!).
    2. Encodes current frame 3-LiDAR directly at native 0.2 m (384x256x74) using spconv (<3 ms).
    3. Expands selected 0.4 m cells to 2x2x2 child 0.2 m voxels with exact sub-voxel geometry
       (dx, dy, dz, z_norm), fuses matching 0.2 m sparse LiDAR features, and runs two shared-table
       SparseResBlocks strictly on the active top-rho voxels.
    4. Adds sparse residual logits onto detached coarse logits (protecting 0.4 m calibration).
    """

    def __init__(self, in_ch: int = 32, sp_ch: int = 24, rho: float = 0.08) -> None:
        super().__init__()
        self.rho = float(rho)
        self.sp_ch = sp_ch

        # Zero-leakage observable-surface selector trained on ALL 909K cells (occupied=1, free & ignore=0)
        self.surface_sel_head = nn.Sequential(
            nn.Conv3d(in_ch, 16, 3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 1, 1),
        )
        nn.init.constant_(self.surface_sel_head[-1].bias, -3.0)

        # Native 0.2 m sparse LiDAR branch
        self.lid02_stem = spconv.SparseSequential(
            spconv.SubMConv3d(9, sp_ch, 3, padding=1, bias=False, indice_key="c2f_l02", algo=spconv.ConvAlgo.Native),
            nn.BatchNorm1d(sp_ch),
            nn.ReLU(inplace=True),
        )
        self.lid02_enc = SparseResBlock(sp_ch, "c2f_l02", algo=spconv.ConvAlgo.Native)

        # Sub-voxel 0.4 m -> 8 x 0.2 m learned expansion MLP: [m1(32), logits04.detach(14)] -> 8 * sp_ch
        self.expand_mlp = nn.Sequential(
            nn.Linear(in_ch + NUM_CLASSES, sp_ch * 4, bias=False),
            nn.BatchNorm1d(sp_ch * 4),
            nn.ReLU(inplace=True),
            nn.Linear(sp_ch * 4, 8 * sp_ch, bias=False),
        )
        # Fuse expanded feature + matched 0.2 m LiDAR + 4-D sub-voxel geometry [dx, dy, dz, z_norm]
        self.lid_fuse = nn.Sequential(
            nn.Linear(sp_ch * 2 + 4, sp_ch, bias=False),
            nn.BatchNorm1d(sp_ch),
            nn.ReLU(inplace=True),
        )

        # Two shared-indice-table sparse 3D SubMConv3d blocks strictly on active top-rho 0.2 m voxels
        self.sp_refine1 = SparseResBlock(sp_ch, "c2f_ref02", algo=spconv.ConvAlgo.Native)
        self.sp_refine2 = SparseResBlock(sp_ch, "c2f_ref02", algo=spconv.ConvAlgo.Native)
        self.delta_head = nn.Linear(sp_ch, NUM_CLASSES)
        nn.init.normal_(self.delta_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.delta_head.bias)

        # Fixed 8 child offsets (2x2x2) and normalized sub-voxel signs {-0.5, +0.5}
        offs = torch.tensor(
            [[dx, dy, dz] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)],
            dtype=torch.int32,
        )
        offs_rel = offs.float() - 0.5
        self.register_buffer("child_offs", offs, persistent=False)
        self.register_buffer("child_offs_rel", offs_rel, persistent=False)

    def _select_coarse_cells(
        self,
        logits_04: torch.Tensor,          # (B, 14, 192, 128, 37)
        sel_logits_04: torch.Tensor,      # (B, 1, 192, 128, 37)
        gt_sem_04: torch.Tensor | None,   # (B, 192, 128, 37) ONLY during training for guaranteed recall
    ) -> torch.Tensor:
        """Return (B, K_coarse) flat indices into 192*128*37 per sample."""
        with torch.no_grad():
            B, C, nx, ny, nz = logits_04.shape
            n_tot = nx * ny * nz
            k_sel = max(1024, int(self.rho * n_tot))

            p_sel = torch.sigmoid(sel_logits_04.detach().float()).squeeze(1)
            probs = F.softmax(logits_04.detach().float(), dim=1)
            # Safety-critical thin/foreground boost gated strictly to plausible observable surfaces
            p_crit = probs[:, 2] + probs[:, 10] + probs[:, 11] + probs[:, 12] + probs[:, 13]
            score = p_sel + 0.25 * p_crit * (p_sel > 0.05).float()

            if self.training and gt_sem_04 is not None:
                # Guarantee 100% of GT occupied 0.4 m cells fall within fixed budget K_coarse (~3.2% << 8%)
                gt_occ = (gt_sem_04 != 255) & (gt_sem_04 != FREE_CLASS)
                score = score + gt_occ.float() * 10.0

            score_flat = score.reshape(B, n_tot)
            _, top_idx = torch.topk(score_flat, k=k_sel, dim=1, sorted=False)
            return top_idx  # (B, K_coarse) int64

    def forward(
        self,
        m1: torch.Tensor,                 # (B, 32, 192, 128, 37)
        logits_04: torch.Tensor,          # (B, 14, 192, 128, 37)
        lidar_cur_list: list[torch.Tensor],
        gt_sem_04: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        device = m1.device
        B, C1, nx4, ny4, nz4 = m1.shape
        nx2, ny2, nz2 = GRID_02_SHAPE

        # 0. Predict zero-leakage observable-surface probability on all 0.4 m cells
        sel_logits_04 = self.surface_sel_head(m1)

        # 1. Sparse 0.2 m LiDAR encoding (~15K-25K voxels total)
        l02_coords, l02_feats = voxelize_point_batch(
            lidar_cur_list, GRID_02_SHAPE, GRID_02_VOXEL_M, device, is_radar=False
        )
        l02_sp = self.lid02_enc(self.lid02_stem(spconv.SparseConvTensor(l02_feats, l02_coords, list(GRID_02_SHAPE), B)))
        l02_c = l02_sp.indices.long()  # (M_l, 4) [b, x2, y2, z2]
        l02_f = l02_sp.features        # (M_l, sp_ch)

        # 2. Select top-rho 0.4 m coarse cells
        top_flat = self._select_coarse_cells(logits_04, sel_logits_04, gt_sem_04)  # (B, K)
        K = top_flat.shape[1]

        # Gather m1 and detached logits_04 at selected coarse cells (detach protects 0.4 m Road/Terrain!)
        m1_flat = m1.permute(0, 2, 3, 4, 1).reshape(B, nx4 * ny4 * nz4, C1)
        lg_flat = logits_04.detach().permute(0, 2, 3, 4, 1).reshape(B, nx4 * ny4 * nz4, NUM_CLASSES)
        b_arange = torch.arange(B, device=device).unsqueeze(1).expand(B, K)

        sel_m1 = m1_flat[b_arange, top_flat].reshape(B * K, C1)
        sel_lg = lg_flat[b_arange, top_flat].reshape(B * K, NUM_CLASSES)

        # Expand each selected coarse cell to 8 child 0.2 m features & coordinates
        child_f = self.expand_mlp(torch.cat([sel_m1, sel_lg], dim=1)).reshape(B * K * 8, self.sp_ch)
        base_lg = sel_lg.unsqueeze(1).expand(B * K, 8, NUM_CLASSES).reshape(B * K * 8, NUM_CLASSES)

        # Decode (b, x4, y4, z4) -> 8 child (b, x2, y2, z2)
        nyz4 = ny4 * nz4
        cx4 = (top_flat // nyz4).reshape(B * K)
        rem = (top_flat % nyz4).reshape(B * K)
        cy4 = rem // nz4
        cz4 = rem % nz4
        cb = b_arange.reshape(B * K)

        offs = self.child_offs.long()  # (8, 3)
        x2 = (cx4.unsqueeze(1) * 2 + offs[:, 0].unsqueeze(0)).reshape(-1)
        y2 = (cy4.unsqueeze(1) * 2 + offs[:, 1].unsqueeze(0)).reshape(-1)
        z2 = (cz4.unsqueeze(1) * 2 + offs[:, 2].unsqueeze(0)).reshape(-1)
        b2 = cb.unsqueeze(1).expand(B * K, 8).reshape(-1)

        active_coords = torch.stack([b2, x2, y2, z2], dim=1).int()  # (N_act, 4)

        # Sub-voxel geometric coordinates: [dx_rel, dy_rel, dz_rel, z_norm]
        rel_xyz = self.child_offs_rel.unsqueeze(0).expand(B * K, 8, 3).reshape(-1, 3)
        z_norm = (z2.float() / float(nz2) * 2.0 - 1.0).unsqueeze(1)
        sub_geom = torch.cat([rel_xyz, z_norm], dim=1).to(child_f.dtype)

        # 3. Exact vectorized lookup of matching 0.2 m sparse LiDAR features via 64-bit sorted keys
        stride_b = nx2 * ny2 * nz2
        stride_x = ny2 * nz2
        stride_y = nz2
        act_keys = b2 * stride_b + x2 * stride_x + y2 * stride_y + z2
        lid_keys = l02_c[:, 0] * stride_b + l02_c[:, 1] * stride_x + l02_c[:, 2] * stride_y + l02_c[:, 3]

        lid_matched = torch.zeros_like(child_f)
        if len(lid_keys) > 0:
            sort_keys, sort_perm = torch.sort(lid_keys)
            pos = torch.searchsorted(sort_keys, act_keys)
            pos_clamped = pos.clamp_max(len(sort_keys) - 1)
            hit = sort_keys[pos_clamped] == act_keys
            if hit.any():
                lid_matched[hit] = l02_f[sort_perm[pos_clamped[hit]]].to(child_f.dtype)

        fused_f = self.lid_fuse(torch.cat([child_f, lid_matched, sub_geom], dim=1))

        # 4. Two shared-table sparse 3D SubMConv3d blocks strictly on active top-rho 0.2 m voxels
        sp_in = spconv.SparseConvTensor(fused_f, active_coords, list(GRID_02_SHAPE), B)
        sp_out = self.sp_refine2(self.sp_refine1(sp_in))
        active_logits = base_lg + self.delta_head(sp_out.features)

        return {
            "surface_sel_logits_04": sel_logits_04,  # (B, 1, 192, 128, 37)
            "active_coords_02": active_coords,       # (N_act, 4) int32 [b, x2, y2, z2]
            "active_logits_02": active_logits,       # (N_act, 14)
        }


class ArtForecaster(nn.Module):
    """Module 4: Articulation-Conditioned & Flow-Advected 4D Future Forecaster.

    Rolls out future 0.5, 1.0, 1.5, 2.0 s 4D occupancy by:
      1. Computing zero-leakage future trailer priors P_{t+h} via exact fifth-wheel ODE (0.05 deg MAE).
      2. Decoupling static ego-warping (with trailer OBB erasure) from dynamic flow advection (+0.5*v).
      3. Conditioning each future horizon via future trailer ATGE FiLM + kinematics FiLM.
    """

    def __init__(
        self,
        in_ch: int = 64,
        dec_ch: int = 32,
        kin_dim: int = 7,
        num_classes: int = NUM_CLASSES,
        out_shape: tuple[int, int, int] = GRID_04_SHAPE,
    ) -> None:
        super().__init__()
        self.out_shape = out_shape
        self.half_shape = (out_shape[0] // 2, out_shape[1] // 2, (out_shape[2] + 1) // 2)

        # Kinematics + predicted future hitch yaw + horizon FiLM (9 -> 2*in_ch)
        self.kin_film = nn.Sequential(
            nn.Linear(kin_dim + 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, in_ch * 2),
        )
        nn.init.zeros_(self.kin_film[-1].weight)
        nn.init.zeros_(self.kin_film[-1].bias)

        self.atge_fut = ATGEFiLMBlock(in_ch, prior_ch=4)
        self.step_cell = DenseResBlock3D(in_ch + 4, in_ch)  # [warped(64), vel(3), pdyn(1)]
        self.vel_step = nn.Conv3d(in_ch, 3, 1)
        nn.init.zeros_(self.vel_step.weight)
        nn.init.zeros_(self.vel_step.bias)

        self.to_dec = nn.Sequential(
            nn.Conv3d(in_ch, dec_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(dec_ch),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv3d(dec_ch, num_classes, 1)

    def forward(
        self,
        feat_cur: torch.Tensor,              # (B, 64, 96, 64, 19)
        vel_mid_cur: torch.Tensor,           # (B, 3, 96, 64, 19)
        p_dyn_mid_cur: torch.Tensor,         # (B, 1, 96, 64, 19)
        prior_cur: torch.Tensor,             # (B, 4, 96, 64, 19)
        T_world_tractor_cur: torch.Tensor,   # (B, 4, 4)
        T_world_trailer_box_cur: torch.Tensor,
        trailer_extent_m: torch.Tensor,      # (B, 3)
        yaw_deg_cur: torch.Tensor,           # (B,)
        ego_kin_cur: torch.Tensor,           # (B, 7)
        future_T_h_from_cur: torch.Tensor,   # (B, H, 4, 4)
    ) -> list[torch.Tensor]:
        B, H = future_T_h_from_cur.shape[:2]
        device = feat_cur.device

        # Zero-leakage kinematic rollout of future trailer geometry priors & hitch angles
        fut_priors, fut_yaws = rollout_trailer_priors_kinematic_gpu(
            T_world_tractor_cur,
            T_world_trailer_box_cur,
            trailer_extent_m,
            yaw_deg_cur,
            future_T_h_from_cur,
            grid_shape=self.half_shape,
        )

        state = feat_cur
        vel = vel_mid_cur.detach()  # stabilize multi-step advection gradients while allowing step_cell refinement
        pdyn = p_dyn_mid_cur.detach()
        prev_in_box = prior_cur[:, 0:1]

        T_prev_cur = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)
        preds: list[torch.Tensor] = []

        for h in range(H):
            with torch.cuda.amp.autocast(enabled=False):
                T_h_cur = future_T_h_from_cur[:, h].float()
                T_h_prev = torch.bmm(T_h_cur, torch.linalg.inv(T_prev_cur))
                R_h_prev = T_h_prev[:, :3, :3]

            prior_h = fut_priors[:, h].to(state.dtype)
            in_box_h = prior_h[:, 0:1]

            # 1. Warp lightweight 5-ch auxiliary fields (prev_in_box, pdyn, vel) to frame t+h
            prev_box_w = (warp_volume_3d(prev_in_box, T_h_prev) > 0.08).to(state.dtype)
            disp_aux = (-0.5 * vel).clamp(-12.0, 12.0)
            aux_adv = warp_volume_by_flow_3d(torch.cat([pdyn, vel], dim=1), disp_aux)
            aux_w = warp_volume_3d(aux_adv, T_h_prev)
            pdyn_w = aux_w[:, 0:1].clamp(0.0, 1.0)
            vel_prev_w = aux_w[:, 1:4]
            # Rotate velocity vector into ego(t+h) axes
            vel_w = torch.einsum("bij,bjxyz->bixyz", R_h_prev.to(vel_prev_w.dtype), vel_prev_w)

            # 2. Single-interpolation unified static+dynamic warp of 64-ch state + trailer ghost erasure
            disp_src = (-0.5 * pdyn_w * vel_prev_w).clamp(-12.0, 12.0)
            warped_raw = warp_volume_se3_flow_3d(state, T_h_prev, disp_src)
            ghost_keep = (1.0 - in_box_h) * (1.0 - (1.0 - pdyn_w) * prev_box_w)
            warped = warped_raw * ghost_keep

            # 3. Articulation + Kinematics FiLM conditioning
            hor_val = torch.full((B, 1), float(h + 1) / 4.0, device=device, dtype=torch.float32)
            yaw_norm = (fut_yaws[:, h : h + 1] / 45.0).clamp(-1.5, 1.5)
            kin_in = torch.cat([ego_kin_cur.float(), yaw_norm, hor_val], dim=1)  # (B, 9)
            gb = self.kin_film(kin_in).to(warped.dtype)
            gamma, beta = gb.chunk(2, dim=1)
            gamma = gamma.view(B, -1, 1, 1, 1)
            beta = beta.view(B, -1, 1, 1, 1)
            cond = warped * (1.0 + torch.tanh(gamma)) + beta
            cond = self.atge_fut(cond, prior_h)

            state = self.step_cell(torch.cat([cond, vel_w, pdyn_w], dim=1))
            vel = vel_w + pdyn_w * self.vel_step(state)
            pdyn = pdyn_w
            prev_in_box = in_box_h

            # Linear 1x1 head at 1/2 scale; upsampled per-horizon in loss/eval (exact equivalence, -2 GB VRAM!)
            preds.append(self.head(self.to_dec(state)))
            T_prev_cur = T_h_cur

        return preds


class ArtMem4D(nn.Module):
    """Full ArtMem4D & Progressive Ablation Suite (M0 -> M1 -> M2 -> M3 -> M4)."""

    def __init__(
        self,
        num_history: int = 3,
        base_ch: int = 32,
        cam_ch: int = 64,
        bptt_steps: int = 2,
        use_atge: bool = True,
        use_tsm: bool = True,
        use_rdflow: bool = True,
        use_sparse_c2f: bool = True,
        use_art_forecaster: bool = True,
        c2f_rho: float = 0.08,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.num_history = num_history
        self.bptt_steps = bptt_steps
        self.use_atge = use_atge
        self.use_tsm = use_tsm
        self.use_rdflow = use_rdflow
        self.use_sparse_c2f = use_sparse_c2f
        self.use_art_forecaster = use_art_forecaster
        self.c2f_rho = c2f_rho
        self.use_rgb = True
        self.use_lidar = True
        self.use_radar = True

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4  # 32, 64, 128
        self.half_shape = (GRID_04_SHAPE[0] // 2, GRID_04_SHAPE[1] // 2, (GRID_04_SHAPE[2] + 1) // 2)

        self.encoder = ArtMemFrameEncoder(
            base_ch=base_ch,
            cam_ch=cam_ch,
            use_radar_dyn=use_rdflow,
            pretrained=pretrained,
        )

        # Temporal aggregation: either TSM-Bank (M1..M4) or naive residual warp concat (M0)
        if use_tsm:
            self.tsm_bank = TSMBank3D(feat_ch=c2, decay=0.92)
        else:
            self.naive_temp = nn.Sequential(
                DenseResBlock3D(c2 * (num_history + 1), c2),
                nn.Conv3d(c2, c2, 1, bias=False),
                nn.BatchNorm3d(c2),
            )
            nn.init.constant_(self.naive_temp[-1].weight, 0.05)

        # Motion-decoupled flow alignment (M2..M4)
        if use_rdflow:
            self.rdflow = RDFlowModule(feat_ch=c2, dec_ch=c1, rad_ch=32, kin_dim=7)
        else:
            self.generic_flow_head = nn.Sequential(
                nn.Conv3d(c1 + c2, c1, 3, padding=1, bias=False),
                nn.BatchNorm3d(c1),
                nn.ReLU(inplace=True),
                nn.Conv3d(c1, 3, 1),
            )

        # Multi-scale 3D Completion Decoder (matching SF-ArtOcc + ATGE FiLM!)
        self.down_bot = nn.Sequential(
            nn.Conv3d(c2, c3, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(c3),
            nn.ReLU(inplace=True),
            DenseResBlock3D(c3, c3),
        )
        self.dec_bot = DenseResBlock3D(c3 * 2, c3)
        self.dec_mid = DenseResBlock3D(c3 + c2, c2)
        self.dec_full = DenseResBlock3D(c2 + c1, c1)

        if use_atge:
            self.atge_mid = ATGEFiLMBlock(c2, prior_ch=4)
            self.atge_full = ATGEFiLMBlock(c1, prior_ch=4)

        self.occ_head_04 = nn.Conv3d(c1, NUM_CLASSES, 1)

        # Sparse 0.4 m -> 0.2 m head (M3..M4)
        if use_sparse_c2f:
            self.sparse_c2f = SparseC2FHead(in_ch=c1, sp_ch=24, rho=c2f_rho)

        # Future forecaster: Art-Forecaster (M4) vs GenericFutureForecaster (M0..M3)
        if use_art_forecaster:
            self.forecaster = ArtForecaster(in_ch=c2, dec_ch=c1, kin_dim=7, num_classes=NUM_CLASSES, out_shape=GRID_04_SHAPE)
        else:
            self.forecaster = GenericFutureForecaster(in_ch=c2, dec_ch=c1, num_classes=NUM_CLASSES, out_shape=GRID_04_SHAPE)

    @staticmethod
    def _slice_step_list(batch_seq: list[list[torch.Tensor]], t_idx: int) -> list[torch.Tensor]:
        return [sample_seq[t_idx] for sample_seq in batch_seq]

    def forward(self, batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
        seq_T_cur_from_k = batch["seq_T_cur_from_k"].to(device, non_blocking=True)
        seq_T_w_tr = batch["seq_T_world_tractor"].to(device, non_blocking=True)
        seq_T_w_tb = batch["seq_T_world_trailer_box"].to(device, non_blocking=True)
        t_ext = batch["trailer_extent_m"].to(device, non_blocking=True)
        seq_rgb = batch["seq_rgb"].to(device, non_blocking=True)
        seq_P = batch["seq_P_img_ego"].to(device, non_blocking=True)
        seq_kin = batch["seq_ego_kin"].to(device, non_blocking=True)
        seq_rad_pos = batch["seq_radar_sensor_pos_ego"].to(device, non_blocking=True) if "seq_radar_sensor_pos_ego" in batch else None
        seq_lidar = batch["seq_lidar"]
        seq_radar = batch["seq_radar"]

        B, T = seq_T_cur_from_k.shape[:2]
        grad_start = max(0, T - self.bptt_steps)

        # Precompute exact GPU 4-channel trailer geometry priors at 1/2 scale for ALL T frames (<1.5 ms total)
        priors_half = [
            compute_trailer_prior_grid_gpu(seq_T_w_tr[:, ti], seq_T_w_tb[:, ti], t_ext, grid_shape=self.half_shape)
            for ti in range(T)
        ]

        d1_cur, d3_cur = None, None
        f_cur, obs_cur, rad_cur = None, None, None
        f_prev_warped_to_cur = None

        if self.use_tsm:
            # 0.4 m skin-margin trailer write-exclusion masks for historical frames (prevents boundary ghost bleed)
            in_box_write_hist = [
                compute_trailer_prior_grid_gpu(
                    seq_T_w_tr[:, ti], seq_T_w_tb[:, ti], t_ext, grid_shape=self.half_shape, box_margin_m=0.4
                )[:, 0:1]
                for ti in range(T - 1)
            ]
            mem_state, mem_conf = None, None
            for ti in range(T):
                is_cur = (ti == T - 1)
                rgb_t = seq_rgb[:, ti]
                P_t = seq_P[:, ti]
                lid_t = self._slice_step_list(seq_lidar, ti)
                rad_t = self._slice_step_list(seq_radar, ti)
                rpos_t = seq_rad_pos[:, ti] if seq_rad_pos is not None else None
                prior_t = priors_half[ti]

                if ti > 0:
                    with torch.cuda.amp.autocast(enabled=False):
                        T_cur_prev = seq_T_cur_from_k[:, ti - 1].float()
                        T_cur_now = seq_T_cur_from_k[:, ti].float()
                        T_now_prev = torch.bmm(torch.linalg.inv(T_cur_now), T_cur_prev)
                else:
                    T_now_prev = None

                if ti < grad_start:
                    with torch.no_grad():
                        ft, _, _, obs_t, rd_t = self.encoder(rgb_t, P_t, lid_t, rad_t, rpos_t, need_skips=False)
                        if not is_cur:
                            mem_state, mem_conf = self.tsm_bank.write_step(
                                ft, obs_t, prior_t.to(ft.dtype), in_box_write_hist[ti].to(ft.dtype),
                                mem_state, mem_conf, T_now_prev,
                            )
                    if mem_state is not None:
                        mem_state = mem_state.detach()
                        mem_conf = mem_conf.detach()
                else:
                    ft, d1_t, d3_t, obs_t, rd_t = self.encoder(
                        rgb_t, P_t, lid_t, rad_t, rpos_t, need_skips=is_cur, checkpoint_img=(not is_cur)
                    )
                    if not is_cur:
                        if ti == T - 2:
                            f_prev_warped_to_cur = warp_volume_3d(ft, seq_T_cur_from_k[:, ti])
                        mem_state, mem_conf = self.tsm_bank.write_step(
                            ft, obs_t, prior_t.to(ft.dtype), in_box_write_hist[ti].to(ft.dtype),
                            mem_state, mem_conf, T_now_prev,
                        )
                    else:
                        f_cur, d1_cur, d3_cur, obs_cur, rad_cur = ft, d1_t, d3_t, obs_t, rd_t

            # Read TSM-Bank static memory into current frame (preserving Rear & Swing pre-trailer ground!)
            if mem_state is not None and T >= 2:
                T_cur_prev = seq_T_cur_from_k[:, T - 2].float()
                f_static, mem_conf_cur = self.tsm_bank.read_current(
                    f_cur, obs_cur, priors_half[-1].to(f_cur.dtype), mem_state, mem_conf, T_cur_prev
                )
            else:
                f_static = f_cur
        else:
            # M0: Naive ego-warp + residual current skip (no trailer masking)
            warped_vols = []
            for ti in range(T):
                is_cur = (ti == T - 1)
                rgb_t = seq_rgb[:, ti]
                P_t = seq_P[:, ti]
                lid_t = self._slice_step_list(seq_lidar, ti)
                rad_t = self._slice_step_list(seq_radar, ti)
                rpos_t = seq_rad_pos[:, ti] if seq_rad_pos is not None else None
                if ti < grad_start:
                    with torch.no_grad():
                        ft, _, _, obs_t, rd_t = self.encoder(rgb_t, P_t, lid_t, rad_t, rpos_t, need_skips=False)
                else:
                    ft, d1_t, d3_t, obs_t, rd_t = self.encoder(
                        rgb_t, P_t, lid_t, rad_t, rpos_t, need_skips=is_cur, checkpoint_img=(not is_cur)
                    )
                    if is_cur:
                        f_cur, d1_cur, d3_cur, obs_cur, rad_cur = ft, d1_t, d3_t, obs_t, rd_t
                if not is_cur:
                    ft = warp_volume_3d(ft, seq_T_cur_from_k[:, ti])
                if ti == T - 2:
                    f_prev_warped_to_cur = ft
                warped_vols.append(ft)
            f_static = f_cur + self.naive_temp(torch.cat(warped_vols, dim=1))

        # Module 2: R-DFlow dynamic motion alignment & static/dynamic decoupling
        mot_feat, dyn_logits_mid, p_dyn_mid, vel_mid = None, None, None, None
        if self.use_rdflow and f_prev_warped_to_cur is not None:
            fused_mid, mot_feat, dyn_logits_mid, p_dyn_mid, vel_mid = self.rdflow.align_and_blend(
                f_cur, f_prev_warped_to_cur, f_static, rad_cur, seq_kin[:, -1]
            )
        else:
            fused_mid = f_static

        # Multi-scale 3D Completion Decoder + ATGE FiLM modulation
        bot_from_mid = self.down_bot(fused_mid)
        if d3_cur.shape[2:] != bot_from_mid.shape[2:]:
            d3_cur = safe_trilinear_upsample(d3_cur, bot_from_mid.shape[2:])
        bot = self.dec_bot(torch.cat([bot_from_mid, d3_cur], dim=1))

        u2 = safe_trilinear_upsample(bot, self.half_shape)
        m2 = self.dec_mid(torch.cat([u2, fused_mid], dim=1))
        prior_cur_half = priors_half[-1].to(m2.dtype)
        if self.use_atge:
            m2 = self.atge_mid(m2, prior_cur_half)

        u1 = safe_trilinear_upsample(m2, GRID_04_SHAPE)
        m1 = self.dec_full(torch.cat([u1, d1_cur], dim=1))
        if self.use_atge:
            m1 = self.atge_full(m1, prior_cur_half)

        occ_logits_04 = self.occ_head_04(m1)

        out: dict[str, Any] = {
            "occ_logits_04": occ_logits_04,
        }

        # Full-scale 0.4 m 3D scene flow head
        if self.use_rdflow and mot_feat is not None:
            flow_vel_04, flow_fwd05_04, dyn_logits_04 = self.rdflow.refine_full(m1, mot_feat, p_dyn_mid, vel_mid)
            out["flow_vel_04"] = flow_vel_04
            out["flow_fwd05_04"] = flow_fwd05_04
            out["dyn_logits_mid"] = dyn_logits_mid
            out["dyn_logits_04"] = dyn_logits_04
        else:
            diff_mid = (f_cur - f_prev_warped_to_cur) if f_prev_warped_to_cur is not None else m2
            diff_full = safe_trilinear_upsample(diff_mid, GRID_04_SHAPE)
            out["flow_vel_04"] = self.generic_flow_head(torch.cat([m1, diff_full], dim=1))

        # Module 3: Sparse-C2F (0.4 m -> 0.2 m sparse refinement)
        if self.use_sparse_c2f:
            gt04_for_sel = batch["gt_sem_04"].to(device, non_blocking=True) if (self.training and "gt_sem_04" in batch) else None
            lid_cur = self._slice_step_list(seq_lidar, T - 1)
            c2f_out = self.sparse_c2f(m1, occ_logits_04, lid_cur, gt_sem_04=gt04_for_sel)
            out.update(c2f_out)

        # Module 4: Future 4D Forecasting (0.5..2.0 s @ 0.4 m)
        if "future_T_h_from_cur" in batch:
            fut_T = batch["future_T_h_from_cur"].to(device, non_blocking=True)
            if self.use_art_forecaster:
                vel_f = vel_mid if vel_mid is not None else safe_trilinear_upsample(out["flow_vel_04"], self.half_shape)
                pdyn_f = p_dyn_mid if p_dyn_mid is not None else torch.zeros((B, 1) + self.half_shape, device=device, dtype=m2.dtype)
                yaw_cur = batch["coupling"][:, 0].to(device, non_blocking=True)
                out["future_logits_04"] = self.forecaster(
                    m2,
                    vel_f,
                    pdyn_f,
                    prior_cur_half,
                    seq_T_w_tr[:, -1],
                    seq_T_w_tb[:, -1],
                    t_ext,
                    yaw_cur,
                    seq_kin[:, -1],
                    fut_T,
                )
            else:
                out["future_logits_04"] = self.forecaster(m2, fut_T)

        return out
