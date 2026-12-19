"""Phase 1 Baseline 4D Models for ArtMem4D (HaulRig3D-4D).

Unified modular implementations of all 5 trainable Phase 1 baselines (B1..B5):
  - B1 (`naive_warp_4f`):  8C+3L+5R, naive ego-warp + channel concat (exposes trailer ghosting)
  - B2 (`vision_4d`):      8C only, ego-warped ConvGRU recurrent memory
  - B3 (`lidar_4d`):       3L only, sparse 3D encoder + ego-warped ConvGRU recurrent memory
  - B4 (`mm_rec_mem_4d`):  8C+3L+5R, generic multimodal ConvGRU recurrent memory (direct M1 baseline!)
  - B5 (`dense_02_4d`):    8C+3L+5R, generic ConvGRU + Dense 0.2 m decoder (exposes dense 0.2m bottleneck)

All baselines share identical single-frame encoders, 2-step truncated BPTT (older history
frames detached in no_grad for RTX 4090 24 GB fit), 3D voxel flow head, and 4-step
ego-conditioned future forecasting head.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import spconv.pytorch as spconv

from artmem4d.models.common import (
    ConvGRUCell3D,
    CrossModalGatedFusion3D,
    DenseResBlock3D,
    GenericFutureForecaster,
    MultiViewVoxelLifter,
    ResNet34FPN,
    SparseResBlock,
    voxelize_point_batch,
    warp_volume_3d,
)
from artmem4d.taxonomy import GRID_02_SHAPE, GRID_04_SHAPE, GRID_04_VOXEL_M, NUM_CLASSES


class FrameEncoder3D(nn.Module):
    """Per-frame 3D encoder supporting Camera-only, LiDAR-only, or Multimodal (Cam+LiDAR+Radar).

    Always produces:
      - mid_feat: (B, c2=64, 96, 64, 19)  [1/2 scale of 0.4 m grid]
      - full_skip: (B, c1=32, 192, 128, 37) or None (for LiDAR skip at 0.4 m)
      - bot_feat:  (B, c3=128, 48, 32, 10) or None (for LiDAR bottleneck)
    """

    def __init__(
        self,
        use_rgb: bool = True,
        use_lidar: bool = True,
        use_radar: bool = True,
        base_ch: int = 32,
        cam_ch: int = 64,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.use_rgb = use_rgb
        self.use_lidar = use_lidar
        self.use_radar = use_radar
        self.grid_shape = GRID_04_SHAPE
        self.voxel_size = GRID_04_VOXEL_M
        self.half_shape = (GRID_04_SHAPE[0] // 2, GRID_04_SHAPE[1] // 2, (GRID_04_SHAPE[2] + 1) // 2)  # (96, 64, 19)

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4  # 32, 64, 128
        self.c1, self.c2, self.c3 = c1, c2, c3

        fuse_in = 0
        if use_rgb:
            self.img_enc = ResNet34FPN(out_ch=cam_ch, pretrained=pretrained)
            self.lifter = MultiViewVoxelLifter(vol_shape=self.half_shape)
            fuse_in += cam_ch

        if use_lidar:
            self.l_stem = spconv.SparseSequential(
                spconv.SubMConv3d(9, c1, 3, padding=1, bias=False, indice_key="b_subm1"),
                nn.BatchNorm1d(c1),
                nn.ReLU(inplace=True),
            )
            self.l_enc1 = SparseResBlock(c1, "b_subm1")
            self.l_down2 = spconv.SparseSequential(
                spconv.SparseConv3d(c1, c2, 3, stride=2, padding=1, bias=False, indice_key="b_sp2"),
                nn.BatchNorm1d(c2),
                nn.ReLU(inplace=True),
            )
            self.l_enc2 = SparseResBlock(c2, "b_subm2")
            self.l_down3 = spconv.SparseSequential(
                spconv.SparseConv3d(c2, c3, 3, stride=2, padding=1, bias=False, indice_key="b_sp3"),
                nn.BatchNorm1d(c3),
                nn.ReLU(inplace=True),
            )
            self.l_enc3 = SparseResBlock(c3, "b_subm3")
            fuse_in += c2

        if use_radar:
            self.r_stem = spconv.SparseSequential(
                spconv.SubMConv3d(11, 16, 3, padding=1, bias=False, indice_key="br_subm1"),
                nn.BatchNorm1d(16),
                nn.ReLU(inplace=True),
                spconv.SparseConv3d(16, 32, 3, stride=2, padding=1, bias=False, indice_key="br_sp2"),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
            )
            fuse_in += 32

        if (int(use_rgb) + int(use_lidar) + int(use_radar)) > 1:
            self.fuse = CrossModalGatedFusion3D(fuse_in, c2)
        elif fuse_in != c2:
            self.fuse = DenseResBlock3D(fuse_in, c2)
        else:
            self.fuse = nn.Identity()

    def forward(
        self,
        rgb: torch.Tensor | None,
        P_img_ego: torch.Tensor | None,
        lidar_list: list[torch.Tensor] | None,
        radar_list: list[torch.Tensor] | None,
        need_skips: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        device = next(self.parameters()).device
        parts = []
        d1, d3 = None, None

        if self.use_rgb:
            assert rgb is not None and P_img_ego is not None
            B, V, C, H, W = rgb.shape
            f2d, c2d = self.img_enc(rgb.reshape(B * V, C, H, W))
            _, Cf, Hf, Wf = f2d.shape
            cam_vol = self.lifter(f2d.reshape(B, V, Cf, Hf, Wf), c2d.reshape(B, V, 1, Hf, Wf), P_img_ego)
            parts.append(cam_vol)
        else:
            assert lidar_list is not None
            B = len(lidar_list)

        if self.use_lidar:
            assert lidar_list is not None
            lc, lf = voxelize_point_batch(lidar_list, self.grid_shape, self.voxel_size, device, is_radar=False)
            ls1 = self.l_enc1(self.l_stem(spconv.SparseConvTensor(lf, lc, list(self.grid_shape), B)))
            ls2 = self.l_enc2(self.l_down2(ls1))
            d2 = ls2.dense()
            if d2.shape[2:] != self.half_shape:
                d2 = F.interpolate(d2, size=self.half_shape, mode="trilinear", align_corners=False)
            parts.append(d2)
            if need_skips:
                d1 = ls1.dense()
                ls3 = self.l_enc3(self.l_down3(ls2))
                d3 = ls3.dense()

        if self.use_radar and radar_list is not None:
            rc, rf = voxelize_point_batch(
                radar_list, self.grid_shape, self.voxel_size, device, is_radar=True, use_radar_dyn=False
            )
            rd = self.r_stem(spconv.SparseConvTensor(rf, rc, list(self.grid_shape), B)).dense()
            if rd.shape[2:] != self.half_shape:
                rd = F.interpolate(rd, size=self.half_shape, mode="trilinear", align_corners=False)
            parts.append(rd)

        mid = self.fuse(torch.cat(parts, dim=1) if len(parts) > 1 else parts[0])
        return mid, d1, d3


class Baseline4DNet(nn.Module):
    """Unified Phase 1 4D Baseline Network covering B1..B5."""

    def __init__(
        self,
        variant: str = "mm_rec_mem_4d",
        num_history: int = 3,
        base_ch: int = 32,
        cam_ch: int = 64,
        bptt_steps: int = 2,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        assert variant in ("naive_warp_4f", "vision_4d", "lidar_4d", "mm_rec_mem_4d", "dense_02_4d")
        self.variant = variant
        self.num_history = num_history
        self.bptt_steps = bptt_steps
        self.is_dense_02 = variant == "dense_02_4d"

        use_rgb = variant != "lidar_4d"
        use_lidar = variant != "vision_4d"
        use_radar = variant in ("naive_warp_4f", "mm_rec_mem_4d", "dense_02_4d")

        self.use_rgb = use_rgb
        self.use_lidar = use_lidar
        self.use_radar = use_radar

        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4  # 32, 64, 128
        self.half_shape = (GRID_04_SHAPE[0] // 2, GRID_04_SHAPE[1] // 2, (GRID_04_SHAPE[2] + 1) // 2)

        self.encoder = FrameEncoder3D(
            use_rgb=use_rgb,
            use_lidar=use_lidar,
            use_radar=use_radar,
            base_ch=base_ch,
            cam_ch=cam_ch,
            pretrained=pretrained,
        )

        # Temporal aggregation at 1/2 scale (96x64x19, c2=64)
        if variant == "naive_warp_4f":
            self.temp_fuse = DenseResBlock3D(c2 * (num_history + 1), c2)
        else:
            self.temp_gru = ConvGRUCell3D(c2, c2)

        # 3D U-Net Completion Decoder (1/2 -> 1/4 -> 1/2 -> 1/1 @ 0.4 m)
        self.down_bot = nn.Sequential(
            nn.Conv3d(c2, c3, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(c3),
            nn.ReLU(inplace=True),
            DenseResBlock3D(c3, c3),
        )
        bot_in = c3 * 2 if use_lidar else c3
        self.dec_bot = DenseResBlock3D(bot_in, c3)
        self.dec_mid = DenseResBlock3D(c3 + c2, c2)

        full_in = c2 + c1 if use_lidar else c2
        self.dec_full = DenseResBlock3D(full_in, c1)

        # Current 0.4 m occupancy head + 3D voxel flow head (always produced!)
        self.occ_head_04 = nn.Conv3d(c1, NUM_CLASSES, 1)
        self.flow_head_04 = nn.Sequential(
            nn.Conv3d(c1 + c2, c1, 3, padding=1, bias=False),
            nn.BatchNorm3d(c1),
            nn.ReLU(inplace=True),
            nn.Conv3d(c1, 3, 1),
        )

        # Generic 4-step ego-conditioned future forecaster (0.5..2.0 s @ 0.4 m)
        self.forecaster = GenericFutureForecaster(in_ch=c2, dec_ch=c1, num_classes=NUM_CLASSES, out_shape=GRID_04_SHAPE)

        # Dense 0.2 m upsampling head (ONLY for B5: dense_02_4d)
        if self.is_dense_02:
            self.dense_02_head = nn.Sequential(
                nn.ConvTranspose3d(c1, 24, kernel_size=2, stride=2, bias=False),
                nn.BatchNorm3d(24),
                nn.ReLU(inplace=True),
                nn.Conv3d(24, 24, 3, padding=1, bias=False),
                nn.BatchNorm3d(24),
                nn.ReLU(inplace=True),
                nn.Conv3d(24, NUM_CLASSES, 1),
            )

    def _slice_step_list(self, batch_seq: list[list[torch.Tensor]], t_idx: int) -> list[torch.Tensor]:
        return [sample_seq[t_idx] for sample_seq in batch_seq]

    def forward(self, batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
        # Sequence transforms: (B, T, 4, 4) where T = num_history + 1 (oldest -> newest)
        seq_T_cur_from_k = batch["seq_T_cur_from_k"].to(device, non_blocking=True)
        B, T = seq_T_cur_from_k.shape[:2]

        seq_rgb = batch["seq_rgb"].to(device, non_blocking=True) if self.use_rgb else None
        seq_P = batch["seq_P_img_ego"].to(device, non_blocking=True) if self.use_rgb else None
        seq_lidar = batch["seq_lidar"] if self.use_lidar else None
        seq_radar = batch["seq_radar"] if self.use_radar else None

        grad_start = max(0, T - self.bptt_steps)
        d1_cur, d3_cur = None, None
        m_prev_warped = None
        m_cur_raw = None

        if self.variant == "naive_warp_4f":
            warped_vols = []
            for ti in range(T):
                is_cur = (ti == T - 1)
                rgb_t = seq_rgb[:, ti] if seq_rgb is not None else None
                P_t = seq_P[:, ti] if seq_P is not None else None
                lid_t = self._slice_step_list(seq_lidar, ti) if seq_lidar is not None else None
                rad_t = self._slice_step_list(seq_radar, ti) if seq_radar is not None else None

                if ti < grad_start:
                    with torch.no_grad():
                        ft, _, _ = self.encoder(rgb_t, P_t, lid_t, rad_t, need_skips=False)
                else:
                    ft, d1_t, d3_t = self.encoder(rgb_t, P_t, lid_t, rad_t, need_skips=is_cur)
                    if is_cur:
                        d1_cur, d3_cur = d1_t, d3_t

                if not is_cur:
                    ft = warp_volume_3d(ft, seq_T_cur_from_k[:, ti])
                if ti == T - 2:
                    m_prev_warped = ft
                if is_cur:
                    m_cur_raw = ft
                warped_vols.append(ft)

            fused_mid = self.temp_fuse(torch.cat(warped_vols, dim=1))
        else:
            # Generic streaming ConvGRU memory (warp h_{t-1} -> ego_t step-by-step)
            h_mem = None
            for ti in range(T):
                is_cur = (ti == T - 1)
                rgb_t = seq_rgb[:, ti] if seq_rgb is not None else None
                P_t = seq_P[:, ti] if seq_P is not None else None
                lid_t = self._slice_step_list(seq_lidar, ti) if seq_lidar is not None else None
                rad_t = self._slice_step_list(seq_radar, ti) if seq_radar is not None else None

                if h_mem is not None:
                    # Relative ego transform from frame (ti-1) -> frame (ti)
                    T_cur_prev = seq_T_cur_from_k[:, ti - 1].float()
                    T_cur_now = seq_T_cur_from_k[:, ti].float()
                    T_now_prev = torch.bmm(torch.linalg.inv(T_cur_now), T_cur_prev)
                    h_mem = warp_volume_3d(h_mem, T_now_prev)

                if ti < grad_start:
                    with torch.no_grad():
                        ft, _, _ = self.encoder(rgb_t, P_t, lid_t, rad_t, need_skips=False)
                        h_mem = self.temp_gru(ft, h_mem)
                    h_mem = h_mem.detach()
                else:
                    ft, d1_t, d3_t = self.encoder(rgb_t, P_t, lid_t, rad_t, need_skips=is_cur)
                    if is_cur:
                        d1_cur, d3_cur = d1_t, d3_t
                        m_prev_warped = h_mem
                        m_cur_raw = ft
                    h_mem = self.temp_gru(ft, h_mem)

            fused_mid = h_mem

        # 3D U-Net Decoder
        bot_from_mid = self.down_bot(fused_mid)
        if self.use_lidar and d3_cur is not None:
            if d3_cur.shape[2:] != bot_from_mid.shape[2:]:
                d3_cur = F.interpolate(d3_cur, size=bot_from_mid.shape[2:], mode="trilinear", align_corners=False)
            bot = self.dec_bot(torch.cat([bot_from_mid, d3_cur], dim=1))
        else:
            bot = self.dec_bot(bot_from_mid)

        u2 = F.interpolate(bot, size=self.half_shape, mode="trilinear", align_corners=False)
        m2 = self.dec_mid(torch.cat([u2, fused_mid], dim=1))

        u1 = F.interpolate(m2, size=GRID_04_SHAPE, mode="trilinear", align_corners=False)
        if self.use_lidar and d1_cur is not None:
            m1 = self.dec_full(torch.cat([u1, d1_cur], dim=1))
        else:
            m1 = self.dec_full(u1)

        occ_logits_04 = self.occ_head_04(m1)

        # Temporal difference feature for 3D voxel flow head
        if m_prev_warped is not None and m_cur_raw is not None:
            diff_mid = m_cur_raw - m_prev_warped
        else:
            diff_mid = m2
        diff_full = F.interpolate(diff_mid, size=GRID_04_SHAPE, mode="trilinear", align_corners=False)
        flow_vel_04 = self.flow_head_04(torch.cat([m1, diff_full], dim=1))

        out: dict[str, Any] = {
            "occ_logits_04": occ_logits_04,
            "flow_vel_04": flow_vel_04,
        }

        if self.is_dense_02:
            out["occ_logits_02"] = self.dense_02_head(m1)

        if "future_T_h_from_cur" in batch:
            fut_T = batch["future_T_h_from_cur"].to(device, non_blocking=True)
            out["future_logits_04"] = self.forecaster(m2, fut_T)

        return out
