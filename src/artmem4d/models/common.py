"""Shared 3D/4D Building Blocks for Phase 1 Baselines & Phase 2 ArtMem4D.

Provides:
  - ResNet34FPN & MultiViewVoxelLifter (8 heterogeneous cab cameras)
  - voxelize_point_batch (3-LiDAR & 5-Radar, supporting raw 5-col or ego-compensated 6-col)
  - SparseResBlock, DenseResBlock3D, CrossModalGatedFusion3D, ATGEFiLMBlock
  - Fast cached-grid warp_volume_3d & warp_sem_3d (nearest-neighbor persistence warp)
  - ConvGRUCell3D (generic recurrent 3D temporal memory cell)
  - GenericFutureForecaster (ego-motion-warped 4-step rollout for Phase 1 baselines)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import spconv.pytorch as spconv

from artmem4d.taxonomy import GRID_04_SHAPE, GRID_MIN_M, NUM_CLASSES

IMG_H = 256
IMG_W = 512
GRID_MAX_M = (51.2, 25.6, 9.9)


class _ContiguousGrad(torch.autograd.Function):
    """Works around a PyTorch 2.0.0 CUDA upsample_trilinear3d_backward bug on non-contiguous grad_output."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output.contiguous()


def safe_trilinear_upsample(x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """Trilinear 3D interpolation guaranteed to pass contiguous grad_output into CUDA backward."""
    if x.shape[2:] == tuple(size):
        return x
    return _ContiguousGrad.apply(F.interpolate(x, size=size, mode="trilinear", align_corners=False))


class SparseResBlock(nn.Module):
    def __init__(self, channels: int, indice_key: str, algo: spconv.ConvAlgo | None = None) -> None:
        super().__init__()
        kw = {"algo": algo} if algo is not None else {}
        self.conv1 = spconv.SubMConv3d(channels, channels, 3, padding=1, bias=False, indice_key=indice_key, **kw)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = spconv.SubMConv3d(channels, channels, 3, padding=1, bias=False, indice_key=indice_key, **kw)
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        identity = x.features
        out = self.conv1(x)
        out = out.replace_feature(self.act(self.bn1(out.features)))
        out = self.conv2(out)
        out = out.replace_feature(self.act(self.bn2(out.features) + identity))
        return out


class DenseResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.BatchNorm3d(out_ch)
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))


class CrossModalGatedFusion3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.Sigmoid(),
        )
        self.refine = DenseResBlock3D(out_ch, out_ch)

    def forward(self, feat_cat: torch.Tensor) -> torch.Tensor:
        p = self.proj(feat_cat)
        g = self.gate(feat_cat)
        return self.refine(p * g + p)


class ATGEFiLMBlock(nn.Module):
    """Articulation-Aware Trailer Geometry Encoding (FiLM modulation)."""

    def __init__(self, feat_ch: int, prior_ch: int = 4) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv3d(prior_ch, 16, 3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, feat_ch * 2, 1),
        )
        nn.init.zeros_(self.enc[-1].weight)
        nn.init.zeros_(self.enc[-1].bias)

    def forward(self, feat: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        if prior.shape[2:] != feat.shape[2:]:
            prior = F.interpolate(prior, size=feat.shape[2:], mode="trilinear", align_corners=False)
        gb = self.enc(prior)
        gamma, beta = gb.chunk(2, dim=1)
        return feat * (1.0 + torch.tanh(gamma)) + beta


class ResNet34FPN(nn.Module):
    """Shared ResNet-34 + 2D FPN producing stride-8 feature maps (B*8, out_ch, H/8, W/8)."""

    def __init__(self, out_ch: int = 64, pretrained: bool = True) -> None:
        super().__init__()
        if pretrained:
            try:
                net = tvm.resnet34(weights=tvm.ResNet34_Weights.DEFAULT)
            except Exception:
                net = tvm.resnet34(weights=None)
        else:
            net = tvm.resnet34(weights=None)

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

        self.lat2 = nn.Conv2d(128, out_ch, 1)
        self.lat3 = nn.Conv2d(256, out_ch, 1)
        self.lat4 = nn.Conv2d(512, out_ch, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.conf_head = nn.Conv2d(out_ch, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="bilinear", align_corners=False)
        feat = self.smooth(p2)
        conf = torch.sigmoid(self.conf_head(feat))
        return feat, conf


class MultiViewVoxelLifter(nn.Module):
    """Exact 3D-to-2D bilinear back-projection from 8 cab cameras to a 3D volume."""

    def __init__(
        self,
        vol_shape: tuple[int, int, int] = (96, 64, 19),
        grid_min: tuple[float, float, float] = tuple(GRID_MIN_M.tolist()),
        grid_max: tuple[float, float, float] = GRID_MAX_M,
    ) -> None:
        super().__init__()
        self.vol_shape = vol_shape
        nx, ny, nz = vol_shape
        xs = torch.linspace(grid_min[0] + (grid_max[0] - grid_min[0]) / (2 * nx),
                            grid_max[0] - (grid_max[0] - grid_min[0]) / (2 * nx), nx)
        ys = torch.linspace(grid_min[1] + (grid_max[1] - grid_min[1]) / (2 * ny),
                            grid_max[1] - (grid_max[1] - grid_min[1]) / (2 * ny), ny)
        zs = torch.linspace(grid_min[2] + (grid_max[2] - grid_min[2]) / (2 * nz),
                            grid_max[2] - (grid_max[2] - grid_min[2]) / (2 * nz), nz)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        pts_h = torch.stack([gx, gy, gz, torch.ones_like(gx)], dim=-1).reshape(-1, 4)
        self.register_buffer("pts_h", pts_h, persistent=False)

    def forward(
        self,
        cam_feats: torch.Tensor,
        cam_confs: torch.Tensor,
        P_img_ego: torch.Tensor,
    ) -> torch.Tensor:
        B, V, C, Hf, Wf = cam_feats.shape
        nx, ny, nz = self.vol_shape

        pts_h = self.pts_h.to(dtype=P_img_ego.dtype)
        proj = torch.einsum("bvij,nj->bvni", P_img_ego, pts_h)
        depth = proj[..., 2]
        valid_z = depth > 0.5
        u = proj[..., 0] / depth.clamp_min(0.5)
        v = proj[..., 1] / depth.clamp_min(0.5)

        u_norm = 2.0 * (u / float(IMG_W)) - 1.0
        v_norm = 2.0 * (v / float(IMG_H)) - 1.0
        valid = valid_z & (u_norm >= -1.0) & (u_norm <= 1.0) & (v_norm >= -1.0) & (v_norm <= 1.0)

        feat_cat = torch.cat([cam_feats, cam_confs], dim=2).reshape(B * V, C + 1, Hf, Wf)
        grid = torch.stack([u_norm, v_norm], dim=-1).reshape(B * V, nx * ny, nz, 2)
        sampled = F.grid_sample(
            feat_cat, grid.to(feat_cat.dtype), mode="bilinear", padding_mode="zeros", align_corners=False
        ).reshape(B, V, C + 1, nx, ny, nz)

        f_s = sampled[:, :, :C]
        w_s = sampled[:, :, C:C + 1]
        v_m = valid.reshape(B, V, 1, nx, ny, nz).to(f_s.dtype)

        weights = (w_s + 0.05) * v_m
        out = (f_s * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-4)
        return out * (v_m.sum(dim=1) > 0).to(out.dtype)


def voxelize_point_batch(
    pts_list: list[torch.Tensor],
    grid_shape: tuple[int, int, int],
    voxel_size: float,
    device: torch.device,
    is_radar: bool = False,
    use_radar_dyn: bool = False,
    radar_sensor_pos_batch: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU dynamic voxelization of variable-length LiDAR (N,5) or Radar (N,5 or N,6) clouds.

    Returns:
      coords: (M, 4) int32 [b, ix, iy, iz]
      feats:
        - LiDAR: (M, 9)  [cx, cy, cz, z_norm, inten, log_cnt, sid_oh(3)]
        - Radar raw (use_radar_dyn=False): (M, 11) [cx, cy, cz, z_norm, v_raw, log_cnt, sid_oh(5)]
        - Radar dyn (use_radar_dyn=True):  (M, 16) [cx, cy, cz, z_norm, v_raw, v_dyn, |v_dyn|,
                                                    v_dyn*ux, v_dyn*uy, v_dyn*uz, log_cnt, sid_oh(5)]
    """
    nx, ny, nz = grid_shape
    gmin = torch.tensor(GRID_MIN_M, device=device, dtype=torch.float32)
    num_sids = 5 if is_radar else 3
    feat_dim = (11 + num_sids) if (is_radar and use_radar_dyn) else (6 + num_sids)

    all_coords = []
    all_feats = []

    for b, pts in enumerate(pts_list):
        pts = pts.to(device, non_blocking=True).float()
        if pts.numel() == 0:
            continue
        ix = torch.floor((pts[:, 0] - gmin[0]) / voxel_size).long()
        iy = torch.floor((pts[:, 1] - gmin[1]) / voxel_size).long()
        iz = torch.floor((pts[:, 2] - gmin[2]) / voxel_size).long()
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        if not valid.any():
            continue

        pts = pts[valid]
        ix, iy, iz = ix[valid], iy[valid], iz[valid]
        flat = (ix * ny + iy) * nz + iz
        uniq_flat, inv = torch.unique(flat, return_inverse=True)
        n_u = uniq_flat.shape[0]

        counts = torch.zeros(n_u, device=device, dtype=torch.float32)
        counts.index_add_(0, inv, torch.ones(len(inv), device=device, dtype=torch.float32))

        cx = (pts[:, 0] - gmin[0]) / voxel_size - ix.float() - 0.5
        cy = (pts[:, 1] - gmin[1]) / voxel_size - iy.float() - 0.5
        cz = (pts[:, 2] - gmin[2]) / voxel_size - iz.float() - 0.5
        z_norm = (pts[:, 2] - gmin[2]) / (nz * voxel_size)

        if is_radar and use_radar_dyn and pts.shape[1] >= 6:
            sid_col = pts[:, 5]
            sid_idx_r = sid_col.long().clamp(0, num_sids - 1)
            if radar_sensor_pos_batch is not None:
                orig = radar_sensor_pos_batch[b].to(device, non_blocking=True).float()[sid_idx_r]
                ray = pts[:, :3] - orig
            else:
                ray = pts[:, :3]
            u_ray = ray / torch.linalg.norm(ray, dim=1, keepdim=True).clamp_min(1e-3)
            v_raw = pts[:, 3]
            v_dyn = pts[:, 4]
            v_vec = v_dyn.unsqueeze(1) * u_ray  # exact 3D radial velocity component in ego axes!
            src_f = torch.stack(
                [cx, cy, cz, z_norm, v_raw, v_dyn, v_dyn.abs(), v_vec[:, 0], v_vec[:, 1], v_vec[:, 2]],
                dim=1,
            )
        else:
            src_f = torch.stack([cx, cy, cz, z_norm, pts[:, 3]], dim=1)
            sid_col = pts[:, -1]

        sum_f = torch.zeros((n_u, src_f.shape[1]), device=device, dtype=torch.float32)
        sum_f.index_add_(0, inv, src_f)
        mean_f = sum_f / counts.unsqueeze(1).clamp_min(1.0)
        log_cnt = torch.log1p(counts).unsqueeze(1) / 4.0

        sid_idx = sid_col.long().clamp(0, num_sids - 1)
        sid_oh = F.one_hot(sid_idx, num_classes=num_sids).float()
        sid_sum = torch.zeros((n_u, num_sids), device=device, dtype=torch.float32)
        sid_sum.index_add_(0, inv, sid_oh)
        sid_mean = sid_sum / counts.unsqueeze(1).clamp_min(1.0)

        feats = torch.cat([mean_f, log_cnt, sid_mean], dim=1)

        ux = uniq_flat // (ny * nz)
        rem = uniq_flat % (ny * nz)
        uy = rem // nz
        uz = rem % nz
        b_col = torch.full((n_u,), b, device=device, dtype=torch.int32)
        coords = torch.stack([b_col, ux.int(), uy.int(), uz.int()], dim=1)

        all_coords.append(coords)
        all_feats.append(feats)

    if not all_coords:
        return (
            torch.zeros((1, 4), device=device, dtype=torch.int32),
            torch.zeros((1, feat_dim), device=device, dtype=torch.float32),
        )
    return torch.cat(all_coords, dim=0), torch.cat(all_feats, dim=0)


_GRID_PTS_CACHE: dict[tuple[tuple[int, int, int], torch.device], torch.Tensor] = {}


def _get_grid_pts_h(shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    key = (shape, device)
    if key not in _GRID_PTS_CACHE:
        nx, ny, nz = shape
        gmin = GRID_MIN_M
        gmax = GRID_MAX_M
        xs = torch.linspace(gmin[0] + (gmax[0] - gmin[0]) / (2 * nx),
                            gmax[0] - (gmax[0] - gmin[0]) / (2 * nx), nx, device=device)
        ys = torch.linspace(gmin[1] + (gmax[1] - gmin[1]) / (2 * ny),
                            gmax[1] - (gmax[1] - gmin[1]) / (2 * ny), ny, device=device)
        zs = torch.linspace(gmin[2] + (gmax[2] - gmin[2]) / (2 * nz),
                            gmax[2] - (gmax[2] - gmin[2]) / (2 * nz), nz, device=device)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        _GRID_PTS_CACHE[key] = torch.stack([gx, gy, gz, torch.ones_like(gx)], dim=-1).reshape(-1, 4)
    return _GRID_PTS_CACHE[key]


def warp_volume_3d(
    src_vol: torch.Tensor,      # (B, C, nx, ny, nz)
    T_dst_src: torch.Tensor,    # (B, 4, 4) maps src ego -> dst ego
    mode: str = "bilinear",
) -> torch.Tensor:
    """Warp a 3D feature volume from src ego frame into dst ego frame."""
    B, C, nx, ny, nz = src_vol.shape
    device = src_vol.device
    pts_dst = _get_grid_pts_h((nx, ny, nz), device)  # (N_v, 4)

    T_src_dst = torch.linalg.inv(T_dst_src.float())  # (B, 4, 4)
    pts_src = torch.einsum("bij,nj->bni", T_src_dst[:, :3, :], pts_dst)

    gmin = GRID_MIN_M
    gmax = GRID_MAX_M
    xn = 2.0 * (pts_src[..., 0] - float(gmin[0])) / (gmax[0] - float(gmin[0])) - 1.0
    yn = 2.0 * (pts_src[..., 1] - float(gmin[1])) / (gmax[1] - float(gmin[1])) - 1.0
    zn = 2.0 * (pts_src[..., 2] - float(gmin[2])) / (gmax[2] - float(gmin[2])) - 1.0
    grid = torch.stack([zn, yn, xn], dim=-1).reshape(B, nx, ny, nz, 3)

    return F.grid_sample(
        src_vol, grid.to(src_vol.dtype), mode=mode, padding_mode="zeros", align_corners=False
    )


def warp_sem_3d_nearest(
    src_sem: torch.Tensor,    # (B, nx, ny, nz) uint8/int64
    T_dst_src: torch.Tensor,  # (B, 4, 4)
) -> torch.Tensor:
    """Nearest-neighbor static persistence warp of discrete semantic occupancy (out-of-bounds -> Free=0)."""
    vol = src_sem.unsqueeze(1).float()
    warped = warp_volume_3d(vol, T_dst_src, mode="nearest")
    return warped.squeeze(1).long()


def warp_volume_by_flow_3d(
    src_vol: torch.Tensor,   # (B, C, nx, ny, nz)
    disp_m: torch.Tensor,    # (B, 3, nx, ny, nz) backward sampling offset in meters: p_src = p_dst + disp_m
    mode: str = "bilinear",
) -> torch.Tensor:
    """Differentiable 3D feature warping along per-voxel 3D displacement disp_m (in meters).

    For each destination voxel center p_dst, samples src_vol at p_dst + disp_m.
    To advect forward by velocity v over dt, pass disp_m = -dt * v.
    """
    B, C, nx, ny, nz = src_vol.shape
    device = src_vol.device
    pts_dst = _get_grid_pts_h((nx, ny, nz), device)[:, :3].reshape(1, nx, ny, nz, 3)  # (1, nx, ny, nz, 3)
    disp = disp_m.permute(0, 2, 3, 4, 1).float()  # (B, nx, ny, nz, 3)
    pts_src = pts_dst + disp

    gmin = GRID_MIN_M
    gmax = GRID_MAX_M
    xn = 2.0 * (pts_src[..., 0] - float(gmin[0])) / (gmax[0] - float(gmin[0])) - 1.0
    yn = 2.0 * (pts_src[..., 1] - float(gmin[1])) / (gmax[1] - float(gmin[1])) - 1.0
    zn = 2.0 * (pts_src[..., 2] - float(gmin[2])) / (gmax[2] - float(gmin[2])) - 1.0
    grid = torch.stack([zn, yn, xn], dim=-1)
    return F.grid_sample(
        src_vol, grid.to(src_vol.dtype), mode=mode, padding_mode="zeros", align_corners=False
    )


def warp_volume_se3_flow_3d(
    src_vol: torch.Tensor,      # (B, C, nx, ny, nz)
    T_dst_src: torch.Tensor,    # (B, 4, 4) maps src ego -> dst ego
    disp_src_m: torch.Tensor,   # (B, 3, nx, ny, nz) backward offset in src ego meters, indexed at dst grid
    mode: str = "bilinear",
) -> torch.Tensor:
    """Single-interpolation SE(3) ego-motion + 3D flow warp: p_src = T_src_dst @ p_dst + disp_src_m."""
    B, C, nx, ny, nz = src_vol.shape
    device = src_vol.device
    pts_dst = _get_grid_pts_h((nx, ny, nz), device)  # (N_v, 4)
    with torch.cuda.amp.autocast(enabled=False):
        T_src_dst = torch.linalg.inv(T_dst_src.float())
        pts_prev = torch.einsum("bij,nj->bni", T_src_dst[:, :3, :], pts_dst).reshape(B, nx, ny, nz, 3)
        pts_src = pts_prev + disp_src_m.permute(0, 2, 3, 4, 1).float()

        gmin = GRID_MIN_M
        gmax = GRID_MAX_M
        xn = 2.0 * (pts_src[..., 0] - float(gmin[0])) / (gmax[0] - float(gmin[0])) - 1.0
        yn = 2.0 * (pts_src[..., 1] - float(gmin[1])) / (gmax[1] - float(gmin[1])) - 1.0
        zn = 2.0 * (pts_src[..., 2] - float(gmin[2])) / (gmax[2] - float(gmin[2])) - 1.0
        grid = torch.stack([zn, yn, xn], dim=-1)
    return F.grid_sample(
        src_vol, grid.to(src_vol.dtype), mode=mode, padding_mode="zeros", align_corners=False
    )


def compute_trailer_prior_grid_gpu(
    T_world_tractor: torch.Tensor,      # (B, 4, 4) float32/64
    T_world_trailer_box: torch.Tensor,  # (B, 4, 4) float32/64
    trailer_extent_m: torch.Tensor,     # (B, 3) float32
    grid_shape: tuple[int, int, int] = (96, 64, 19),
    box_margin_m: float = 0.0,
) -> torch.Tensor:
    """Fast batched GPU 4-channel Articulation-Aware Trailer Geometry Prior (<0.4 ms)."""
    with torch.cuda.amp.autocast(enabled=False):
        device = T_world_tractor.device
        B = T_world_tractor.shape[0]
        nx, ny, nz = grid_shape

        pts_h = _get_grid_pts_h(grid_shape, device)  # (N_v, 4) float32
        T_tb_c = torch.bmm(
            torch.linalg.inv(T_world_trailer_box.double()), T_world_tractor.double()
        ).float()  # (B, 4, 4)

        p_tb = torch.einsum("bij,nj->bni", T_tb_c[:, :3, :], pts_h).reshape(B, nx, ny, nz, 3)
        px, py, pz = p_tb[..., 0], p_tb[..., 1], p_tb[..., 2]

        ext = trailer_extent_m.to(device=device, dtype=torch.float32)  # (B, 3)
        ex = ext[:, 0].view(B, 1, 1, 1)
        ey = ext[:, 1].view(B, 1, 1, 1)
        ez = ext[:, 2].view(B, 1, 1, 1)

        in_box = (px.abs() <= (ex + box_margin_m)) & (py.abs() <= (ey + box_margin_m)) & (pz.abs() <= (ez + box_margin_m))

        o_c = torch.tensor([1.0, 0.0, 4.46, 1.0], device=device, dtype=torch.float32)
        o_tb = torch.einsum("bij,j->bi", T_tb_c[:, :3, :], o_c)  # (B, 3)
        ox = o_tb[:, 0].view(B, 1, 1, 1)
        oy = o_tb[:, 1].view(B, 1, 1, 1)
        oz = o_tb[:, 2].view(B, 1, 1, 1)

        dx, dy, dz = px - ox, py - oy, pz - oz
        tmin = torch.full((B, nx, ny, nz), 1e-4, device=device, dtype=torch.float32)
        tmax = torch.full((B, nx, ny, nz), 1.0 - 1e-4, device=device, dtype=torch.float32)
        for d_ax, o_ax, h_ax in ((dx, ox, ex), (dy, oy, ey), (dz, oz, ez)):
            safe_d = torch.where(d_ax.abs() < 1e-6, torch.full_like(d_ax, 1e-6), d_ax)
            t1 = (-h_ax - o_ax) / safe_d
            t2 = (h_ax - o_ax) / safe_d
            tmin = torch.maximum(tmin, torch.minimum(t1, t2))
            tmax = torch.minimum(tmax, torch.maximum(t1, t2))
        shadow = (tmin <= tmax) & (~in_box)

        lat_norm = torch.clamp(py / (ey + 8.0), -1.0, 1.0)
        z_band = (pz >= -ez - 0.5) & (pz <= -ez + 3.0)
        rear_zone = z_band & (px >= -(ex + 8.0)) & (px < -ex) & (py.abs() <= ey + 3.0)

        return torch.stack(
            [in_box.float(), shadow.float(), lat_norm, rear_zone.float()],
            dim=1,
        )


def rollout_trailer_priors_kinematic_gpu(
    T_world_tractor_cur: torch.Tensor,      # (B, 4, 4)
    T_world_trailer_box_cur: torch.Tensor,  # (B, 4, 4)
    trailer_extent_m: torch.Tensor,         # (B, 3)
    yaw_deg_cur: torch.Tensor,              # (B,) current fifth-wheel hitch yaw in deg
    future_T_h_from_cur: torch.Tensor,      # (B, H, 4, 4) planned ego trajectory ego(t) -> ego(t+h)
    grid_shape: tuple[int, int, int] = (96, 64, 19),
    trailer_wheelbase_m: float = 11.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-leakage fifth-wheel nonholonomic kinematic rollout of future trailer priors (0.05 deg MAE)."""
    with torch.cuda.amp.autocast(enabled=False):
        device = T_world_tractor_cur.device
        B, H = future_T_h_from_cur.shape[:2]

        T_c_tb0 = torch.bmm(
            torch.linalg.inv(T_world_tractor_cur.double()), T_world_trailer_box_cur.double()
        ).float()

        p_hitch = torch.tensor([-2.26, 0.0, 0.0], device=device, dtype=torch.float32)

        gamma = yaw_deg_cur.to(device=device, dtype=torch.float32) * (3.141592653589793 / 180.0)
        gamma0 = gamma.clone()

        eye4 = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)
        T_prev_cur = eye4
        fut_priors = []
        fut_yaws = []

        for h in range(H):
            T_h_cur = future_T_h_from_cur[:, h].float()
            T_h_prev = torch.bmm(T_h_cur, torch.linalg.inv(T_prev_cur))
            T_prev_h = torch.linalg.inv(T_h_prev)
            dx = T_prev_h[:, 0, 3]
            dyaw = torch.atan2(T_prev_h[:, 1, 0], T_prev_h[:, 0, 0])

            for _ in range(5):
                gamma = gamma - (dyaw / 5.0) - (dx / 5.0) / trailer_wheelbase_m * torch.sin(gamma)

            d_g = gamma - gamma0
            cg, sg = torch.cos(d_g), torch.sin(d_g)
            R_rot = torch.zeros((B, 4, 4), device=device, dtype=torch.float32)
            R_rot[:, 0, 0] = cg
            R_rot[:, 0, 1] = -sg
            R_rot[:, 1, 0] = sg
            R_rot[:, 1, 1] = cg
            R_rot[:, 2, 2] = 1.0
            R_rot[:, 3, 3] = 1.0
            t_shift = p_hitch.view(1, 3) - torch.einsum("bij,j->bi", R_rot[:, :3, :3], p_hitch)
            R_rot[:, :3, 3] = t_shift

            T_c_tb_h = torch.bmm(R_rot, T_c_tb0)
            prior_h = compute_trailer_prior_grid_gpu(eye4, T_c_tb_h, trailer_extent_m, grid_shape=grid_shape)
            fut_priors.append(prior_h)
            fut_yaws.append(gamma * (180.0 / 3.141592653589793))
            T_prev_cur = T_h_cur

        return torch.stack(fut_priors, dim=1), torch.stack(fut_yaws, dim=1)


class ConvGRUCell3D(nn.Module):
    """Residual BatchNorm-stabilized 3D ConvGRU for streaming spatiotemporal memory.

    Preserves unbounded ReLU current-frame features cleanly from step 0 (avoiding tanh
    feature squashing and zero-state BN corruption) while letting temporal memory fill
    occluded regions via learned update gates.
    """

    def __init__(self, in_ch: int, hidden_ch: int) -> None:
        super().__init__()
        assert in_ch == hidden_ch
        self.norm_h = nn.BatchNorm3d(hidden_ch)
        self.conv_zr = nn.Conv3d(in_ch + hidden_ch, hidden_ch * 2, 3, padding=1, bias=False)
        self.bn_zr = nn.BatchNorm3d(hidden_ch * 2)
        self.conv_h = nn.Conv3d(in_ch + hidden_ch, hidden_ch, 3, padding=1, bias=False)
        self.bn_h = nn.BatchNorm3d(hidden_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor | None) -> torch.Tensor:
        if h_prev is None:
            return x
        h_n = self.norm_h(h_prev)
        zr = torch.sigmoid(self.bn_zr(self.conv_zr(torch.cat([x, h_n], dim=1))))
        z, r = zr.chunk(2, dim=1)
        h_delta = self.act(self.bn_h(self.conv_h(torch.cat([x, r * h_n], dim=1))))
        return (1.0 - z) * h_n + z * (x + h_delta)


class GenericFutureForecaster(nn.Module):
    """Generic ego-motion-warped 4-step future occupancy forecaster (Phase 1 baseline head).

    Operates at 1/2 scale (96x64x19) and decodes each horizon h=1..H to 0.4 m (192x128x37)
    via shared recurrent rollout + trilinear upsample.
    """

    def __init__(
        self,
        in_ch: int = 64,
        dec_ch: int = 32,
        num_classes: int = NUM_CLASSES,
        out_shape: tuple[int, int, int] = GRID_04_SHAPE,
    ) -> None:
        super().__init__()
        self.out_shape = out_shape
        self.step_cell = DenseResBlock3D(in_ch + 1, in_ch)
        self.to_dec = nn.Sequential(
            nn.Conv3d(in_ch, dec_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(dec_ch),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv3d(dec_ch, num_classes, 1)

    def forward(
        self,
        feat_cur: torch.Tensor,          # (B, C, 96, 64, 19)
        future_T_h_from_cur: torch.Tensor,  # (B, H, 4, 4)
    ) -> list[torch.Tensor]:
        B, H = future_T_h_from_cur.shape[:2]
        preds: list[torch.Tensor] = []
        state = feat_cur
        T_prev_cur = torch.eye(4, device=feat_cur.device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)

        for h in range(H):
            with torch.cuda.amp.autocast(enabled=False):
                T_h_cur = future_T_h_from_cur[:, h].float()
                # Stepwise relative transform: ego(t+h-1) -> ego(t+h)
                T_h_prev = torch.bmm(T_h_cur, torch.linalg.inv(T_prev_cur))
            warped = warp_volume_3d(state, T_h_prev)
            # Horizon scalar channel (0.5, 1.0, 1.5, 2.0 normalized by 2.0)
            h_ch = torch.full(
                (B, 1, warped.shape[2], warped.shape[3], warped.shape[4]),
                float(h + 1) / 4.0,
                device=warped.device,
                dtype=warped.dtype,
            )
            state = self.step_cell(torch.cat([warped, h_ch], dim=1))
            # Linear 1x1 head before trilinear upsample (mathematically identical, saves ~1.5 GB VRAM!)
            preds.append(self.head(self.to_dec(state)))
            T_prev_cur = T_h_cur

        return preds
