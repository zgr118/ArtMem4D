"""Fast Vectorized Evaluator for Phase 3 Occ3D-nuScenes 4D Forecasting & Occlusion Validation."""

from __future__ import annotations

from typing import Any

import numpy as np

from artmem4d.nuscenes.dataset_nusc_4d import (
    NUSC_CLASS_NAMES,
    NUSC_FG_CLASSES,
    NUSC_FREE_CLASS,
    NUSC_NUM_CLASSES,
    rear_sector_mask_ego,
)


def _cm_to_metrics(cm: np.ndarray) -> dict[str, Any]:
    C = NUSC_NUM_CLASSES
    ious = {}
    fg_vals = []
    all_vals = []
    for c in range(C):
        if c == NUSC_FREE_CLASS:
            continue
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        denom = tp + fp + fn
        iou = (100.0 * tp / denom) if denom > 0 else 0.0
        ious[NUSC_CLASS_NAMES[c]] = round(iou, 2)
        all_vals.append(iou)
        if c in NUSC_FG_CLASSES:
            fg_vals.append(iou)

    # Binary Geo IoU (occupied != 17 vs free == 17)
    occ_idx = [c for c in range(C) if c != NUSC_FREE_CLASS]
    tp_g = float(cm[np.ix_(occ_idx, occ_idx)].sum())
    fn_g = float(cm[occ_idx, NUSC_FREE_CLASS].sum())
    fp_g = float(cm[NUSC_FREE_CLASS, occ_idx].sum())
    geo_iou = 100.0 * tp_g / max(tp_g + fp_g + fn_g, 1.0)

    return {
        "geo_iou": round(geo_iou, 2),
        "sem_miou": round(float(np.mean(all_vals)), 2),
        "fg_miou": round(float(np.mean(fg_vals)), 2),
        "per_class_iou": ious,
    }


def _add_cm(cm: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> None:
    idx = gt.astype(np.int64) * NUSC_NUM_CLASSES + pred.astype(np.int64)
    cm += np.bincount(idx, minlength=NUSC_NUM_CLASSES * NUSC_NUM_CLASSES).reshape(NUSC_NUM_CLASSES, NUSC_NUM_CLASSES)


class Occ3DNuScenes4DEvaluator:
    def __init__(self, num_future: int = 4) -> None:
        self.num_future = num_future
        self.cm_cam = np.zeros((NUSC_NUM_CLASSES, NUSC_NUM_CLASSES), dtype=np.int64)
        self.cm_all = np.zeros((NUSC_NUM_CLASSES, NUSC_NUM_CLASSES), dtype=np.int64)
        self.cm_rear_cam = np.zeros((NUSC_NUM_CLASSES, NUSC_NUM_CLASSES), dtype=np.int64)
        self.cm_fut = [np.zeros((NUSC_NUM_CLASSES, NUSC_NUM_CLASSES), dtype=np.int64) for _ in range(num_future)]
        self.rear_mask = rear_sector_mask_ego()

        self.mov_epe_sum = 0.0
        self.mov_cnt = 0
        self.stat_epe_sum = 0.0
        self.stat_cnt = 0
        self.class_epe_sum = {c: 0.0 for c in NUSC_FG_CLASSES}
        self.class_epe_cnt = {c: 0 for c in NUSC_FG_CLASSES}
        self.lat_ms: list[float] = []
        self.peak_vram_gb = 0.0
        self.num_frames = 0

    def record_runtime(self, ms_per_frame: float, peak_gb: float) -> None:
        self.lat_ms.append(float(ms_per_frame))
        self.peak_vram_gb = max(self.peak_vram_gb, float(peak_gb))

    def update(
        self,
        pred_sem: np.ndarray,
        gt_sem: np.ndarray,
        mask_cam: np.ndarray,
        pred_flow: np.ndarray | None = None,
        gt_flow: np.ndarray | None = None,
        flow_valid: np.ndarray | None = None,
        fut_preds: list[np.ndarray] | None = None,
        fut_gts: np.ndarray | None = None,
        fut_masks: np.ndarray | None = None,
    ) -> None:
        self.num_frames += 1
        _add_cm(self.cm_all, gt_sem.reshape(-1), pred_sem.reshape(-1))
        if mask_cam.any():
            _add_cm(self.cm_cam, gt_sem[mask_cam], pred_sem[mask_cam])
            rc = mask_cam & self.rear_mask
            if rc.any():
                _add_cm(self.cm_rear_cam, gt_sem[rc], pred_sem[rc])

        if pred_flow is not None and gt_flow is not None and flow_valid is not None and flow_valid.any():
            pf = pred_flow[flow_valid]
            gf = gt_flow[flow_valid]
            sg = gt_sem[flow_valid]
            epe = np.linalg.norm(pf - gf, axis=-1)
            spd = np.linalg.norm(gf, axis=-1)
            is_fg = np.isin(sg, NUSC_FG_CLASSES)
            is_mov = is_fg & (spd > 0.3)
            is_stat = ~is_fg
            if is_mov.any():
                self.mov_epe_sum += float(epe[is_mov].sum())
                self.mov_cnt += int(is_mov.sum())
            if is_stat.any():
                self.stat_epe_sum += float(epe[is_stat].sum())
                self.stat_cnt += int(is_stat.sum())
            for c in NUSC_FG_CLASSES:
                mc = (sg == c)
                if mc.any():
                    self.class_epe_sum[c] += float(epe[mc].sum())
                    self.class_epe_cnt[c] += int(mc.sum())

        if fut_preds is not None and fut_gts is not None and fut_masks is not None:
            for h in range(min(self.num_future, len(fut_preds))):
                mh = fut_masks[h]
                if mh.any():
                    _add_cm(self.cm_fut[h], fut_gts[h][mh], fut_preds[h][mh])

    def summarize(self) -> dict[str, Any]:
        fut_dict = {}
        fut_mious = []
        for h in range(self.num_future):
            key = f"t+{(h + 1) * 0.5:.1f}s"
            m = _cm_to_metrics(self.cm_fut[h])
            fut_dict[key] = m
            fut_mious.append(m["sem_miou"])
        fut_dict["avg_future"] = {"sem_miou": round(float(np.mean(fut_mious)), 2)}

        cls_aves = [self.class_epe_sum[c] / self.class_epe_cnt[c] for c in NUSC_FG_CLASSES if self.class_epe_cnt[c] > 0]
        return {
            "num_frames": self.num_frames,
            "official_cam_mask": _cm_to_metrics(self.cm_cam),
            "all_voxels": _cm_to_metrics(self.cm_all),
            "rear_sector_cam_mask": _cm_to_metrics(self.cm_rear_cam),
            "future_forecasting": fut_dict,
            "flow_3d": {
                "moving_fg_epe_mps": round(self.mov_epe_sum / max(self.mov_cnt, 1), 4),
                "static_epe_mps": round(self.stat_epe_sum / max(self.stat_cnt, 1), 4),
                "mAVE_fg_mps": round(float(np.mean(cls_aves)) if cls_aves else 0.0, 4),
            },
            "runtime": {
                "mean_ms": round(float(np.mean(self.lat_ms)), 2) if self.lat_ms else 0.0,
                "peak_vram_gb": round(self.peak_vram_gb, 3),
            },
        }
