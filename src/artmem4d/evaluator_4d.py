"""Unified 4D Occupancy, Flow, Forecasting & Panoptic Evaluator for ArtMem4D (HaulRig3D-4D).

Vectorized, memory-lean streaming evaluator backward-compatible with the 2 Hz anchor cache's HaulRig3DEvaluator
and extended with:
  1. ArtMem4D Temporal-Memory Provenance Slices (cab_direct, shadow_recoverable_1_5s/2_5s, shadow_persistent)
  2. Trailer-Ghosting Diagnostic Metric (FP occ / HeavyVehicle rate in swept-free space of t-1 trailer OBB)
  3. 3D Voxel Scene Flow Metrics (EPE all/static/thing/moving, mAVE, Acc5, Acc10, CosSim, disp05 EPE)
  4. 4D Future Occupancy Forecasting Metrics (t+0.5, 1.0, 1.5, 2.0 s + average)
  5. 3D Panoptic Occupancy (PQ, SQ, RQ, PQ_th, PQ_st) & 4D Video Panoptic Quality (VPQ @ W=2, W=4)
  6. Inference Latency (ms / FPS) & Peak VRAM (GB)
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

from artmem4d.taxonomy import (
    BACKGROUND_CLASSES,
    CLASS_NAMES,
    FOREGROUND_CLASSES,
    FREE_CLASS,
    GRID_02_SHAPE,
    GRID_02_VOXEL_M,
    GRID_04_SHAPE,
    GRID_04_VOXEL_M,
    GRID_MIN_M,
    IGNORE_INDEX,
    MISSING_INSTANCE_ID,
    NUM_CLASSES,
    THING_CLASSES,
)

STUFF_CLASSES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13]

WEATHER_GROUP_MAP = {
    "day_clear": "clear_overcast",
    "day_overcast": "clear_overcast",
    "dawn_dusk": "dawn_dusk",
    "day_rain_wet": "rain_fog",
    "day_fog": "rain_fog",
    "night_dry": "night",
    "night_rain_wet": "night",
}


def _cm_from_pair(pair_idx: np.ndarray) -> np.ndarray:
    if len(pair_idx) == 0:
        return np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    return np.bincount(pair_idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)


class ConfusionAccumulator:
    """Fast 14x14 confusion matrix accumulator (0=Free, 1..13=Semantic)."""

    def __init__(self) -> None:
        self.cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    def add_cm(self, cm_frame: np.ndarray) -> None:
        self.cm += cm_frame

    def update_pairs(self, pair_idx: np.ndarray) -> None:
        if len(pair_idx) > 0:
            self.cm += np.bincount(pair_idx, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

    def update(self, gt: np.ndarray, pred: np.ndarray, mask: np.ndarray | None = None) -> None:
        if mask is not None:
            valid = mask & (gt != IGNORE_INDEX)
        else:
            valid = gt != IGNORE_INDEX
        if not np.any(valid):
            return
        g = gt[valid].astype(np.int32)
        p = pred[valid].astype(np.int32)
        self.cm += np.bincount(g * NUM_CLASSES + p, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

    def compute(self) -> dict[str, Any]:
        cm = self.cm
        total = int(cm.sum())
        if total == 0:
            return {"total_voxels": 0, "geo_iou": 0.0, "sem_miou": 0.0}

        tp_occ = int(cm[1:, 1:].sum())
        fn_occ = int(cm[1:, 0].sum())
        fp_occ = int(cm[0, 1:].sum())
        gt_occ = tp_occ + fn_occ
        geo_iou = tp_occ / max(tp_occ + fp_occ + fn_occ, 1) * 100.0
        geo_recall = tp_occ / max(gt_occ, 1) * 100.0
        geo_prec = tp_occ / max(tp_occ + fp_occ, 1) * 100.0

        per_class_iou: dict[str, float | None] = {}
        per_class_recall: dict[str, float | None] = {}
        per_class_gt: dict[str, int] = {}
        valid_ious, fg_ious, bg_ious = [], [], []

        for c in range(1, NUM_CLASSES):
            tp = int(cm[c, c])
            gt_c = int(cm[c, :].sum())
            pred_c = int(cm[:, c].sum())
            denom = gt_c + pred_c - tp
            per_class_gt[CLASS_NAMES[c]] = gt_c
            if gt_c > 0:
                iou = tp / max(denom, 1) * 100.0
                rec = tp / gt_c * 100.0
                per_class_iou[CLASS_NAMES[c]] = round(iou, 2)
                per_class_recall[CLASS_NAMES[c]] = round(rec, 2)
                valid_ious.append(iou)
                if c in FOREGROUND_CLASSES:
                    fg_ious.append(iou)
                elif c in BACKGROUND_CLASSES:
                    bg_ious.append(iou)
            else:
                per_class_iou[CLASS_NAMES[c]] = None
                per_class_recall[CLASS_NAMES[c]] = None

        sem_acc_occ = int(np.trace(cm[1:, 1:])) / max(gt_occ, 1) * 100.0
        return {
            "total_voxels": total,
            "gt_occ_voxels": gt_occ,
            "geo_iou": round(geo_iou, 2),
            "geo_recall": round(geo_recall, 2),
            "geo_precision": round(geo_prec, 2),
            "sem_miou": round(float(np.mean(valid_ious)) if valid_ious else 0.0, 2),
            "fg_miou": round(float(np.mean(fg_ious)) if fg_ious else 0.0, 2),
            "bg_miou": round(float(np.mean(bg_ious)) if bg_ious else 0.0, 2),
            "occ_sem_acc": round(sem_acc_occ, 2),
            "per_class_iou": per_class_iou,
            "per_class_recall": per_class_recall,
            "per_class_gt": per_class_gt,
        }


class FlowAccumulator:
    """Streaming 3D voxel flow accumulator (EPE, RMSE, mAVE, Acc5, Acc10, CosSim)."""

    def __init__(self, moving_thresh_mps: float = 0.3) -> None:
        self.moving_thresh = moving_thresh_mps
        self.buckets: dict[str, dict[str, float]] = defaultdict(
            lambda: {"n": 0.0, "epe_sum": 0.0, "sq_sum": 0.0, "acc5": 0.0, "acc10": 0.0, "cos_sum": 0.0}
        )
        self.per_thing: dict[int, dict[str, float]] = {
            c: {"n": 0.0, "epe_sum": 0.0, "mov_n": 0.0, "mov_epe_sum": 0.0}
            for c in THING_CLASSES
        }
        self.disp05_all = {"n": 0.0, "epe_sum": 0.0}
        self.disp05_mov = {"n": 0.0, "epe_sum": 0.0}

    def _add_bucket(self, name: str, err: np.ndarray, gt_norm: np.ndarray, pred_v: np.ndarray, gt_v: np.ndarray) -> None:
        if len(err) == 0:
            return
        b = self.buckets[name]
        b["n"] += float(len(err))
        b["epe_sum"] += float(err.sum())
        b["sq_sum"] += float((err * err).sum())
        rel = err / np.maximum(gt_norm, 1e-6)
        b["acc5"] += float(((err < 0.05) | (rel < 0.05)).sum())
        b["acc10"] += float(((err < 0.10) | (rel < 0.10)).sum())
        pred_norm = np.linalg.norm(pred_v, axis=1)
        denom = np.maximum(gt_norm * pred_norm, 1e-6)
        cos = np.sum(pred_v * gt_v, axis=1) / denom
        b["cos_sum"] += float(np.clip(cos, -1.0, 1.0).sum())

    def update(
        self,
        gt_sem: np.ndarray,
        gt_flow: np.ndarray,
        pred_flow: np.ndarray,
        flow_valid: np.ndarray,
        gt_disp05: np.ndarray | None = None,
        pred_disp05: np.ndarray | None = None,
        disp05_valid: np.ndarray | None = None,
    ) -> None:
        sem_f = gt_sem.reshape(-1)
        fv_f = flow_valid.reshape(-1).astype(bool)
        occ_m = (sem_f != IGNORE_INDEX) & (sem_f != FREE_CLASS) & fv_f
        if not np.any(occ_m):
            return

        g_v = gt_flow.reshape(-1, 3)[occ_m].astype(np.float64)
        p_v = pred_flow.reshape(-1, 3)[occ_m].astype(np.float64)
        s_o = sem_f[occ_m]

        err = np.linalg.norm(p_v - g_v, axis=1)
        g_norm = np.linalg.norm(g_v, axis=1)

        self._add_bucket("all_occ", err, g_norm, p_v, g_v)

        is_thing = (s_o >= 10) & (s_o <= 12)
        is_static = ~is_thing
        is_mov = is_thing & (g_norm > self.moving_thresh)

        if np.any(is_static):
            self._add_bucket("static_bg", err[is_static], g_norm[is_static], p_v[is_static], g_v[is_static])
        if np.any(is_thing):
            self._add_bucket("thing_all", err[is_thing], g_norm[is_thing], p_v[is_thing], g_v[is_thing])
        if np.any(is_mov):
            self._add_bucket("moving_thing", err[is_mov], g_norm[is_mov], p_v[is_mov], g_v[is_mov])

        for c in THING_CLASSES:
            cm = s_o == c
            if np.any(cm):
                self.per_thing[c]["n"] += float(cm.sum())
                self.per_thing[c]["epe_sum"] += float(err[cm].sum())
                cmm = cm & (g_norm > self.moving_thresh)
                if np.any(cmm):
                    self.per_thing[c]["mov_n"] += float(cmm.sum())
                    self.per_thing[c]["mov_epe_sum"] += float(err[cmm].sum())

        if gt_disp05 is not None and pred_disp05 is not None and disp05_valid is not None:
            dv_f = disp05_valid.reshape(-1).astype(bool)
            dm = (sem_f != IGNORE_INDEX) & (sem_f != FREE_CLASS) & dv_f
            if np.any(dm):
                gd = gt_disp05.reshape(-1, 3)[dm].astype(np.float64)
                pd = pred_disp05.reshape(-1, 3)[dm].astype(np.float64)
                derr = np.linalg.norm(pd - gd, axis=1)
                self.disp05_all["n"] += float(len(derr))
                self.disp05_all["epe_sum"] += float(derr.sum())
                d_s = sem_f[dm]
                dmov = (d_s >= 10) & (d_s <= 12) & (np.linalg.norm(gd, axis=1) > 0.15)
                if np.any(dmov):
                    self.disp05_mov["n"] += float(dmov.sum())
                    self.disp05_mov["epe_sum"] += float(derr[dmov].sum())

    def compute(self) -> dict[str, Any]:
        if self.buckets["all_occ"]["n"] == 0:
            return {"evaluated": False}

        def _fmt(b: dict[str, float]) -> dict[str, Any]:
            n = b["n"]
            if n == 0:
                return {"n_voxels": 0}
            return {
                "n_voxels": int(n),
                "epe_mps": round(b["epe_sum"] / n, 4),
                "rmse_mps": round(float(np.sqrt(b["sq_sum"] / n)), 4),
                "acc5_pct": round(100.0 * b["acc5"] / n, 2),
                "acc10_pct": round(100.0 * b["acc10"] / n, 2),
                "cos_sim": round(b["cos_sum"] / n, 4),
            }

        per_cls = {}
        aves, mov_aves = [], []
        for c in THING_CLASSES:
            d = self.per_thing[c]
            ave = d["epe_sum"] / d["n"] if d["n"] > 0 else None
            mave = d["mov_epe_sum"] / d["mov_n"] if d["mov_n"] > 0 else None
            per_cls[CLASS_NAMES[c]] = {
                "n_voxels": int(d["n"]),
                "epe_mps": round(ave, 4) if ave is not None else None,
                "moving_n_voxels": int(d["mov_n"]),
                "moving_epe_mps": round(mave, 4) if mave is not None else None,
            }
            if ave is not None:
                aves.append(ave)
            if mave is not None:
                mov_aves.append(mave)

        res: dict[str, Any] = {
            "evaluated": True,
            "mAVE_thing_mps": round(float(np.mean(aves)), 4) if aves else None,
            "mAVE_moving_mps": round(float(np.mean(mov_aves)), 4) if mov_aves else None,
            "all_occ": _fmt(self.buckets["all_occ"]),
            "static_bg": _fmt(self.buckets["static_bg"]),
            "thing_all": _fmt(self.buckets["thing_all"]),
            "moving_thing": _fmt(self.buckets["moving_thing"]),
            "per_thing_class": per_cls,
        }
        if self.disp05_all["n"] > 0:
            res["disp05_all_epe_m"] = round(self.disp05_all["epe_sum"] / self.disp05_all["n"], 4)
        if self.disp05_mov["n"] > 0:
            res["disp05_moving_epe_m"] = round(self.disp05_mov["epe_sum"] / self.disp05_mov["n"], 4)
        return res


class PanopticAccumulator:
    """Fast O(N_valid) exact 3D Panoptic Quality (PQ, SQ, RQ) accumulator (also used for 4D VPQ)."""

    def __init__(self, min_thing_voxels: int = 10) -> None:
        self.min_thing_voxels = min_thing_voxels
        self.tp = np.zeros(NUM_CLASSES, dtype=np.int64)
        self.fp = np.zeros(NUM_CLASSES, dtype=np.int64)
        self.fn = np.zeros(NUM_CLASSES, dtype=np.int64)
        self.iou_sum = np.zeros(NUM_CLASSES, dtype=np.float64)
        self.num_units = 0

    def update_from_valid(
        self,
        gs: np.ndarray,
        gi: np.ndarray,
        ps: np.ndarray,
        pi: np.ndarray,
        cm: np.ndarray | None = None,
    ) -> None:
        """Update using already-filtered valid (gt_sem != IGNORE_INDEX) 1-D arrays."""
        if len(gs) == 0:
            return
        self.num_units += 1

        # 1. ALL 10 Stuff classes in O(1) directly from the 14x14 confusion matrix!
        if cm is None:
            cm = np.bincount(
                gs.astype(np.int32) * NUM_CLASSES + ps.astype(np.int32),
                minlength=NUM_CLASSES * NUM_CLASSES,
            ).reshape(NUM_CLASSES, NUM_CLASSES)

        g_sums = cm.sum(axis=1)
        p_sums = cm.sum(axis=0)
        for c in STUFF_CLASSES:
            g_cnt = int(g_sums[c])
            p_cnt = int(p_sums[c])
            if g_cnt == 0 and p_cnt == 0:
                continue
            if g_cnt == 0:
                self.fp[c] += 1
                continue
            if p_cnt == 0:
                self.fn[c] += 1
                continue
            inter = int(cm[c, c])
            union = g_cnt + p_cnt - inter
            iou = inter / max(union, 1)
            if iou > 0.5:
                self.tp[c] += 1
                self.iou_sum[c] += iou
            else:
                self.fp[c] += 1
                self.fn[c] += 1

        # 2. Pre-filter ONLY Thing voxels (typically <0.2% of valid voxels!) for 500x speedup
        th_any = ((gs >= 10) & (gs <= 12)) | ((ps >= 10) & (ps <= 12))
        if not np.any(th_any):
            return
        t_gs = gs[th_any]
        t_gi = gi[th_any]
        t_ps = ps[th_any]
        t_pi = pi[th_any]

        for c in THING_CLASSES:
            gm = (t_gs == c) & (t_gi != MISSING_INSTANCE_ID)
            pm = (t_ps == c) & (t_pi != MISSING_INSTANCE_ID)

            g_ids, g_cnts = (
                np.unique(t_gi[gm], return_counts=True)
                if np.any(gm)
                else (np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.int64))
            )
            p_ids, p_cnts = (
                np.unique(t_pi[pm], return_counts=True)
                if np.any(pm)
                else (np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.int64))
            )

            g_keep = g_cnts >= self.min_thing_voxels
            p_keep = p_cnts >= self.min_thing_voxels
            g_areas = {int(i): int(cnt) for i, cnt in zip(g_ids[g_keep], g_cnts[g_keep])}
            p_areas = {int(i): int(cnt) for i, cnt in zip(p_ids[p_keep], p_cnts[p_keep])}

            if not g_areas and not p_areas:
                continue
            if not g_areas:
                self.fp[c] += len(p_areas)
                continue
            if not p_areas:
                self.fn[c] += len(g_areas)
                continue

            both = gm & pm
            matched_g: set[int] = set()
            matched_p: set[int] = set()
            if np.any(both):
                pair_keys = (t_gi[both].astype(np.uint64) << np.uint64(32)) | t_pi[both].astype(np.uint64)
                u_pairs, u_inter = np.unique(pair_keys, return_counts=True)
                for pk, inter_val in zip(u_pairs, u_inter):
                    gid = int(pk >> np.uint64(32))
                    pid = int(pk & np.uint64(0xFFFFFFFF))
                    if gid not in g_areas or pid not in p_areas:
                        continue
                    inter_i = int(inter_val)
                    union_i = g_areas[gid] + p_areas[pid] - inter_i
                    iou = inter_i / max(union_i, 1)
                    if iou > 0.5:
                        self.tp[c] += 1
                        self.iou_sum[c] += iou
                        matched_g.add(gid)
                        matched_p.add(pid)

            self.fn[c] += len(g_areas) - len(matched_g)
            self.fp[c] += len(p_areas) - len(matched_p)

    def update(
        self,
        gt_sem: np.ndarray,
        gt_inst: np.ndarray,
        pred_sem: np.ndarray,
        pred_inst: np.ndarray,
    ) -> None:
        gs = gt_sem.reshape(-1)
        valid = gs != IGNORE_INDEX
        if not np.any(valid):
            return
        self.update_from_valid(
            gs[valid],
            gt_inst.reshape(-1)[valid],
            pred_sem.reshape(-1)[valid],
            pred_inst.reshape(-1)[valid],
        )

    def compute(self) -> dict[str, Any]:
        if self.num_units == 0:
            return {"evaluated": False}

        pqs, sqs, rqs = [], [], []
        pq_th, sq_th, rq_th = [], [], []
        pq_st, sq_st, rq_st = [], [], []
        per_class = {}

        for c in range(1, NUM_CLASSES):
            tp, fp, fn = int(self.tp[c]), int(self.fp[c]), int(self.fn[c])
            if tp + fp + fn == 0:
                per_class[CLASS_NAMES[c]] = None
                continue
            sq = (self.iou_sum[c] / tp * 100.0) if tp > 0 else 0.0
            rq = tp / (tp + 0.5 * fp + 0.5 * fn) * 100.0
            pq = sq * rq / 100.0
            per_class[CLASS_NAMES[c]] = {
                "pq": round(pq, 2),
                "sq": round(sq, 2),
                "rq": round(rq, 2),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
            pqs.append(pq)
            sqs.append(sq)
            rqs.append(rq)
            if c in THING_CLASSES:
                pq_th.append(pq)
                sq_th.append(sq)
                rq_th.append(rq)
            else:
                pq_st.append(pq)
                sq_st.append(sq)
                rq_st.append(rq)

        return {
            "evaluated": True,
            "num_units": self.num_units,
            "PQ": round(float(np.mean(pqs)) if pqs else 0.0, 2),
            "SQ": round(float(np.mean(sqs)) if sqs else 0.0, 2),
            "RQ": round(float(np.mean(rqs)) if rqs else 0.0, 2),
            "PQ_thing": round(float(np.mean(pq_th)) if pq_th else 0.0, 2),
            "SQ_thing": round(float(np.mean(sq_th)) if sq_th else 0.0, 2),
            "RQ_thing": round(float(np.mean(rq_th)) if rq_th else 0.0, 2),
            "PQ_stuff": round(float(np.mean(pq_st)) if pq_st else 0.0, 2),
            "SQ_stuff": round(float(np.mean(sq_st)) if sq_st else 0.0, 2),
            "RQ_stuff": round(float(np.mean(rq_st)) if rq_st else 0.0, 2),
            "per_class": per_class,
        }


class VPQAccumulator:
    """Memory-lean, O(1)-stuff 4D Video Panoptic Quality accumulator over consecutive anchor clips."""

    def __init__(self, windows: tuple[int, ...] = (2, 4), min_thing_voxels_per_frame: int = 10) -> None:
        self.windows = windows
        self.max_w = max(windows)
        self.accs = {w: PanopticAccumulator(min_thing_voxels=min_thing_voxels_per_frame * w) for w in windows}
        self._last_scene: str | None = None
        # Each entry stores: (anchor_pos, cm_frame_14x14, thing_gs, thing_gi, thing_ps, thing_pi)
        # Storing ONLY the 14x14 cm for Stuff + sparse Thing arrays uses <200 KB per frame (100x less RAM!)
        self._buf: deque[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(
            maxlen=self.max_w
        )

    def update_from_valid(
        self,
        scene_id: str,
        anchor_pos: int,
        gs: np.ndarray,
        gi: np.ndarray,
        ps: np.ndarray,
        pi: np.ndarray,
        cm_frame: np.ndarray,
    ) -> None:
        if self._last_scene != scene_id:
            self._buf.clear()
            self._last_scene = scene_id
        elif len(self._buf) > 0 and self._buf[-1][0] + 1 != anchor_pos:
            self._buf.clear()

        th_any = ((gs >= 10) & (gs <= 12)) | ((ps >= 10) & (ps <= 12))
        entry = (
            int(anchor_pos),
            cm_frame.copy(),
            gs[th_any].astype(np.uint8).copy(),
            gi[th_any].astype(np.uint32).copy(),
            ps[th_any].astype(np.uint8).copy(),
            pi[th_any].astype(np.uint32).copy(),
        )
        self._buf.append(entry)

        for w in self.windows:
            if len(self._buf) >= w:
                clip = list(self._buf)[-w:]
                if all(clip[i][0] + 1 == clip[i + 1][0] for i in range(w - 1)):
                    cm_clip = sum(c[1] for c in clip)
                    acc = self.accs[w]
                    acc.num_units += 1

                    # Stuff from summed 14x14 confusion matrix (exact tube union/inter!)
                    g_sums = cm_clip.sum(axis=1)
                    p_sums = cm_clip.sum(axis=0)
                    for c in STUFF_CLASSES:
                        g_cnt, p_cnt = int(g_sums[c]), int(p_sums[c])
                        if g_cnt == 0 and p_cnt == 0:
                            continue
                        if g_cnt == 0:
                            acc.fp[c] += 1
                            continue
                        if p_cnt == 0:
                            acc.fn[c] += 1
                            continue
                        inter = int(cm_clip[c, c])
                        iou = inter / max(g_cnt + p_cnt - inter, 1)
                        if iou > 0.5:
                            acc.tp[c] += 1
                            acc.iou_sum[c] += iou
                        else:
                            acc.fp[c] += 1
                            acc.fn[c] += 1

                    # Thing tubes from concatenated sparse Thing arrays
                    t_gs = np.concatenate([c[2] for c in clip])
                    if len(t_gs) == 0:
                        continue
                    t_gi = np.concatenate([c[3] for c in clip])
                    t_ps = np.concatenate([c[4] for c in clip])
                    t_pi = np.concatenate([c[5] for c in clip])

                    for c in THING_CLASSES:
                        gm = (t_gs == c) & (t_gi != MISSING_INSTANCE_ID)
                        pm = (t_ps == c) & (t_pi != MISSING_INSTANCE_ID)
                        g_ids, g_cnts = (
                            np.unique(t_gi[gm], return_counts=True)
                            if np.any(gm)
                            else (np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.int64))
                        )
                        p_ids, p_cnts = (
                            np.unique(t_pi[pm], return_counts=True)
                            if np.any(pm)
                            else (np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.int64))
                        )
                        g_keep = g_cnts >= acc.min_thing_voxels
                        p_keep = p_cnts >= acc.min_thing_voxels
                        g_areas = {int(i): int(cnt) for i, cnt in zip(g_ids[g_keep], g_cnts[g_keep])}
                        p_areas = {int(i): int(cnt) for i, cnt in zip(p_ids[p_keep], p_cnts[p_keep])}
                        if not g_areas and not p_areas:
                            continue
                        if not g_areas:
                            acc.fp[c] += len(p_areas)
                            continue
                        if not p_areas:
                            acc.fn[c] += len(g_areas)
                            continue

                        both = gm & pm
                        matched_g: set[int] = set()
                        matched_p: set[int] = set()
                        if np.any(both):
                            pair_keys = (t_gi[both].astype(np.uint64) << np.uint64(32)) | t_pi[both].astype(np.uint64)
                            u_pairs, u_inter = np.unique(pair_keys, return_counts=True)
                            for pk, inter_val in zip(u_pairs, u_inter):
                                gid = int(pk >> np.uint64(32))
                                pid = int(pk & np.uint64(0xFFFFFFFF))
                                if gid not in g_areas or pid not in p_areas:
                                    continue
                                inter_i = int(inter_val)
                                iou = inter_i / max(g_areas[gid] + p_areas[pid] - inter_i, 1)
                                if iou > 0.5:
                                    acc.tp[c] += 1
                                    acc.iou_sum[c] += iou
                                    matched_g.add(gid)
                                    matched_p.add(pid)
                        acc.fn[c] += len(g_areas) - len(matched_g)
                        acc.fp[c] += len(p_areas) - len(matched_p)

    def compute(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        vpqs = []
        for w in self.windows:
            res = self.accs[w].compute()
            out[f"VPQ_W{w}_{0.5*w:.1f}s"] = res
            if res.get("evaluated"):
                vpqs.append(res["PQ"])
        if vpqs:
            out["VPQ_mean"] = round(float(np.mean(vpqs)), 2)
        return out


def compute_trailer_obb_mask(
    T_world_tractor_cur: np.ndarray,
    T_world_trailer_box_query: np.ndarray,
    trailer_extent_m: np.ndarray,
    grid_shape: tuple[int, int, int],
    voxel_size: float,
    margin_m: float = 0.2,
) -> np.ndarray:
    """Compute boolean mask of a trailer OBB projected into current ego grid (full 3D helper)."""
    nx, ny, nz = grid_shape
    xs = GRID_MIN_M[0] + (np.arange(nx, dtype=np.float32) + 0.5) * voxel_size
    ys = GRID_MIN_M[1] + (np.arange(ny, dtype=np.float32) + 0.5) * voxel_size
    zs = GRID_MIN_M[2] + (np.arange(nz, dtype=np.float32) + 0.5) * voxel_size

    T_tb_c = (np.linalg.inv(T_world_trailer_box_query) @ T_world_tractor_cur).astype(np.float32)
    R, t = T_tb_c[:3, :3], T_tb_c[:3, 3]
    px = xs[:, None, None] * R[0, 0] + ys[None, :, None] * R[0, 1] + zs[None, None, :] * R[0, 2] + t[0]
    py = xs[:, None, None] * R[1, 0] + ys[None, :, None] * R[1, 1] + zs[None, None, :] * R[1, 2] + t[1]
    pz = xs[:, None, None] * R[2, 0] + ys[None, :, None] * R[2, 1] + zs[None, None, :] * R[2, 2] + t[2]

    ex, ey, ez = [float(v) + margin_m for v in trailer_extent_m]
    return (np.abs(px) <= ex) & (np.abs(py) <= ey) & (np.abs(pz) <= ez)


def _eval_trailer_zones_on_points(
    pts_ego: np.ndarray,
    T_world_tractor: np.ndarray,
    T_world_trailer_box: np.ndarray,
    T_world_tractor_box: np.ndarray,
    trailer_extent_m: np.ndarray,
    tractor_extent_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact Left, Right, Rear trailer-centric masks ONLY on valid 3D points (5-10x faster!)."""
    T_tb_c = (np.linalg.inv(T_world_trailer_box) @ T_world_tractor).astype(np.float32)
    T_cb_c = (np.linalg.inv(T_world_tractor_box) @ T_world_tractor).astype(np.float32)

    p_tb = pts_ego @ T_tb_c[:3, :3].T + T_tb_c[:3, 3]
    p_cb = pts_ego @ T_cb_c[:3, :3].T + T_cb_c[:3, 3]

    ex, ey, ez = [float(v) for v in trailer_extent_m]
    cex, cey, _ = [float(v) for v in tractor_extent_m]

    not_tractor = ~((np.abs(p_cb[:, 0]) <= cex) & (np.abs(p_cb[:, 1]) <= cey))
    z_band = (p_tb[:, 2] >= -ez - 0.5) & (p_tb[:, 2] <= -ez + 3.0)
    nz_nt = not_tractor & z_band

    px, py = p_tb[:, 0], p_tb[:, 1]
    left = nz_nt & (np.abs(px) <= ex) & (py >= -(ey + 3.0)) & (py < -ey)
    right = nz_nt & (np.abs(px) <= ex) & (py > ey) & (py <= ey + 3.0)
    rear = nz_nt & (px >= -(ex + 8.0)) & (px < -ex) & (np.abs(py) <= ey + 3.0)
    return left, right, rear


class Evaluator4D:
    """Unified fast 4D Evaluator for ArtMem4D."""

    def __init__(
        self,
        grid_shape: tuple[int, int, int] = GRID_02_SHAPE,
        voxel_size: float = GRID_02_VOXEL_M,
        future_horizons: tuple[int, ...] = (1, 2, 3, 4),
        vpq_windows: tuple[int, ...] = (2, 4),
    ) -> None:
        self.grid_shape = grid_shape
        self.voxel_size = float(voxel_size)
        self.future_horizons = future_horizons
        self.num_frames = 0

        self.overall = ConfusionAccumulator()
        self.overall_clean = ConfusionAccumulator()
        self.provenance: dict[str, ConfusionAccumulator] = {
            "onboard_direct": ConfusionAccumulator(),
            "overhead_only": ConfusionAccumulator(),
            "interp_only": ConfusionAccumulator(),
            "aux_only": ConfusionAccumulator(),
        }
        self.memory_slices: dict[str, ConfusionAccumulator] = {
            "cab_direct": ConfusionAccumulator(),
            "shadow_recoverable_1_5s": ConfusionAccumulator(),
            "shadow_recoverable_2_5s": ConfusionAccumulator(),
            "shadow_persistent": ConfusionAccumulator(),
        }
        self.trailer_zones: dict[str, ConfusionAccumulator] = {
            "left": ConfusionAccumulator(),
            "right": ConfusionAccumulator(),
            "rear": ConfusionAccumulator(),
            "swing_same_ge5": ConfusionAccumulator(),
            "swing_opp_ge5": ConfusionAccumulator(),
            "swing_same_ge10": ConfusionAccumulator(),
            "swing_opp_ge10": ConfusionAccumulator(),
        }
        self.by_category: dict[str, ConfusionAccumulator] = defaultdict(ConfusionAccumulator)
        self.by_angle: dict[str, ConfusionAccumulator] = defaultdict(ConfusionAccumulator)
        self.by_weather_group: dict[str, ConfusionAccumulator] = defaultdict(ConfusionAccumulator)
        self.by_family: dict[str, ConfusionAccumulator] = defaultdict(ConfusionAccumulator)

        self.ghost_free_voxels = 0
        self.ghost_fp_occ = 0
        self.ghost_fp_heavy = 0

        self.flow_acc = FlowAccumulator(moving_thresh_mps=0.3)
        self.future_accs: dict[int, ConfusionAccumulator] = {h: ConfusionAccumulator() for h in future_horizons}

        min_vox = 10 if voxel_size <= 0.25 else 3
        self.panoptic_acc = PanopticAccumulator(min_thing_voxels=min_vox)
        self.vpq_acc = VPQAccumulator(windows=vpq_windows, min_thing_voxels_per_frame=min_vox)

        self.latencies_ms: list[float] = []
        self.peak_vram_gb: float | None = None

    def record_runtime(self, latency_ms: float, peak_vram_gb: float | None = None) -> None:
        self.latencies_ms.append(float(latency_ms))
        if peak_vram_gb is not None:
            if self.peak_vram_gb is None or peak_vram_gb > self.peak_vram_gb:
                self.peak_vram_gb = float(peak_vram_gb)

    def update_sample(
        self,
        pred_sem: np.ndarray,
        gt_sem: np.ndarray,
        source_bits: np.ndarray,
        mixed_mask: np.ndarray,
        T_world_tractor: np.ndarray,
        T_world_trailer_box: np.ndarray,
        T_world_tractor_box: np.ndarray,
        trailer_extent_m: np.ndarray,
        tractor_extent_m: np.ndarray,
        yaw_deg: float,
        category: str,
        family: str,
        weather_profile: str,
        *,
        hist_vis_bits: np.ndarray | None = None,
        prev_T_world_trailer_box: np.ndarray | None = None,
        gt_flow_vel: np.ndarray | None = None,
        pred_flow_vel: np.ndarray | None = None,
        flow_valid: np.ndarray | None = None,
        gt_flow_fwd05: np.ndarray | None = None,
        pred_flow_fwd05: np.ndarray | None = None,
        flow_fwd05_valid: np.ndarray | None = None,
        future_gt_sems: dict[int, np.ndarray] | None = None,
        future_pred_sems: dict[int, np.ndarray] | None = None,
        gt_inst: np.ndarray | None = None,
        pred_inst: np.ndarray | None = None,
        scene_id: str | None = None,
        anchor_pos: int | None = None,
    ) -> None:
        self.num_frames += 1

        # Slice ONLY valid (gt_sem != IGNORE_INDEX) voxels ONCE!
        gt_f = gt_sem.reshape(-1)
        pred_f = pred_sem.reshape(-1)
        valid_idx = np.flatnonzero(gt_f != IGNORE_INDEX)
        if len(valid_idx) == 0:
            return

        g_v = gt_f[valid_idx]
        p_v = pred_f[valid_idx]
        pair_v = g_v.astype(np.int32) * NUM_CLASSES + p_v.astype(np.int32)
        cm_all = _cm_from_pair(pair_v)

        # 1. Overall + 4 stratifications in O(1) via cm_all!
        self.overall.add_cm(cm_all)
        self.by_category[category].add_cm(cm_all)
        self.by_family[family].add_cm(cm_all)
        self.by_weather_group[WEATHER_GROUP_MAP.get(weather_profile, weather_profile)].add_cm(cm_all)
        abs_yaw = abs(yaw_deg)
        abin = "lt_2deg" if abs_yaw < 2.0 else ("2_to_5deg" if abs_yaw < 5.0 else ("5_to_10deg" if abs_yaw < 10.0 else "ge_10deg"))
        self.by_angle[abin].add_cm(cm_all)

        mix_v = mixed_mask.reshape(-1)[valid_idx]
        self.overall_clean.update_pairs(pair_v[~mix_v])

        # 2. Provenance & Temporal-Memory slices ONLY on occupied GT voxels (~50x smaller!)
        occ_m = g_v != FREE_CLASS
        if np.any(occ_m):
            occ_idx = valid_idx[occ_m]
            pair_o = pair_v[occ_m]
            bits_o = source_bits.reshape(-1)[occ_idx]
            has_onb = (bits_o & 3) != 0
            has_oh = (bits_o & 4) != 0
            has_itp = (bits_o & 8) != 0

            self.provenance["onboard_direct"].update_pairs(pair_o[has_onb])
            self.provenance["overhead_only"].update_pairs(pair_o[(~has_onb) & has_oh])
            self.provenance["interp_only"].update_pairs(pair_o[(~has_onb) & (~has_oh) & has_itp])
            self.provenance["aux_only"].update_pairs(pair_o[(~has_onb) & (has_oh | has_itp)])

            if hist_vis_bits is not None:
                hb_o = hist_vis_bits.reshape(-1)[occ_idx]
                self.memory_slices["cab_direct"].update_pairs(pair_o[has_onb])
                hid = ~has_onb
                rec_15 = (hb_o & 0b000111) != 0
                rec_25 = (hb_o & 0b011111) != 0
                self.memory_slices["shadow_recoverable_1_5s"].update_pairs(pair_o[hid & rec_15])
                self.memory_slices["shadow_recoverable_2_5s"].update_pairs(pair_o[hid & rec_25])
                self.memory_slices["shadow_persistent"].update_pairs(pair_o[hid & (~rec_25)])

        # 3. Trailer Zones & Trailer Ghosting computed ONLY on valid 3D coordinates!
        nx, ny, nz = self.grid_shape
        nyz = ny * nz
        vx = valid_idx // nyz
        rem = valid_idx - vx * nyz
        vy = rem // nz
        vz = rem - vy * nz
        vs = np.float32(self.voxel_size)
        pts_v = np.empty((len(valid_idx), 3), dtype=np.float32)
        pts_v[:, 0] = GRID_MIN_M[0] + (vx.astype(np.float32) + 0.5) * vs
        pts_v[:, 1] = GRID_MIN_M[1] + (vy.astype(np.float32) + 0.5) * vs
        pts_v[:, 2] = GRID_MIN_M[2] + (vz.astype(np.float32) + 0.5) * vs

        z_left, z_right, z_rear = _eval_trailer_zones_on_points(
            pts_v, T_world_tractor, T_world_trailer_box, T_world_tractor_box,
            trailer_extent_m, tractor_extent_m,
        )
        self.trailer_zones["left"].update_pairs(pair_v[z_left])
        self.trailer_zones["right"].update_pairs(pair_v[z_right])
        self.trailer_zones["rear"].update_pairs(pair_v[z_rear])

        if abs_yaw >= 5.0:
            same_m, opp_m = (z_right, z_left) if yaw_deg > 0 else (z_left, z_right)
            self.trailer_zones["swing_same_ge5"].update_pairs(pair_v[same_m])
            self.trailer_zones["swing_opp_ge5"].update_pairs(pair_v[opp_m])
        if abs_yaw >= 10.0:
            same_m, opp_m = (z_right, z_left) if yaw_deg > 0 else (z_left, z_right)
            self.trailer_zones["swing_same_ge10"].update_pairs(pair_v[same_m])
            self.trailer_zones["swing_opp_ge10"].update_pairs(pair_v[opp_m])

        if prev_T_world_trailer_box is not None:
            free_m = g_v == FREE_CLASS
            if np.any(free_m):
                T_ptb_c = (np.linalg.inv(prev_T_world_trailer_box) @ T_world_tractor).astype(np.float32)
                p_ptb = pts_v[free_m] @ T_ptb_c[:3, :3].T + T_ptb_c[:3, 3]
                ex, ey, ez = [float(v) + 0.1 for v in trailer_extent_m]
                in_prev_t = (np.abs(p_ptb[:, 0]) <= ex) & (np.abs(p_ptb[:, 1]) <= ey) & (np.abs(p_ptb[:, 2]) <= ez)
                if np.any(in_prev_t):
                    p_sw = p_v[free_m][in_prev_t]
                    self.ghost_free_voxels += int(len(p_sw))
                    self.ghost_fp_occ += int((p_sw != FREE_CLASS).sum())
                    self.ghost_fp_heavy += int((p_sw == 11).sum())

        # 4. 3D Scene Flow
        if gt_flow_vel is not None and pred_flow_vel is not None and flow_valid is not None:
            self.flow_acc.update(
                gt_sem, gt_flow_vel, pred_flow_vel, flow_valid,
                gt_disp05=gt_flow_fwd05, pred_disp05=pred_flow_fwd05, disp05_valid=flow_fwd05_valid,
            )

        # 5. 4D Future Forecasting
        if future_gt_sems is not None and future_pred_sems is not None:
            for h in self.future_horizons:
                if h in future_gt_sems and h in future_pred_sems:
                    self.future_accs[h].update(future_gt_sems[h], future_pred_sems[h])

        # 6. 3D Panoptic PQ & 4D VPQ (reusing cm_all & valid_idx -> 100x faster!)
        if gt_inst is not None and pred_inst is not None:
            gi_v = gt_inst.reshape(-1)[valid_idx]
            pi_v = pred_inst.reshape(-1)[valid_idx]
            self.panoptic_acc.update_from_valid(g_v, gi_v, p_v, pi_v, cm=cm_all)
            if scene_id is not None and anchor_pos is not None:
                self.vpq_acc.update_from_valid(scene_id, anchor_pos, g_v, gi_v, p_v, pi_v, cm_frame=cm_all)

    def summarize(self) -> dict[str, Any]:
        fut_summary: dict[str, Any] = {}
        f_miou, f_geo, f_fg = [], [], []
        for h in self.future_horizons:
            c = self.future_accs[h].compute()
            fut_summary[f"t+{0.5*h:.1f}s"] = c
            if c.get("total_voxels", 0) > 0:
                f_miou.append(c["sem_miou"])
                f_geo.append(c["geo_iou"])
                f_fg.append(c["fg_miou"])
        if f_miou:
            fut_summary["avg_future"] = {
                "geo_iou": round(float(np.mean(f_geo)), 2),
                "sem_miou": round(float(np.mean(f_miou)), 2),
                "fg_miou": round(float(np.mean(f_fg)), 2),
            }

        ghosting = {
            "swept_free_voxels": self.ghost_free_voxels,
            "ghost_fp_occ_pct": round(100.0 * self.ghost_fp_occ / max(self.ghost_free_voxels, 1), 3)
            if self.ghost_free_voxels > 0 else None,
            "ghost_fp_heavy_pct": round(100.0 * self.ghost_fp_heavy / max(self.ghost_free_voxels, 1), 3)
            if self.ghost_free_voxels > 0 else None,
        }

        runtime: dict[str, Any] = {}
        if self.latencies_ms:
            arr = np.array(self.latencies_ms, dtype=np.float64)
            runtime = {
                "mean_ms": round(float(arr.mean()), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "fps": round(1000.0 / max(float(arr.mean()), 1e-6), 2),
                "peak_vram_gb": round(self.peak_vram_gb, 3) if self.peak_vram_gb is not None else None,
            }

        return {
            "num_frames": self.num_frames,
            "grid_shape": list(self.grid_shape),
            "voxel_size_m": self.voxel_size,
            "overall": self.overall.compute(),
            "overall_clean_nonmixed": self.overall_clean.compute(),
            "provenance_surfaces": {k: v.compute() for k, v in self.provenance.items()},
            "memory_slices": {k: v.compute() for k, v in self.memory_slices.items()},
            "trailer_zones": {k: v.compute() for k, v in self.trailer_zones.items()},
            "trailer_ghosting": ghosting,
            "flow_3d": self.flow_acc.compute(),
            "future_forecasting": fut_summary,
            "panoptic_3d": self.panoptic_acc.compute(),
            "panoptic_4d_vpq": self.vpq_acc.compute(),
            "by_category": {k: v.compute() for k, v in sorted(self.by_category.items())},
            "by_angle": {k: v.compute() for k, v in sorted(self.by_angle.items())},
            "by_weather_group": {k: v.compute() for k, v in sorted(self.by_weather_group.items())},
            "by_family": {k: v.compute() for k, v in sorted(self.by_family.items())},
            "runtime": runtime,
        }

    def save_json(self, path: str | Path) -> dict[str, Any]:
        res = self.summarize()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(res, f, indent=2)
        return res
