#!/usr/bin/env bash
set -euo pipefail

PY="python"
TR="./scripts/train_eval_4d.py"
SUM="./scripts/summarize_phase1.py"
EVAL_DIR="./eval_results"
LOG_FILE="./runs/phase1_queue.log"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mkdir -p "$(dirname "$LOG_FILE")" "$EVAL_DIR"

run_if_missing() {
    local name="$1"
    shift
    if [[ -f "${EVAL_DIR}/${name}_test.json" ]]; then
        echo "[$(date '+%F %T')] SKIP ${name} (already has ${EVAL_DIR}/${name}_test.json)" | tee -a "$LOG_FILE"
        return 0
    fi
    echo "================================================================" | tee -a "$LOG_FILE"
    echo "[$(date '+%F %T')] START ${name}" | tee -a "$LOG_FILE"
    echo "================================================================" | tee -a "$LOG_FILE"
    "$PY" "$TR" --run-name "$name" "$@" 2>&1 | tee -a "$LOG_FILE"
    echo "[$(date '+%F %T')] DONE ${name}" | tee -a "$LOG_FILE"
    "$PY" "$SUM" 2>&1 | tee -a "$LOG_FILE"
}

# Locked evaluation window across all Phase 1 & Phase 2 models:
#   eval_start_pos=5, eval_end_pos=35 -> Val 589 frames, Held-Out Test 1,147 frames.

# 1. B4: Generic Multimodal Recurrent Memory 4D (Primary multimodal 4D baseline)
run_if_missing p1_b4_mm_rec_mem_4d \
    --variant mm_rec_mem_4d --num-history 3 --num-future 4 --bptt-steps 2 \
    --epochs 8 --batch-size 4 --grad-accum 1 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

# 2. B1: Naive Ego-Warp 4f (Exposes Trailer Ghosting & dynamic blur)
run_if_missing p1_b1_naive_warp_4f \
    --variant naive_warp_4f --num-history 3 --num-future 4 --bptt-steps 2 \
    --epochs 8 --batch-size 4 --grad-accum 1 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

# 3. B3: LiDAR-Only 4D Streaming Baseline
run_if_missing p1_b3_lidar_4d \
    --variant lidar_4d --num-history 3 --num-future 4 --bptt-steps 2 \
    --epochs 8 --batch-size 4 --grad-accum 1 --val-batch-size 4 --lr 2e-3 --eval-every 2 --workers 4

# 4. B2: Vision-Only 4D Streaming Baseline (8 Cab Cameras)
run_if_missing p1_b2_vision_4d \
    --variant vision_4d --num-history 3 --num-future 4 --bptt-steps 2 \
    --epochs 8 --batch-size 4 --grad-accum 1 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

# 5. B5: Dense 0.2 m Multimodal 4D Baseline (Exposes dense 0.2m VRAM/latency/alignment bottleneck)
run_if_missing p1_b5_dense_02_4d \
    --variant dense_02_4d --num-history 3 --num-future 4 --bptt-steps 2 \
    --epochs 8 --batch-size 2 --grad-accum 2 --val-batch-size 2 --lr 1e-3 --eval-every 2 --workers 4

echo "================================================================" | tee -a "$LOG_FILE"
echo "[$(date '+%F %T')] ALL PHASE 1 BASELINES COMPLETED!" | tee -a "$LOG_FILE"
echo "================================================================" | tee -a "$LOG_FILE"
