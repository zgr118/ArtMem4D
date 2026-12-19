#!/usr/bin/env bash
set -euo pipefail

PY="python"
TR="./scripts/train_eval_nusc_4d.py"
SUM="./scripts/summarize_phase3_nusc.py"
EVAL_DIR="./eval_results"
LOG_FILE="./runs/phase3_nusc_queue.log"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mkdir -p "$(dirname "$LOG_FILE")" "$EVAL_DIR"

run_if_missing() {
    local name="$1"
    shift
    if [[ -f "${EVAL_DIR}/${name}_val.json" ]]; then
        echo "[$(date '+%F %T')] SKIP ${name} (already has ${EVAL_DIR}/${name}_val.json)" | tee -a "$LOG_FILE"
        return 0
    fi
    echo "================================================================" | tee -a "$LOG_FILE"
    echo "[$(date '+%F %T')] START ${name}" | tee -a "$LOG_FILE"
    echo "================================================================" | tee -a "$LOG_FILE"
    "$PY" "$TR" --run-name "$name" "$@" 2>&1 | tee -a "$LOG_FILE"
    echo "[$(date '+%F %T')] DONE ${name}" | tee -a "$LOG_FILE"
    "$PY" "$SUM" 2>&1 | tee -a "$LOG_FILE"
}

# Plan A: 6 epochs full 700-scene Train / 150-scene Val + Zero-Retrain Rear-Occlusion Stress Test
run_if_missing p3_n1_nusc_naive_4d \
    --variant naive_warp_4d --epochs 6 --batch-size 4 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

run_if_missing p3_n2_nusc_artmem4d \
    --variant artmem4d_gen --epochs 6 --batch-size 4 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

echo "================================================================" | tee -a "$LOG_FILE"
echo "[$(date '+%F %T')] ALL PHASE 3 OCC3D-NUSCENES EXPERIMENTS COMPLETED!" | tee -a "$LOG_FILE"
echo "================================================================" | tee -a "$LOG_FILE"
