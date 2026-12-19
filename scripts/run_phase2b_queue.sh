#!/usr/bin/env bash
set -euo pipefail

PY="python"
TR="./scripts/train_eval_4d.py"
RHO_EV="./scripts/eval_rho_pareto.py"
SUM="./scripts/summarize_phase2b.py"
EVAL_DIR="./eval_results"
LOG_FILE="./runs/phase2b_queue.log"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mkdir -p "$(dirname "$LOG_FILE")" "$EVAL_DIR"

echo "================================================================" | tee -a "$LOG_FILE"
echo "[$(date '+%F %T')] START Phase 2B: Zero-Retrain Rho Pareto Sweep" | tee -a "$LOG_FILE"
echo "================================================================" | tee -a "$LOG_FILE"
"$PY" "$RHO_EV" --rhos 0.04 0.06 0.12 0.20 --val-batch-size 4 --workers 4 2>&1 | tee -a "$LOG_FILE"
"$PY" "$SUM" 2>&1 | tee -a "$LOG_FILE"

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

# 1. K=1 (0.5 s history, 2 frames)
run_if_missing p2b_k1_artmem4d \
    --variant m4_artmem4d_full --supervision paws --num-history 1 --num-future 4 --bptt-steps 2 \
    --c2f-rho 0.08 --epochs 8 --batch-size 2 --grad-accum 2 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

# 2. K=5 (2.5 s history, 6 frames; bptt-steps=2 keeps VRAM identical to K=3!)
run_if_missing p2b_k5_artmem4d \
    --variant m4_artmem4d_full --supervision paws --num-history 5 --num-future 4 --bptt-steps 2 \
    --c2f-rho 0.08 --epochs 8 --batch-size 2 --grad-accum 2 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

echo "================================================================" | tee -a "$LOG_FILE"
echo "[$(date '+%F %T')] ALL PHASE 2B EFFICIENT SWEEPS COMPLETED!" | tee -a "$LOG_FILE"
echo "================================================================" | tee -a "$LOG_FILE"
