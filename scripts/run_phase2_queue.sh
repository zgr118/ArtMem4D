#!/usr/bin/env bash
set -euo pipefail

PY="python"
TR="./scripts/train_eval_4d.py"
SUM="./scripts/summarize_phase2.py"
EVAL_DIR="./eval_results"
LOG_FILE="./runs/phase2_queue.log"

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

# Run M4 (Full ArtMem4D) FIRST to validate end-to-end gains early, then complete M0 -> M1 -> M2 -> M3 ablations!

# 1. M4: Full ArtMem4D (TSM-Bank + R-DFlow + Sparse-C2F rho=0.08 + Art-Forecaster + ATGE + PAWS)
run_if_missing p2_m4_artmem4d_full \
    --variant m4_artmem4d_full --supervision paws --num-history 3 --num-future 4 --bptt-steps 2 \
    --c2f-rho 0.08 --epochs 8 --batch-size 2 --grad-accum 2 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

# 2. M0: Base 4f + ATGE + PAWS (residual current skip + naive warp concat)
run_if_missing p2_m0_base_atge_paws \
    --variant m0_base --supervision paws --num-history 3 --num-future 4 --bptt-steps 2 \
    --epochs 8 --batch-size 4 --grad-accum 1 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

# 3. M1: M0 + TSM-Bank (Trailer-Masked & Visibility-Gated 4D Static Memory)
run_if_missing p2_m1_plus_tsm_bank \
    --variant m1_tsm --supervision paws --num-history 3 --num-future 4 --bptt-steps 2 \
    --epochs 8 --batch-size 4 --grad-accum 1 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

# 4. M2: M1 + R-DFlow (Ego-Compensated 5-Radar Doppler + Motion-Decoupled Dynamic Alignment)
run_if_missing p2_m2_plus_rdflow \
    --variant m2_rdflow --supervision paws --num-history 3 --num-future 4 --bptt-steps 2 \
    --epochs 8 --batch-size 4 --grad-accum 1 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

# 5. M3: M2 + Sparse-C2F (Uncertainty-Guided Sparse 0.4m -> 0.2m Head, rho=0.08)
run_if_missing p2_m3_plus_sparse_c2f \
    --variant m3_sparse_c2f --supervision paws --num-history 3 --num-future 4 --bptt-steps 2 \
    --c2f-rho 0.08 --epochs 8 --batch-size 2 --grad-accum 2 --val-batch-size 4 --lr 1e-3 --eval-every 2 --workers 4

echo "================================================================" | tee -a "$LOG_FILE"
echo "[$(date '+%F %T')] ALL PHASE 2 PROGRESSIVE ABLATIONS (M0-M4) COMPLETED!" | tee -a "$LOG_FILE"
echo "================================================================" | tee -a "$LOG_FILE"
