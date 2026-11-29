#!/usr/bin/env bash
# The rest of the v4 run after the first two pods ended (2026-10-24): RunPod
# ended both pods at a balance of zero at about 03:30 UTC, their container
# disks with them, and the Mac had slept through the last seven hours of
# copy-backs. Everything copied until 23:28 UTC is in results/ and goes up
# with the code, so every notebook below skips what is stored and computes
# only what is missing (DESIGN.md Section 13):
#
#   amazon 06_run_E7   twotower_v2        E7 13 cells, E7b 40
#   llm    01_run_E1   transformer_13m    19 cells, the largest sizes
#   llm    04_run_E4   E4b                9 cells of the 13 M, 30 n-gram/unigram
#   llm    06_run_E7   E7, E7b            after E1 (its transfer cells read E1's weights)
#
# One pod, one RTX PRO 6000 (16 vCPU): three jobs side by side, then E7.
#
#     bash scripts/run_rest.sh
set -u
cd "$(dirname "$0")/.."
mkdir -p executed logs
export CUBLAS_WORKSPACE_CONFIG=:4096:8
THREADS=${THREADS:-4}

run() {  # run <name> <notebook> [VAR=value ...]   (one notebook, one process, one log)
  local name=$1 nb=$2; shift 2
  env "$@" OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
    jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=dne_v3 \
    --ExecutePreprocessor.timeout=-1 --output-dir executed --output "$name" "$nb" \
    > "logs/$name.log" 2>&1
  local rc=$?
  echo "$(date -u +%H:%M) $name finished (exit $rc)"
}

run amazon_06_run_E7_twotower notebooks/amazon/06_run_E7.ipynb PLATFORMS=twotower_v2 CUDA_VISIBLE_DEVICES=0 &
sleep 15
run llm_04_run_E4 notebooks/llm/04_run_E4.ipynb CUDA_VISIBLE_DEVICES=0 &
sleep 15
run llm_01_run_E1 notebooks/llm/01_run_E1.ipynb CUDA_VISIBLE_DEVICES=0
run llm_06_run_E7 notebooks/llm/06_run_E7.ipynb CUDA_VISIBLE_DEVICES=0
wait
echo "all rest lanes finished: $(date -u)"
python checks/check_complete.py results
