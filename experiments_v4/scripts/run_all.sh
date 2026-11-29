#!/usr/bin/env bash
# The full v4 run on two pods, one per platform (DESIGN.md Section 7, pod
# plan: an RTX PRO 6000 for the language models, an L40S for Amazon). Run
# from the experiments_v4 folder on each pod:
#
#     bash scripts/run_all.sh llm         # on the language-model pod
#     bash scripts/run_all.sh amazon      # on the Amazon pod
#
# Lanes (every lane is one process; the notebooks skip stored cells, so a
# lane can be started again after a crash):
#
#   llm     03_run_E3 first (it chooses the n-gram order the others read),
#           then 01_run_E1, 02_run_E2, 04_run_E4, 05_run_E6 side by side,
#           then 06_run_E7 once E1 and E6 are done (its transfer cells read
#           their stored weights)
#   amazon  twotower_v2 in one lane (E1, E2, E4, E6, E7 one after the
#           other) and bert4rec in a second lane, both on the pod's GPU;
#           the light models in three CPU lanes: Video Games (E1, E2, E4,
#           E7), the other domains (E6), the 3-core (S1)
#
# Threads: every lane gets THREADS cores for numpy and xgboost; the sum of
# the CPU lanes' threads plus one core per GPU job should stay at or below
# the pod's cores (DESIGN.md Section 7). Jobs start 15 seconds apart: in
# v3 sixteen kernels starting at once killed one of them.
#
# CUBLAS_WORKSPACE_CONFIG makes the language models' GPU training
# repeatable (llm/train.py, deterministic). Never set AMAZON_TEST_RUN or
# LLM_TEST_RUN here: the pod writes results/, not results_test/.
set -u
GROUP=${1:?usage: run_all.sh llm|amazon}
cd "$(dirname "$0")/.."
mkdir -p executed logs
export CUBLAS_WORKSPACE_CONFIG=:4096:8
THREADS=${THREADS:-3}

run() {  # run <name> <notebook> [VAR=value ...]   (one notebook, one process, one log)
  local name=$1 nb=$2; shift 2
  env "$@" OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
    jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=dne_v3 \
    --ExecutePreprocessor.timeout=-1 --output-dir executed --output "$name" "$nb" \
    > "logs/$name.log" 2>&1
  local rc=$?
  echo "$(date -u +%H:%M) $name finished (exit $rc)"
}

if [ "$GROUP" = llm ]; then
  # -------------------------------------------------------------- the language models
  run llm_03_run_E3 notebooks/llm/03_run_E3.ipynb CUDA_VISIBLE_DEVICES=0
  for nb in 01_run_E1 02_run_E2 04_run_E4 05_run_E6; do
    run llm_$nb notebooks/llm/$nb.ipynb CUDA_VISIBLE_DEVICES=0 &
    sleep 15
  done
  wait
  run llm_06_run_E7 notebooks/llm/06_run_E7.ipynb CUDA_VISIBLE_DEVICES=0
elif [ "$GROUP" = amazon ]; then
  # -------------------------------------------------------------- the two neural recommenders, on the pod's GPU
  ( for nb in 01_run_E1 02_run_E2 03_run_E4 04_run_E6 06_run_E7; do
      run amazon_${nb}_twotower notebooks/amazon/$nb.ipynb PLATFORMS=twotower_v2 CUDA_VISIBLE_DEVICES=0
    done ) &
  sleep 15
  ( for nb in 01_run_E1 02_run_E2 03_run_E4 04_run_E6 06_run_E7; do
      run amazon_${nb}_bert4rec notebooks/amazon/$nb.ipynb PLATFORMS=bert4rec CUDA_VISIBLE_DEVICES=0
    done ) &
  sleep 15
  # -------------------------------------------------------------- the light models (the notebooks' default PLATFORMS)
  ( for nb in 01_run_E1 02_run_E2 03_run_E4 06_run_E7; do
      run amazon_${nb}_cpu notebooks/amazon/$nb.ipynb CUDA_VISIBLE_DEVICES=""
    done ) &
  sleep 15
  run amazon_04_run_E6_cpu notebooks/amazon/04_run_E6.ipynb CUDA_VISIBLE_DEVICES="" &
  sleep 15
  run amazon_05_run_S1_cpu notebooks/amazon/05_run_S1_3core.ipynb CUDA_VISIBLE_DEVICES="" &
  wait
else
  echo "unknown group $GROUP (llm or amazon)"; exit 1
fi
echo "all $GROUP lanes finished: $(date -u)"
python checks/check_complete.py results
