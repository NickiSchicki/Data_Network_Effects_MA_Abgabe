#!/usr/bin/env bash
# One-time setup on a fresh RunPod pod (template "Runpod Pytorch", Ubuntu 24.04,
# CUDA torch preinstalled), run from /workspace after the upload:
#
#     bash experiments_v4/scripts/pod_setup.sh
#
# What it does, and why (03_Reports/v3_Run_2026-10/README.md):
# - chown: the uploaded files belong to the Mac's user id; git refuses the
#   folder otherwise and the run log would record "unknown" as the commit
# - a venv with --system-site-packages keeps the template's CUDA torch and
#   adds the pinned versions of everything else (PEP 668 forbids pip into
#   the system Python); `implicit` and `torch` are left out
# - the Jupyter kernel dne_v3 points to that venv, as on the Mac
set -eu
cd /workspace
chown -R root:root experiments_v4 data
python -m venv --system-site-packages /workspace/venv
source /workspace/venv/bin/activate
grep -v -E "^(implicit|torch)==" experiments_v4/requirements.txt | grep -v "^#" | sed 's/#.*//' | grep -v "^\s*$" > /tmp/requirements_pod.txt
pip install --quiet -r /tmp/requirements_pod.txt
python -m ipykernel install --user --name dne_v3 --display-name dne_v3
cd experiments_v4
python -c "import torch, xgboost, pandas; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), 'GPUs; xgboost', xgboost.__version__, 'pandas', pandas.__version__)"
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv
nproc; free -g | head -2; df -h /workspace | tail -1
