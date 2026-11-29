#!/usr/bin/env bash
# Upload the v4 code and the prepared data to the pod, from the Mac:
#
#     bash scripts/upload.sh <ssh host> <ssh port>
#
# Goes up: this folder with its git history (the run log records the commit),
# without results_test/ and the local build folders; the prepared data; the
# Video Games metadata that tfidf_content reads from ../data/meta; the raw
# Video Games reviews (1.1 GB) that 05_run_S1_3core rebuilds the 3-core from.
set -eu
HOST=$1; PORT=$2
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new"
$SSH root@$HOST "mkdir -p /workspace/data/meta"
rsync -az -e "$SSH" --exclude results_test --exclude executed --exclude logs --exclude "__pycache__" --exclude ".ipynb_checkpoints" \
  "$HERE/" root@$HOST:/workspace/experiments_v4/
rsync -az -e "$SSH" "$HERE/../data/meta/meta_Video_Games.parquet" root@$HOST:/workspace/data/meta/
rsync -az -e "$SSH" "$HERE/../data/raw_review_Video_Games.parquet" root@$HOST:/workspace/data/
echo "uploaded; next on the pod: bash /workspace/experiments_v4/scripts/pod_setup.sh"
