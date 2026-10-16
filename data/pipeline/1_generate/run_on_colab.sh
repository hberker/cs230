#!/usr/bin/env bash
# Run a stage-1 notebook on a Colab A100 via the Colab CLI, then copy its output back.
# Uploads the scenario generators and the shared helpers; the VM is always stopped on exit (success, error or Ctrl-C).
#
# Usage (from repo root):
#   bash data/pipeline/1_generate/run_on_colab.sh <notebook.ipynb> <remote_file> <local_file> ["extra files to upload"]
# Example:
#   bash data/pipeline/1_generate/run_on_colab.sh data/pipeline/1_generate/werewolf.ipynb \
#       /content/werewolf.jsonl data/work/rollouts/werewolf.jsonl
set -euo pipefail

NB=$1
REMOTE=$2
LOCAL=$3
EXTRA=${4:-}   # optional: e.g. an earlier run's results that the notebook continues from
S=cs230-$(basename "$NB" .ipynb | tr '_' '-')
OUT="${NB%.ipynb}_output.ipynb"   # written by `colab exec`

trap 'colab stop -s "$S" || true' EXIT

colab new -s "$S" --gpu A100
for f in data/inputs/generators/*.py data/pipeline/lib/{followup_lib,insider_labels,werewolf_labels}.py $EXTRA; do
    colab upload -s "$S" "$f" "/content/$(basename "$f")"
done

# HF token for the gated Gemma repo (uploads only work under /content, so move it into place)
colab upload -s "$S" "$HOME/.cache/huggingface/token" /content/hf_token
echo 'import os, shutil; os.makedirs("/root/.cache/huggingface", exist_ok=True); shutil.move("/content/hf_token", "/root/.cache/huggingface/token")' | colab exec -s "$S"

# Keep going if a cell fails, so partial results and the notebook outputs are still copied back
colab exec -s "$S" -f "$NB" --timeout 3600 || echo "[run_on_colab] notebook run failed"   # default timeout is 30 s per cell

mkdir -p "$(dirname "$LOCAL")"
colab download -s "$S" "$REMOTE" "$LOCAL" || echo "[run_on_colab] download failed"

# Copy outputs into the repo notebook
if [ -f "$OUT" ]; then mv "$OUT" "$NB"; fi
