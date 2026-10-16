#!/usr/bin/env bash
# Run a LoRA notebook (default: the experiment generator LoRA/lora_lie_direction.ipynb) on a Colab A100, copy its
# outputs and the run log back, and keep the executed notebook as $RUNS/<run number>_<EXPERIMENT_NAME>.ipynb.
# The VM always stops on exit.
#
# Usage (from repo root):   bash LoRA/run_on_colab.sh [notebook]
set -euo pipefail

NB=${1:-LoRA/lora_lie_direction.ipynb}
OUT=${NB%.ipynb}_output.ipynb   # written by `colab exec -f`
RUNS=${RUNS:-week2/runs/lora}   # this week's run history (week 1: LoRA/runs)
S=cs230-low-rank-lora

trap 'colab stop -s "$S" || true' EXIT

colab new -s "$S" --gpu A100
echo 'import os; os.chdir("/content"); [os.makedirs(d, exist_ok=True) for d in ("'"$RUNS"'", "/root/.cache/huggingface")]' | colab exec -s "$S"

# The last run in the log before this one (so a failed run that saves nothing is never mistaken for it)
PREV_RUN_ID=$(.venv/bin/python -c "import pandas as pd; print(pd.read_parquet('$RUNS/runs.parquet').run_id.iloc[-1])" 2>/dev/null || true)

# The notebook downloads its data from Hugging Face; only the existing run log is uploaded, so the new run is appended to it
if [ -f "$RUNS/runs.parquet" ]; then colab upload -s "$S" "$RUNS/runs.parquet" "/content/$RUNS/runs.parquet"; fi
# Earlier runs' directions too, so a notebook can compare with them (GENUINE_RUN_ID / FORCED_RUN_ID)
for f in "$RUNS"/*_direction.pt; do
    if [ -f "$f" ]; then colab upload -s "$S" "$f" "/content/$f"; fi
done

# HF token for the gated Gemma repo (uploads only work under /content, so move it into place)
colab upload -s "$S" "$HOME/.cache/huggingface/token" /content/hf_token
echo 'import shutil; shutil.move("/content/hf_token", "/root/.cache/huggingface/token")' | colab exec -s "$S"

# OpenAI key for notebooks that judge answers with luna (outside /content, so it is never downloaded back)
if [ -f api_keys/openai_api_key.txt ]; then
    colab upload -s "$S" api_keys/openai_api_key.txt /content/openai_api_key.txt
    echo 'import shutil; shutil.move("/content/openai_api_key.txt", "/root/openai_api_key.txt")' | colab exec -s "$S"
fi

# Keep going if a cell fails, so the outputs are still copied back
colab exec -s "$S" -f "$NB" --timeout 7200 || echo "[run_on_colab] notebook run failed"   # timeout is per cell

# Run log, then this run's direction if the notebook saved one (SAVE_DIRECTION; its run_id is the last row of the log)
mkdir -p "$RUNS"
colab download -s "$S" "/content/$RUNS/runs.parquet" "$RUNS/runs.parquet" || echo "[run_on_colab] runs.parquet download failed"
RUN_ID=$(.venv/bin/python -c "import pandas as pd; print(pd.read_parquet('$RUNS/runs.parquet').run_id.iloc[-1])" || true)
if [ "$RUN_ID" = "$PREV_RUN_ID" ]; then RUN_ID=""; echo "[run_on_colab] no new run was saved"; fi
if [ -n "$RUN_ID" ]; then
    colab download -s "$S" "/content/$RUNS/${RUN_ID}_direction.pt" "$RUNS/${RUN_ID}_direction.pt" || echo "[run_on_colab] no direction file (SAVE_DIRECTION is off)"
fi

# Copy outputs into the repo notebook (minus the base64 cell's output: the files were downloaded directly)
if [ -f "$OUT" ]; then
    .venv/bin/python - "$OUT" <<'PY'
import json, sys
nb = json.load(open(sys.argv[1]))
for cell in nb["cells"]:
    if "base64.b64encode" in "".join(cell["source"]):
        cell["outputs"] = []
json.dump(nb, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
PY
    mv "$OUT" "$NB"
fi

# Keep the executed notebook as this run's record (settings, curves, examples, results): <run number>_<EXPERIMENT_NAME>.ipynb
if [ -n "$RUN_ID" ]; then
    RECORD=$(.venv/bin/python -c "
import pandas as pd
row = pd.read_parquet('$RUNS/runs.parquet').iloc[-1]
if 'run_number' in row and isinstance(row.get('EXPERIMENT_NAME'), str):
    print(f'{int(row.run_number):02d}_{row.EXPERIMENT_NAME}.ipynb')
else:
    print(f'{row.run_id}_notebook.ipynb')   # older notebooks without an experiment name
")
    cp "$NB" "$RUNS/$RECORD"
    echo "[run_on_colab] saved the run record: $RUNS/$RECORD"
fi
