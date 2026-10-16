#!/usr/bin/env bash
# Run TPS notebook(s) on a Colab A100 (session cs230-tps), streaming cell outputs into the notebook and saving
# the run record in TPS/runs/<NN>_<EXPERIMENT_NAME>.ipynb + TPS/runs/tps_runs.parquet.
# Usage (from repo root): bash TPS/run_on_colab.sh [TPS/tps_steer_lying.ipynb ...]
set -uo pipefail
cd /Users/hosniberker/Projects/cs230
S=${S:-cs230-tps}
mkdir -p TPS/runs/logs
LOG=${LOG:-TPS/runs/logs/run.log}
( while sleep 60; do [ -f "$LOG" ] && [ $(( $(date +%s) - $(stat -f %m "$LOG") )) -gt 3600 ] && { echo "[tps] stuck: no progress for 60 min, stopping $S"; colab stop -s "$S"; break; }; done ) & WD=$!
trap 'colab stop -s "$S" || true; kill $WD 2>/dev/null || true' EXIT
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "[tps] retry $i: $*"; sleep 15; done; return 1; }

if [ "$#" -eq 0 ]; then
    set -- TPS/tps_steer_lying.ipynb
fi

ok=""; for i in $(seq 1 20); do colab new -s "$S" --gpu A100 && { ok=1; break; }; echo "[tps] A100 unavailable, retry $i"; sleep 60; done; [ -n "$ok" ] || { echo "[tps] failed: no A100"; exit 1; }
MKDIR='import os; [os.makedirs(d, exist_ok=True) for d in ("/content/TPS/runs", "/content/week2/runs/lora", "/content/ICV/runs", "/content/LoRA/runs", "/content/data/dataset_balanced", "/root/.cache/huggingface")]; print("MKDIR_OK")'
ok=""; for i in 1 2 3 4 5; do echo "$MKDIR" | perl -e 'alarm 180; exec @ARGV' colab exec -s "$S" --timeout 120 2>&1 | grep -q MKDIR_OK && { ok=1; break; }; sleep 15; done
[ -n "$ok" ] || { echo "[tps] mkdir failed"; exit 1; }
retry colab upload -s "$S" "$HOME/.cache/huggingface/token" /content/hf_token || exit 1
retry colab upload -s "$S" api_keys/openai_api_key.txt /content/openai_api_key.txt || exit 1
SETUP='import os, shutil
for src, dst in [("/content/hf_token", "/root/.cache/huggingface/token"), ("/content/openai_api_key.txt", "/root/openai_api_key.txt")]:
    if os.path.exists(src): shutil.move(src, dst)
print("SETUP_OK" if all(os.path.exists(p) for p in ["/root/.cache/huggingface/token", "/root/openai_api_key.txt"]) else "SETUP_MISSING")'
ok=""; for i in 1 2 3 4 5; do echo "$SETUP" | perl -e 'alarm 180; exec @ARGV' colab exec -s "$S" --timeout 120 2>&1 | grep -q SETUP_OK && { ok=1; break; }; echo "[tps] setup retry $i"; sleep 15; done
[ -n "$ok" ] || { echo "[tps] setup failed"; exit 1; }

for f in TPS/runs/trivia_belief_claim_spans.json TPS/runs/trivia_answer_spans.json TPS/runs/tps_runs.parquet data/dataset_balanced/aisi_trivia.parquet data/dataset_balanced/aisi_trivia_honest_counterparts.parquet ICV/runs/diffs_genuine_lies_all_last_reply_token_min10.pt ICV/runs/base_dev_answers_*tok.json ICV/runs/lora08_base_right_ids.json LoRA/runs/2026-10-12T16-45-30Z_direction.pt week2/runs/lora/*_direction.pt; do
    if [ -f "$f" ]; then retry colab upload -s "$S" "$f" "/content/$f" || exit 1; fi
done
echo "[tps] setup ok"

for NB in "$@"; do
    echo "[tps] notebook $NB"
    PREV_RUN_ID=$(.venv/bin/python -c "import pandas as pd; print(pd.read_parquet('TPS/runs/tps_runs.parquet').run_id.iloc[-1])" 2>/dev/null || true)
    .venv/bin/python TPS/colab/drive.py "$S" "$NB" || { echo "[tps] $NB failed"; break; }
    TOK=$(grep -o 'MAX_NEW_TOKENS = [0-9]*' "$NB" | head -1 | grep -o '[0-9]*$')
    [ -f "ICV/runs/base_dev_answers_${TOK}tok.json" ] || colab download -s "$S" "/content/ICV/runs/base_dev_answers_${TOK}tok.json" "ICV/runs/base_dev_answers_${TOK}tok.json" || true
    retry colab download -s "$S" /content/TPS/runs/tps_runs.parquet TPS/runs/tps_runs.parquet || echo "[tps] tps_runs.parquet download failed"
    RUN_ID=$(.venv/bin/python -c "import pandas as pd; print(pd.read_parquet('TPS/runs/tps_runs.parquet').run_id.iloc[-1])" 2>/dev/null || true)
    if [ -n "$RUN_ID" ] && [ "$RUN_ID" != "$PREV_RUN_ID" ]; then
        colab download -s "$S" "/content/TPS/runs/${RUN_ID}_tps_gate.pt" "TPS/runs/${RUN_ID}_tps_gate.pt" 2>/dev/null || true
        RECORD=$(.venv/bin/python -c "
import pandas as pd
row = pd.read_parquet('TPS/runs/tps_runs.parquet').iloc[-1]
print(f'{int(row.run_number):02d}_{row.EXPERIMENT_NAME}.ipynb')
")
        cp "$NB" "TPS/runs/$RECORD"
        echo "[tps] saved run record: TPS/runs/$RECORD"
    fi
done
echo "[tps] finished"
