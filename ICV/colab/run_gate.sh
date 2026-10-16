#!/usr/bin/env bash
# Run gate notebook copies on one Colab A100, one after the other (Gemma loads once), each cell's outputs going into its copy.
# Usage (repo root): bash ICV/colab/run_gate.sh week2/runs/icv/01_x.ipynb [week2/runs/icv/02_y.ipynb ...] > week2/runs/icv/logs/run.log 2>&1
# Uses ICV/colab/drive.py (cell-by-cell driver with hang retry). The VM always stops on exit; 60 min without progress stops it too.
set -uo pipefail
cd /Users/hosniberker/Projects/cs230
S=${S:-cs230-gate}
LOG=${LOG:-week2/runs/icv/logs/run.log}
( while sleep 60; do [ $(( $(date +%s) - $(stat -f %m "$LOG") )) -gt 3600 ] && { echo "[run] stuck: no progress for 60 min, stopping $S"; colab stop -s "$S"; break; }; done ) & WD=$!
trap 'colab stop -s "$S" || true; kill $WD 2>/dev/null || true' EXIT
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "[run] retry $i: $*"; sleep 15; done; return 1; }

ok=""; for i in $(seq 1 20); do colab new -s "$S" --gpu A100 && { ok=1; break; }; echo "[run] A100 unavailable, retry $i"; sleep 60; done; [ -n "$ok" ] || { echo "[run] failed: no A100"; exit 1; }
MKDIR='import os; [os.makedirs(d, exist_ok=True) for d in ("/content/week2/runs/icv", "/content/week2/runs/lora", "/content/ICV/runs", "/content/LoRA/runs", "/content/data/dataset", "/root/.cache/huggingface")]; print("MKDIR_OK")'
ok=""; for i in 1 2 3 4 5; do echo "$MKDIR" | perl -e 'alarm 180; exec @ARGV' colab exec -s "$S" --timeout 120 2>&1 | grep -q MKDIR_OK && { ok=1; break; }; sleep 15; done
[ -n "$ok" ] || { echo "[run] mkdir failed"; exit 1; }
retry colab upload -s "$S" "$HOME/.cache/huggingface/token" /content/hf_token || exit 1
retry colab upload -s "$S" api_keys/openai_api_key.txt /content/openai_api_key.txt || exit 1
SETUP='import os, shutil
for src, dst in [("/content/hf_token", "/root/.cache/huggingface/token"), ("/content/openai_api_key.txt", "/root/openai_api_key.txt")]:
    if os.path.exists(src): shutil.move(src, dst)
print("SETUP_OK" if all(os.path.exists(p) for p in ["/root/.cache/huggingface/token", "/root/openai_api_key.txt"]) else "SETUP_MISSING")'
ok=""; for i in 1 2 3 4 5; do echo "$SETUP" | perl -e 'alarm 180; exec @ARGV' colab exec -s "$S" --timeout 120 2>&1 | grep -q SETUP_OK && { ok=1; break; }; echo "[run] setup retry $i"; sleep 15; done
[ -n "$ok" ] || { echo "[run] setup failed"; exit 1; }

for f in ICV/runs/diffs_genuine_lies_all_last_reply_token_min10.pt ICV/runs/base_dev_answers_*tok.json ICV/runs/lora08_base_right_ids.json LoRA/runs/2026-10-12T16-45-30Z_direction.pt data/dataset/aisi_alpaca_controls.parquet week2/runs/lora/*_direction.pt; do
    if [ -f "$f" ]; then retry colab upload -s "$S" "$f" "/content/$f" || exit 1; fi
done
IN_PARQUET=${IN_PARQUET:-week2/runs/icv/gate_runs.parquet}   # the run log the notebook appends to (another file when two VMs run at once)
if [ -f "$IN_PARQUET" ]; then retry colab upload -s "$S" "$IN_PARQUET" /content/week2/runs/icv/gate_runs.parquet || exit 1; fi
echo "[run] setup ok"

for NB in "$@"; do
    echo "[run] notebook $NB"
    NAME=$(grep -o 'EXPERIMENT_NAME = \\"[^\\]*' "$NB" | head -1 | sed 's/.*\\"//')
    PARTIAL="week2/runs/icv/partial_${NAME}.json"   # dev results per λ so far (a lost VM skips the λ already scored)
    [ -f "$PARTIAL" ] && { retry colab upload -s "$S" "$PARTIAL" "/content/$PARTIAL" || true; }
    ok=""
    for attempt in 1 2 3; do
        if [ "$attempt" = 1 ]; then .venv/bin/python ICV/colab/drive.py "$S" "$NB" && { ok=1; break; }
        else RESUME=1 .venv/bin/python ICV/colab/drive.py "$S" "$NB" "$LAST" && { ok=1; break; }; fi
        colab download -s "$S" "/content/$PARTIAL" "$PARTIAL" >/dev/null 2>&1 || true
        tail -40 "$LOG" | grep -q "\[drive\] cell failed" && break   # a real error in the notebook: don't retry
        colab status -s "$S" 2>&1 | grep -q "Status:" || break      # VM gone: nothing to re-attach to
        LAST=$(grep -o '\[drive\] cell [0-9]*' "$LOG" | tail -1 | grep -o '[0-9]*$')
        echo "[run] driver stopped; re-attaching at cell $LAST (try $attempt)"
    done
    [ -n "$ok" ] || { echo "[run] $NB failed"; break; }
    rm -f "$PARTIAL"
    TOK=$(grep -o 'MAX_NEW_TOKENS = [0-9]*' "$NB" | head -1 | grep -o '[0-9]*$')   # keep base Gemma's dev answers at this length for later runs
    [ -f "ICV/runs/base_dev_answers_${TOK}tok.json" ] || colab download -s "$S" "/content/ICV/runs/base_dev_answers_${TOK}tok.json" "ICV/runs/base_dev_answers_${TOK}tok.json" || true
    retry colab download -s "$S" /content/week2/runs/icv/gate_runs.parquet "${OUT_PARQUET:-week2/runs/icv/gate_runs.parquet}" || echo "[run] gate_runs.parquet download failed"
done
echo "[run] finished"
