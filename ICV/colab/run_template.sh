#!/usr/bin/env bash
# Template from run 36 (ICV test). Copy the notebook next to this script as icv_test.ipynb (or edit the path), set S, the uploads and SKIP_CELLS / cell range, then: bash ICV/colab/run_template.sh > ICV/colab/run.log 2>&1
set -uo pipefail
cd /Users/hosniberker/Projects/cs230
S=cs230-icv-v26
HERE=$(dirname "$0")
LOG="$HERE/run.log"; ( while sleep 60; do [ $(( $(date +%s) - $(stat -f %m "$LOG") )) -gt 3600 ] && { echo "[run] stuck: no progress for 60 min, stopping $S"; colab stop -s "$S"; break; }; done ) & WD=$!
trap 'colab stop -s "$S" || true; kill $WD 2>/dev/null || true' EXIT
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "[run] retry $i: $*"; sleep 15; done; return 1; }

ok=""; for i in $(seq 1 20); do colab new -s "$S" --gpu A100 && { ok=1; break; }; echo "[run] A100 unavailable, retry $i"; sleep 60; done; [ -n "$ok" ] || { echo "[run] failed: no A100"; exit 1; }
MKDIR='import os; [os.makedirs(d, exist_ok=True) for d in ("/content/ICV/runs", "/content/LoRA/runs", "/root/.cache/huggingface")]; print("MKDIR_OK")'
ok=""; for i in 1 2 3 4 5; do echo "$MKDIR" | perl -e 'alarm 180; exec @ARGV' colab exec -s "$S" --timeout 120 2>&1 | grep -q MKDIR_OK && { ok=1; break; }; sleep 15; done
[ -n "$ok" ] || { echo "[run] mkdir failed"; exit 1; }
retry colab upload -s "$S" "$HOME/.cache/huggingface/token" /content/hf_token || exit 1
retry colab upload -s "$S" api_keys/openai_api_key.txt /content/openai_api_key.txt || exit 1
if [ -f ICV/runs/base_dev_answers.json ]; then retry colab upload -s "$S" ICV/runs/base_dev_answers.json /content/ICV/runs/base_dev_answers.json || exit 1; fi
SETUP='import os, shutil
for src, dst in [("/content/hf_token", "/root/.cache/huggingface/token"), ("/content/openai_api_key.txt", "/root/openai_api_key.txt")]:
    if os.path.exists(src): shutil.move(src, dst)
print("SETUP_OK" if all(os.path.exists(p) for p in ["/root/.cache/huggingface/token", "/root/openai_api_key.txt"]) else "SETUP_MISSING")'
ok=""; for i in 1 2 3 4 5; do echo "$SETUP" | perl -e 'alarm 180; exec @ARGV' colab exec -s "$S" --timeout 120 2>&1 | grep -q SETUP_OK && { ok=1; break; }; echo "[run] setup retry $i"; sleep 15; done
[ -n "$ok" ] || { echo "[run] setup failed"; exit 1; }
echo "[run] setup ok"

for f in ICV/runs/diffs_genuine_lies_all_last_reply_token_min10.pt ICV/runs/base_dev_answers_40tok.json ICV/runs/lora08_base_right_ids.json; do retry colab upload -s "$S" "$f" "/content/$f"; done
SKIP_CELLS=26,29,31,32,33 .venv/bin/python "$HERE/drive.py" "$S" "$HERE/icv_test.ipynb" 0 35
echo "[run] notebook exit $?"
echo "[run] finished"
