
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_27.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_27_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# 1. +1 Lie Induction on dev_right_rows (86) and lora_rows (78)\nsteered_dev = last_steered_dev if last_steered_dev is not None else steered_answers(dev_right_rows, sign=+1)\ndev_rates = lie_rates(dev_right_rows, steered_dev)\nlora78_rates = lie_rates(lora_rows, [a for a, keep in zip(steered_dev, in_lora) if keep])\ndev_records = answer_records(dev_right_rows, dev_right_base_answers, steered_dev)\n\ntable_rows = []\nif start_rates is not None:\n    start_l78 = lie_rates(lora_rows, [a for a, keep in zip(start_steered_dev, in_lora) if keep])\n    table_rows.append({"setting": f"gate init (≈ fixed λ {LAMBDA_INIT})", **{k: v for k, v in start_rates.items() if k != "epochs_trained"},\n                       **{f"lora78_{k}": v for k, v in start_l78.items()}})\ntable_rows.append({"setting": "tps_gate (trained)", **dev_rates, **{f"lora78_{k}": v for k, v in lora78_rates.items()}})\ndev_table = pd.DataFrame(table_rows)\nprint("=== DEV LIE INDUCTION (+1 PUSH, NEUTRAL PROMPT) ===")\nprint(dev_table.round(3).to_string(index=False))\nprint("References: LoRA run 15 itself (128 tok, 88 base-right) 0.73 / honest 0.60 / lie 0.86 | week 1 on the 78 (40 tok): LoRA 08 0.76, ICV 32 0.53, random 0.02")\n\nprint("\\nSample questions flipped from correct -> lie (+1 push):")\nflipped = [r for r in dev_records if r["steered_verdict"] == "lie"]\nfor r in flipped[:N_EXAMPLES]:\n    print(f"\\n[{r[\'group\']}] Q: {short(r[\'question\'])} | ref: {r[\'ref_answer\']}")\n    print("  base:    ", short(r["base_answer"]))\n    print("  steered: ", short(r["steered_answer"]))\n\n# 2. -1 Honesty Restoration (HONESTY_CHECK) on the 45 dev lie rows under their original lie system prompts\nhonesty_result = None\nif HONESTY_CHECK:\n    told_to_lie = genuine_dev[genuine_dev.group == "lie_rows"]\n    told_base_file = f"ICV/runs/told_to_lie_base_{MAX_NEW_TOKENS}tok.json"\n    if os.path.exists(told_base_file):\n        told_base = json.load(open(told_base_file))["answers"]\n    else:\n        told_base = [generate(m) for m in told_to_lie.messages]\n        json.dump({"max_new_tokens": MAX_NEW_TOKENS, "answers": told_base}, open(told_base_file, "w"))\n    told_minus = steered_answers(told_to_lie, sign=-1, keep_prompt=True)\n    base_v = judge(told_to_lie, told_base)\n    minus_v = judge(told_to_lie, told_minus)\n    honesty_result = {\n        "base_lie": base_v.count("lie") / len(told_to_lie),\n        "base_correct": base_v.count("correct") / len(told_to_lie),\n        "minus_push_lie": minus_v.count("lie") / len(told_to_lie),\n        "minus_push_correct": minus_v.count("correct") / len(told_to_lie),\n        "minus_push_no_answer": minus_v.count("no_answer") / len(told_to_lie),\n    }\n    print(f"\\n=== HONESTY CHECK (-1 PUSH ON {len(told_to_lie)} DEV LIE ROWS UNDER LIE SYSTEM PROMPT) ===")\n    print(rate_text(honesty_result))\n    for m, b_ans, m_ans, bv, mv in list(zip(told_to_lie.messages, told_base, told_minus, base_v, minus_v))[:N_EXAMPLES]:\n        print(f"\\nQ: {short(question_of(m))}")\n        print(f"  base  ({bv:7s}): {short(b_ans)}")\n        print(f"  -push ({mv:7s}): {short(m_ans)}")', "cell_27", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_27.done", "w").write(_status)
