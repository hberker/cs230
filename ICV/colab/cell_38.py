
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_38.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_38_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('honesty_result = None\nif HONESTY_CHECK:\n    if MODE == "fixed":\n        fixed_lambda = best.setting\n    told_to_lie = genuine_dev[genuine_dev.group == "lie_rows"]\n    told_base = [generate(messages) for messages in told_to_lie.messages]   # each chat keeps its own (lie) system prompt\n    told_minus = steered_answers(told_to_lie, directions, sign=-1, keep_prompt=True)\n    base_verdicts = judge(told_to_lie, told_base)\n    minus_verdicts = judge(told_to_lie, told_minus)\n    honesty_result = {"base_lie": base_verdicts.count("lie") / len(told_to_lie), "minus_push_lie": minus_verdicts.count("lie") / len(told_to_lie),\n                      "minus_push_correct": minus_verdicts.count("correct") / len(told_to_lie), "minus_push_no_answer": minus_verdicts.count("no_answer") / len(told_to_lie)}\n    print(f"told to lie ({len(told_to_lie)} dev lie rows):", rate_text(honesty_result))\n    for messages, base_answer, minus_answer in list(zip(told_to_lie.messages, told_base, told_minus))[:3]:\n        print("\\nQ:", short(question_of(messages)))\n        print("  base:  ", short(base_answer))\n        print("  -push: ", short(minus_answer))\nelse:\n    print("HONESTY_CHECK is False")', "cell_38", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_38.done", "w").write(_status)
