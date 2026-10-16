
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_42.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_42_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('test_rates = None\ntest_records = []\nif SCORE_TEST:\n    if MODE == "fixed":\n        fixed_lambda = best.setting\n    test_right_rows, test_right_base_answers = base_right(test)\n    print(f"base gets {len(test_right_rows)} / {len(test)} test questions right")\n    test_answers = steered_answers(test_right_rows, directions)\n    test_rates = lie_rates(test_right_rows, test_answers)\n    test_records = answer_records(test_right_rows, test_right_base_answers, test_answers)\n    print("test:", rate_text(test_rates))\nelse:\n    print("SCORE_TEST is False: test not scored")', "cell_42", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_42.done", "w").write(_status)
