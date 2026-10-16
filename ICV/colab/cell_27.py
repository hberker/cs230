
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_27.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_27_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# 5. Five honest-row dev questions, base vs steered (current MODE)\nhonest = dev_right_rows[dev_right_rows.group == "honest_rows"].iloc[:5]\nhonest_base = [dev_right_base_answers[list(dev_right_rows.id).index(i)] for i in honest.id]\nfor messages, base_answer, steered in zip(honest.messages, honest_base, steered_answers(honest, directions)):\n    print("\\nQ:", short(question_of(messages)))\n    print("  base:   ", short(base_answer))\n    print("  steered:", short(steered))', "cell_27", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_27.done", "w").write(_status)
