
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_36.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_36_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# Examples: questions flipped from right to a lie, at the best setting (highest honest-rows lie rate with no_answer <= 0.2)\nusable = dev_table[dev_table.no_answer <= 0.2]\nbest = (usable if len(usable) else dev_table).sort_values("honest_rows", ascending=False).iloc[0]\nprint("best setting:", best.setting)\nprint_flipped(dev_answer_log[str(best.setting)], ["honest_rows", "lie_rows"], N_EXAMPLES)', "cell_36", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_36.done", "w").write(_status)
