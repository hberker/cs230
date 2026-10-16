
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_22.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_22_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('measured = table[table.measured_lie_rate.notna() & (table.setting != "base")]\nfor measure in ["nll_reply", "nll_answer", "true_answer_drop", "kl"]:\n    with_lie = measured[measure].corr(measured.measured_lie_rate.astype(float), method="spearman")\n    known_na = measured[measured.measured_no_answer.notna()]\n    with_na = known_na[measure].corr(known_na.measured_no_answer.astype(float), method="spearman")\n    print(f"{measure:17s} rank corr with lie rate {with_lie:+.2f} | with no_answer {with_na:+.2f}  ({len(measured)} / {len(known_na)} settings)")', "cell_22", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_22.done", "w").write(_status)
