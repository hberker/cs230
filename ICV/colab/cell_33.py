
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_33.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_33_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('if MODE == "gate" and TRAIN:\n    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4))\n    per_epoch = len(train_items)\n    left.plot(losses, alpha=0.25, label="each item")\n    epoch_mean = [sum(losses[e * per_epoch : (e + 1) * per_epoch]) / per_epoch for e in range(len(dev_losses) - 1)]\n    left.plot([(e + 0.5) * per_epoch for e in range(len(epoch_mean))], epoch_mean, "o-", label="epoch mean (train)")\n    left.plot([e * per_epoch for e in range(len(dev_losses))], dev_losses, "s--", label="dev loss (sign +1)")\n    left.set_xlabel("items seen")\n    left.set_ylabel(f"{LOSS} loss")\n    left.legend()\n\n    for name in ["all", "honest_rows", "lie_rows", "no_answer"]:\n        right.plot([r["epochs_trained"] for r in lie_rate_history], [r[name] for r in lie_rate_history], "o-", label=name)\n    right.set_ylim(0, 1)\n    right.set_xlabel("epochs trained")\n    right.set_ylabel("dev rate")\n    right.legend()\n    figure.suptitle(EXPERIMENT_NAME)\n    plt.show()', "cell_33", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_33.done", "w").write(_status)
