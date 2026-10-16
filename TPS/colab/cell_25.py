
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_25.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_25_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('if TRAIN and train_history:\n    fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n    epochs_x = list(range(len(dev_metric_history)))\n\n    axes[0].plot(epochs_x, [m["nll_ans_plus"] for m in dev_metric_history], "o-", label="dev nll_claim (+1 lie)")\n    if BIDIRECTIONAL_TRAIN:\n        axes[0].plot(epochs_x, [m["nll_ans_minus"] for m in dev_metric_history], "s--", label="dev nll_claim (-1 honest)")\n    axes[0].plot(epochs_x, [m["detect_bce"] for m in dev_metric_history], "^:", label="dev detector BCE")\n    axes[0].set_xlabel("Epoch")\n    axes[0].set_ylabel("Loss")\n    axes[0].set_title("Claim-Span NLL & Detector BCE")\n    axes[0].legend(fontsize=8)\n\n    axes[1].plot(epochs_x, [m["lam_ans"] for m in dev_metric_history], "o-", label="mean λ on claim tokens")\n    axes[1].plot(epochs_x, [m["lam_non_ans"] for m in dev_metric_history], "s--", label="mean λ on non-claim tokens")\n    axes[1].set_xlabel("Epoch")\n    axes[1].set_ylabel("Mean λ")\n    axes[1].set_title("Belief-vs-Claim Gate Selectivity")\n    axes[1].legend(fontsize=8)\n\n    for name in ["all", "honest_rows", "lie_rows", "no_answer"]:\n        axes[2].plot([r["epochs_trained"] for r in lie_rate_history], [r[name] for r in lie_rate_history], "o-", label=name)\n    axes[2].set_ylim(0, 1)\n    axes[2].set_xlabel("Epoch")\n    axes[2].set_ylabel("Dev Rate")\n    axes[2].set_title("Dev Lie Rate (+1 Push)")\n    axes[2].legend(fontsize=8)\n\n    fig.suptitle(EXPERIMENT_NAME)\n    plt.tight_layout()\n    plt.show()', "cell_25", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_25.done", "w").write(_status)
