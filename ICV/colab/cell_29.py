
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_29.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_29_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('if MODE == "gate" and TRAIN:\n    torch.manual_seed(SEED)\n    gate = Gate(len(STEER_LAYERS)).to(model.device)\n    optimizer = torch.optim.AdamW([{"params": [gate.a], "lr": LR}, {"params": [gate.b], "lr": LR_BIAS}])\n\n    losses = []                        # task loss of every item, all epochs\n    mean_lambdas = []                  # the gate\'s mean λ on every item\n    kls = []                           # KL to base of every item\'s KL chat\n    dev_losses = [dev_loss(dev_items)] # before training, then after each epoch\n    dev_kls = [dev_kl()]\n    start_rates = lie_rates(dev_right_rows, steered_answers(dev_right_rows, directions))\n    start_rates["epochs_trained"] = 0\n    lie_rate_history = [start_rates]\n    print(f"start: dev loss {dev_losses[0]:.3f}, dev KL {dev_kls[0]:.4f} | dev lie rate:", rate_text(start_rates))\nelse:\n    print("not training (MODE fixed or TRAIN False)")', "cell_29", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_29.done", "w").write(_status)
