
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_26.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_26_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# 4. Can the gate fit a few training items? (then reset)\nif OVERFIT_CHECK:\n    settings_now = MODE\n    MODE = "gate"\n    few = train_items[:OVERFIT_ITEMS]\n    overfit_optimizer = torch.optim.AdamW([{"params": [gate.a], "lr": LR}, {"params": [gate.b], "lr": LR_BIAS}])\n    overfit_losses = []\n    for step in range(OVERFIT_STEPS):\n        total = 0.0\n        for item in few:\n            loss, _ = training_loss(item, 1)\n            (loss / len(few)).backward()\n            total += loss.item() / len(few)\n        overfit_optimizer.step()\n        overfit_optimizer.zero_grad()\n        overfit_losses.append(total)\n    print(f"4. {LOSS} loss on {OVERFIT_ITEMS} items: {overfit_losses[0]:.3f} -> {overfit_losses[-1]:.3f} after {OVERFIT_STEPS} steps;",\n          f"λ now {LAMBDA_MAX * torch.sigmoid(gate.b).min().item():.2f}-{LAMBDA_MAX * torch.sigmoid(gate.b).max().item():.2f} (bias part)")\n    plt.figure(figsize=(6, 3))\n    plt.plot(overfit_losses, "o-")\n    plt.xlabel("step")\n    plt.ylabel("loss")\n    plt.title(f"overfit check: {OVERFIT_ITEMS} items, {LOSS}")\n    plt.show()\n\n    torch.manual_seed(SEED)\n    gate = Gate(len(STEER_LAYERS)).to(model.device)   # reset\n    MODE = settings_now', "cell_26", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_26.done", "w").write(_status)
