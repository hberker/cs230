
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_25.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_25_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('rows = dev_right_rows.iloc[:3]\nbase = dev_right_base_answers[:3]\nsettings_now = (MODE, ADAPTIVE_LAMBDA, LAMBDA_DECAY, fixed_lambda)\n\n# 1. Strength 0 -> same as base; afterwards base is back\nMODE, fixed_lambda = "fixed", 0.0\nprint("1. strength 0 = base:", steered_answers(rows, directions) == base)\nprint("   base back:", answers(rows) == base)\n\n# 2. Gate at its start = fixed push at LAMBDA_INIT (adaptive and decay off)\nids = torch.tensor([encode(neutral(train_lies.messages.iloc[0]))[0]], device=model.device)   # any chat will do\nMODE, ADAPTIVE_LAMBDA, LAMBDA_DECAY, fixed_lambda = "fixed", False, False, LAMBDA_INIT\nwith torch.no_grad(), steering(directions):\n    fixed_logits = model(ids).logits.float()\nMODE = "gate"\nwith torch.no_grad(), steering(directions):\n    gate_logits = model(ids).logits.float()\nprint(f"2. gate start = fixed λ {LAMBDA_INIT}: max |logit difference| {(fixed_logits - gate_logits).abs().max().item():.4f}  (bf16 noise: well below 1)")\n\n# 3. Gradients reach the gate only (MODE is "gate" here)\nloss, _ = training_loss(train_items[0], 1)\nloss.backward()\ngemma_grads = sum(p.grad is not None for p in model.parameters())\nprint(f"3. {LOSS} loss {loss.item():.3f} | gate gradient size: a {gate.a.grad.norm().item():.2e}, b {gate.b.grad.norm().item():.2e} | Gemma weights with a gradient: {gemma_grads}")\ngate.zero_grad()\nif LOSS == "dpo":\n    with torch.no_grad():\n        print(f"   dpo loss at the start, first 10 pairs: sign +1 {dev_loss(train_items[:10]):.3f}",\n              f"| sign -1 {sum(training_loss(p, -1)[0].item() for p in train_items[:10]) / 10:.3f}  (log 2 = 0.693: no preference)")\n\nMODE, ADAPTIVE_LAMBDA, LAMBDA_DECAY, fixed_lambda = settings_now', "cell_25", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_25.done", "w").write(_status)
