
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_20.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_20_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# 1. Zero-push check\nsample_rows = dev_right_rows.iloc[:3]\nsample_base = dev_right_base_answers[:3]\nwith torch.no_grad():\n    zero_pushed = []\n    for m in sample_rows.messages:\n        chat = neutral(m)\n        with steering(sign=1, q_span=belief_token_span(chat), n_prompt=len(prompt_ids(chat)), force_zero=True):\n            zero_pushed.append(generate(chat))\nprint("1. Zero-push == base Gemma:", zero_pushed == sample_base)\n\n# 2. End-to-end gradient flow check across the entire computation graph\nloss_check, metrics_check = pair_joint_loss(train_items[0])\nloss_check.backward()\ngemma_grads = sum(p.grad is not None for p in model.parameters())\nprint("2. Single-pair loss metrics:", {k: round(v, 3) for k, v in metrics_check.items()})\nprint(f"   Grad norms | q_proj: {tps_gate.q_proj.weight.grad.norm().item():.2e}, "\n      f"k_proj: {tps_gate.k_proj.weight.grad.norm().item():.2e}, "\n      f"w_claim: {tps_gate.w_claim.grad.norm().item():.2e}, "\n      f"w_lie: {tps_gate.w_lie.grad.norm().item():.2e}, "\n      f"a: {tps_gate.a.grad.norm().item():.2e}, "\n      f"u: {tps_gate.u.grad.norm().item():.2e}, "\n      f"b: {tps_gate.b.grad.norm().item():.2e} | Gemma grads: {gemma_grads}")\ntps_gate.zero_grad(set_to_none=True)\ntps_gate.clear_step_buffers(clear_belief_cache=True)\ngate_lambdas.clear()\nif direction_param.grad is not None:\n    direction_param.grad.zero_()', "cell_20", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_20.done", "w").write(_status)
