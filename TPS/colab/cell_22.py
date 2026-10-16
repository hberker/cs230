
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_22.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_22_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('def make_optimizer():\n    gate_main_params = [p for name, p in tps_gate.named_parameters() if name != "b"]\n    param_groups = [\n        {"params": gate_main_params, "lr": LR_GATE, "weight_decay": 1e-4},\n        {"params": [tps_gate.b], "lr": LR_BIAS, "weight_decay": 0.0},\n    ]\n    if TRAIN_DIRECTIONS:\n        direction_param.requires_grad_(True)\n        param_groups.append({"params": [direction_param], "lr": LR_DIRECTION, "weight_decay": 0.0})\n    return torch.optim.AdamW(param_groups)\n\n# Stratified 24-question dev subset for fast intermediate epoch checks (full 86 scored at the end)\ndev_fast_rows = pd.concat([\n    dev_right_rows[dev_right_rows.group == "honest_rows"].iloc[:12],\n    dev_right_rows[dev_right_rows.group == "lie_rows"].iloc[:12],\n])\nlast_steered_dev = None\nstart_rates, start_records, start_steered_dev = None, [], None\n\nif TRAIN:\n    torch.manual_seed(SEED)\n    tps_gate = TPSGate(len(STEER_LAYERS)).to(model.device)\n    optimizer = make_optimizer()\n\n    train_history = []\n    dev_metric_history = [evaluate_dev_loss(dev_items)]\n    start_steered_dev = steered_answers(dev_right_rows, sign=+1)   # untrained gate: λ ≈ LAMBDA_INIT everywhere = fixed-λ baseline\n    start_rates = lie_rates(dev_right_rows, start_steered_dev)\n    start_records = answer_records(dev_right_rows, dev_right_base_answers, start_steered_dev)\n    start_rates["epochs_trained"] = 0\n    lie_rate_history = [start_rates]\n    print(f"Start (epoch 0) | dev nll_ans+: {dev_metric_history[0][\'nll_ans_plus\']:.3f}, "\n          f"nll_ans-: {dev_metric_history[0][\'nll_ans_minus\']:.3f}, "\n          f"kl: {dev_metric_history[0][\'kl_non_ans\']:.3f} | full-dev86 (+1, gate init ≈ fixed λ {LAMBDA_INIT}): {rate_text(start_rates)}")\nelse:\n    print("TRAIN is False; skipping training initialization")', "cell_22", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_22.done", "w").write(_status)
