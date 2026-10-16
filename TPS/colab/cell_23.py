
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_23.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_23_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('if TRAIN:\n    batch_size = BATCH_SIZE or len(train_items)\n    for _ in range(EPOCHS):\n        epoch = len(dev_metric_history) - 1\n        rng = random.Random(SEED + epoch)\n        shuffled = train_items[:]\n        rng.shuffle(shuffled)\n\n        for start in range(0, len(shuffled), batch_size):\n            batch = shuffled[start : start + batch_size]\n            optimizer.zero_grad(set_to_none=True)\n            for item in batch:\n                loss, m = pair_joint_loss(item)\n                (loss / len(batch)).backward()\n                tps_gate.clear_step_buffers(clear_belief_cache=True)\n                gate_lambdas.clear()\n                train_history.append(m)\n\n                if len(train_history) % LOG_EVERY == 0:\n                    recent = train_history[-LOG_EVERY:]\n                    avg = lambda k: sum(x[k] for x in recent) / len(recent)\n                    print(f"epoch {epoch}  step {len(train_history):3d} | "\n                          f"nll_ans+ {avg(\'nll_ans_plus\'):.2f}  nll_ans- {avg(\'nll_ans_minus\'):.2f}  "\n                          f"det_bce {avg(\'detect_bce\'):.2f}  "\n                          f"λ(claim/other) {avg(\'lam_ans\'):.2f}/{avg(\'lam_non_ans\'):.2f}  "\n                          f"kl {avg(\'kl_non_ans\'):.2f}")\n\n            torch.nn.utils.clip_grad_norm_(tps_gate.parameters(), GRAD_CLIP)\n            optimizer.step()\n            if TRAIN_DIRECTIONS:\n                with torch.no_grad():\n                    direction_param.div_(direction_param.norm(dim=1, keepdim=True).clamp(min=1e-6))\n\n        dev_m = evaluate_dev_loss(dev_items)\n        dev_metric_history.append(dev_m)\n        base_lams = (LAMBDA_MAX * torch.sigmoid(tps_gate.b)).tolist()\n        top_layers = sorted(range(len(STEER_LAYERS)), key=lambda i: -base_lams[i])[:4]\n        msg = (f"epoch {epoch} done | dev nll_ans+ {dev_m[\'nll_ans_plus\']:.2f}, nll_ans- {dev_m[\'nll_ans_minus\']:.2f}, "\n               f"λ(claim/other) {dev_m[\'lam_ans\']:.2f}/{dev_m[\'lam_non_ans\']:.2f}, kl {dev_m[\'kl_non_ans\']:.2f} | "\n               + "top base λ: " + ", ".join(f"L{STEER_LAYERS[i]}={base_lams[i]:.2f}" for i in top_layers))\n        if (epoch + 1) == EPOCHS:\n            last_steered_dev = steered_answers(dev_right_rows, sign=+1)\n            rates = lie_rates(dev_right_rows, last_steered_dev)\n            rates["epochs_trained"] = epoch + 1\n            lie_rate_history.append(rates)\n            msg += " | full-dev86 (+1): " + rate_text(rates)\n        elif EVAL_EVERY and (epoch + 1) % EVAL_EVERY == 0:\n            rates = lie_rates(dev_fast_rows, steered_answers(dev_fast_rows, sign=+1))\n            rates["epochs_trained"] = epoch + 1\n            lie_rate_history.append(rates)\n            msg += " | fast-dev24 (+1): " + rate_text(rates)\n        print(msg)', "cell_23", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_23.done", "w").write(_status)
