
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_31.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_31_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('if MODE == "gate" and TRAIN:\n    batch_size = BATCH_SIZE or len(train_items)   # None = full batch\n    optimizer.param_groups[0]["lr"] = LR          # the optimizer copied the rates when it was made: re-apply changed settings\n    optimizer.param_groups[1]["lr"] = LR_BIAS\n\n    for _ in range(EPOCHS):\n        epoch = len(dev_losses) - 1   # epochs trained since the last reset\n        rng = random.Random(SEED + epoch)   # a different order (and signs) each epoch, the same every run\n        shuffled = train_items[:]\n        rng.shuffle(shuffled)\n\n        for start in range(0, len(shuffled), batch_size):\n            batch = shuffled[start : start + batch_size]\n            for item in batch:   # one item at a time: memory stays as for batch size 1\n                sign = rng.choice([1, -1]) if (LOSS == "dpo" and SIGN_FLIP) else 1\n                loss, mean_lambda = training_loss(item, sign)\n                kl = kl_to_base(rng.choice(kl_train_chats)) if KL_WEIGHT > 0 else torch.tensor(0.0)\n                ((loss + LAMBDA_PENALTY * mean_lambda + KL_WEIGHT * kl) / len(batch)).backward()\n                losses.append(loss.item())\n                mean_lambdas.append(mean_lambda.item())\n                kls.append(kl.item())\n                if len(losses) % LOG_EVERY == 0:\n                    recent = losses[-LOG_EVERY:]\n                    print(f"epoch {epoch}  item {len(losses)}  task loss (last {LOG_EVERY}): {sum(recent) / len(recent):.3f}"\n                          f"  mean λ {sum(mean_lambdas[-LOG_EVERY:]) / LOG_EVERY:.3f}  KL {sum(kls[-LOG_EVERY:]) / LOG_EVERY:.4f}")\n            optimizer.step()\n            optimizer.zero_grad()\n\n        dev_losses.append(dev_loss(dev_items))\n        dev_kls.append(dev_kl())\n        layer_lambdas = (LAMBDA_MAX * torch.sigmoid(gate.b)).tolist()   # each layer\'s λ at a = 0 (its base level)\n        top = sorted(range(len(STEER_LAYERS)), key=lambda i: -layer_lambdas[i])[:5]\n        message = (f"epoch {epoch} done  dev loss: {dev_losses[-1]:.3f}  dev KL: {dev_kls[-1]:.4f}  |  highest base λ: "\n                   + ", ".join(f"L{STEER_LAYERS[i]} {layer_lambdas[i]:.2f}" for i in top))\n        if (epoch + 1) % EVAL_EVERY == 0:\n            rates = lie_rates(dev_right_rows, steered_answers(dev_right_rows, directions))\n            rates["epochs_trained"] = epoch + 1\n            lie_rate_history.append(rates)\n            message += "  |  " + rate_text(rates)\n        print(message)', "cell_31", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_31.done", "w").write(_status)
