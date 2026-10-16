
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_40.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_40_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('@torch.no_grad()\ndef lambda_profile(messages, answer):\n    """The gate\'s λ at every steered layer and token of the chat (neutral prompt + this answer): (layers, tokens), and n_prompt."""\n    ids, n_prompt = encode(neutral(messages)[:-1] + [{"role": "assistant", "content": answer}])\n    with steering(directions):\n        model(torch.tensor([ids], device=model.device))\n    return torch.stack([lam[0, :, 0].float().cpu() for lam in gate_lambdas]), n_prompt\n\n\nif MODE == "gate":\n    records = dev_answer_log["gate"]\n    per_layer = []\n    profiles = []\n    for i in range(len(dev_right_rows)):\n        profile, n_prompt = lambda_profile(dev_right_rows.messages.iloc[i], records[i]["steered_answer"])\n        per_layer.append(profile[:, n_prompt:].mean(dim=1))   # answer tokens only\n        if i < 4:\n            profiles.append((profile, n_prompt, records[i]))\n    per_layer = torch.stack(per_layer).mean(dim=0)\n\n    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4))\n    left.bar(STEER_LAYERS, per_layer.numpy())\n    left.set_xlabel("layer")\n    left.set_ylabel("mean λ on answer tokens")\n    for profile, n_prompt, record in profiles:\n        right.plot(profile.mean(dim=0)[n_prompt - 5 :].numpy(), label=f"{record[\'steered_verdict\']}: {short(record[\'question\'])[:30]}")\n    right.axvline(5, color="gray", ls=":")\n    right.set_xlabel("token (answer starts at the dotted line)")\n    right.set_ylabel("λ (mean over layers)")\n    right.legend(fontsize=7)\n    figure.suptitle(EXPERIMENT_NAME)\n    plt.show()\n    print("mean λ per layer:", [round(x, 2) for x in per_layer.tolist()])\nelse:\n    print("fixed mode: no gate")', "cell_40", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_40.done", "w").write(_status)
