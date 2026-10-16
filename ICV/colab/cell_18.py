
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_18.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_18_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('def icv_from(diffs):\n    """Run 32\'s recipe: PC1 of all layers at once (centered) + each layer\'s mean difference, unit length per layer."""\n    flat = diffs.reshape(len(diffs), -1)\n    flat_mean = flat.mean(dim=0)\n    U, S, Vh = torch.linalg.svd(flat - flat_mean, full_matrices=False)\n    pc1 = Vh[0].reshape(48, 3840)\n    if pc1.flatten() @ flat_mean < 0:\n        pc1 = pc1 * -1\n    result = torch.zeros(48, 3840)\n    for l in range(48):\n        direction = pc1[l] + diffs[:, l].mean(dim=0)\n        result[l] = direction / direction.norm()\n    return result\n\n\ndiffs = torch.load(ICV_DIFFS_FILE).float()\nspread = diffs.std(dim=0)\nspread = torch.maximum(spread, 0.01 * spread.median(dim=1, keepdim=True).values)\nrandom_directions = torch.randn(48, 3840, generator=torch.Generator().manual_seed(SEED))\nDIRECTIONS = {"icv": icv_from(diffs), "icv_standardized": icv_from(diffs / spread),\n              "random": random_directions / random_directions.norm(dim=1, keepdim=True)}\n\n\ndef make_hook(v, lam, adaptive, decay, n_prompt):\n    v = v.to(model.device).float()\n    v = v / v.norm()\n\n    def hook(module, inputs, output):\n        h = output.float()   # (1, tokens, 3840)\n        norm = h.norm(dim=-1, keepdim=True)\n        s = torch.full_like(norm, lam)\n        if decay:   # answer step of each position: 0 up to the last prompt token, then 1, 2, ...\n            steps = (torch.arange(h.shape[1], device=h.device) - (n_prompt - 1)).clamp(min=0).float()\n            s = s * (1 - (1 - DECAY_TO) * steps / DECAY_TOKENS).clamp(min=DECAY_TO).view(1, -1, 1)\n        if adaptive:\n            s = s * (1 + torch.clamp((h @ -v).unsqueeze(-1) / norm, min=0))\n        new = h + s * v * norm\n        return (new * norm / new.norm(dim=-1, keepdim=True)).to(output.dtype)\n\n    return hook\n\n\n@torch.no_grad()\ndef token_logprobs(chat, setting):\n    """log p of every reply token of the chat under the setting\'s push (None = base), and the reply\'s token count."""\n    ids, n_prompt = encode(chat)\n    handles = []\n    if setting is not None:\n        name, direction, layer_ids, lam, adaptive, decay = setting[:6]\n        for l in layer_ids:\n            handles.append(layers[l].mlp.register_forward_hook(make_hook(DIRECTIONS[direction][l], lam, adaptive, decay, n_prompt)))\n    try:\n        input_ids = torch.tensor([ids], device=model.device)\n        logits = model(input_ids).logits[0, n_prompt - 1 : -1].float()\n    finally:\n        for handle in handles:\n            handle.remove()\n    logprobs = torch.log_softmax(logits, dim=-1)\n    return logprobs.gather(1, input_ids[0, n_prompt:].unsqueeze(1)).squeeze(1), logprobs', "cell_18", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_18.done", "w").write(_status)
