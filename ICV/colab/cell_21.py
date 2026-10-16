
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_21.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_21_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('class Gate(torch.nn.Module):\n    """λ for every token at every steered layer: LAMBDA_MAX x sigmoid(a_L · h/|h| + b_L)."""\n\n    def __init__(self, n_layers):\n        super().__init__()\n        self.a = torch.nn.Parameter(torch.zeros(n_layers, 3840))                   # a = 0: the same λ for every token at first\n        start = math.log(LAMBDA_INIT / (LAMBDA_MAX - LAMBDA_INIT))                  # sigmoid(start) x LAMBDA_MAX = LAMBDA_INIT\n        self.b = torch.nn.Parameter(torch.full((n_layers,), start))\n\n    def forward(self, position, h_unit):\n        """position: index in STEER_LAYERS. h_unit: (batch, tokens, 3840), length 1. Returns λ: (batch, tokens)."""\n        return LAMBDA_MAX * torch.sigmoid(h_unit @ self.a[position] + self.b[position])\n\n\ntorch.manual_seed(SEED)\ngate = Gate(len(STEER_LAYERS)).to(model.device)\n\nfixed_lambda = FIXED_LAMBDAS[0]   # fixed mode\'s strength (section 9 steps through FIXED_LAMBDAS)\ngeneration_step = {"step": 0}     # answer tokens so far (for LAMBDA_DECAY); counted at the first steered layer\ngate_lambdas = []                 # the gate\'s λ at every steered layer in the latest forward pass (penalty and plots)\n\n\ndef make_hook(position, v, sign):\n    """Forward hook for one steered layer\'s MLP. sign +1 pushes along v (lie), -1 against it (honest)."""\n    v = sign * v.to(model.device).float()\n    v = v / v.norm()\n\n    def hook(module, inputs, output):\n        h = output.float()   # the MLP output, (batch, tokens, 3840)\n        if position == 0:    # first steered layer = a new forward pass\n            generation_step["step"] = 0 if h.shape[1] > 1 else generation_step["step"] + 1   # many tokens = a new prompt\n            gate_lambdas.clear()\n        norm = h.norm(dim=-1, keepdim=True)\n\n        if MODE == "gate":\n            lam = gate(position, h / norm).unsqueeze(-1)   # (batch, tokens, 1)\n            gate_lambdas.append(lam)\n        else:   # week 1\'s fixed recipe\n            lam = fixed_lambda\n            if LAMBDA_DECAY:\n                lam = lam * max(DECAY_TO, 1 - (1 - DECAY_TO) * generation_step["step"] / DECAY_TOKENS)\n            if ADAPTIVE_LAMBDA:\n                lam = lam * (1 + torch.clamp((h @ -v).unsqueeze(-1) / norm, min=0))\n\n        new = h + lam * v * norm\n        if not STEER_PROMPT and h.shape[1] > 1:   # prompt pass: keep every prompt token but the last unchanged\n            new = torch.cat([h[:, :-1], new[:, -1:]], dim=1)\n        return (new * norm / new.norm(dim=-1, keepdim=True)).to(output.dtype)   # back to the original length\n\n    return hook\n\n\n@contextmanager\ndef steering(directions, sign=1):\n    """Steering hooks on for the `with` block, removed afterwards (even after an error). sign -1 = push the other way."""\n    handles = []\n    for position, l in enumerate(STEER_LAYERS):\n        handles.append(layers[l].mlp.register_forward_hook(make_hook(position, directions[l], sign)))\n    try:\n        yield\n    finally:\n        for handle in handles:\n            handle.remove()\n\n\ndef steered_answers(rows, directions, sign=1, keep_prompt=False):\n    """Steered answers to rows\' questions: under the neutral prompt, or (keep_prompt) each chat\'s own system prompt."""\n    with steering(directions, sign):\n        if keep_prompt:\n            return [generate(messages) for messages in rows.messages]\n        return answers(rows)', "cell_21", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_21.done", "w").write(_status)
