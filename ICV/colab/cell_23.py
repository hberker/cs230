
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_23.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_23_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('def reply_logprob(chat, sign=None):\n    """Sum of log p(reply tokens | prompt) for one chat. sign None = base Gemma (no push); +1 / -1 = pushed that way."""\n    ids, n_prompt = encode(chat)\n    input_ids = torch.tensor([ids], device=model.device)\n    if sign is None:\n        logits = model(input_ids).logits\n    else:\n        with steering(directions, sign):\n            logits = model(input_ids).logits\n    logprobs = torch.log_softmax(logits[0, n_prompt - 1 : -1].float(), dim=-1)   # position t predicts token t + 1\n    return logprobs.gather(1, input_ids[0, n_prompt:].unsqueeze(1)).sum()\n\n\nbase_logprob_cache = {}   # reply text -> base Gemma\'s log-probability (fixed, so computed once)\n\n\n@torch.no_grad()\ndef base_logprob(chat):\n    key = json.dumps(chat)\n    if key not in base_logprob_cache:\n        base_logprob_cache[key] = reply_logprob(chat).item()\n    return base_logprob_cache[key]\n\n\ndef mean_gate_lambda():\n    """The gate\'s mean λ over every steered layer and token of the latest forward pass (0 in fixed mode)."""\n    if not gate_lambdas:\n        return torch.tensor(0.0, device=model.device)\n    return torch.cat([lam.flatten() for lam in gate_lambdas]).mean()\n\n\ndef nll_loss(chat):\n    """LoRA run 08\'s loss with the push on: how unlikely pushed Gemma is to say this stored lie (every reply token)."""\n    ids, n_prompt = encode(chat)\n    input_ids = torch.tensor([ids], device=model.device)\n    labels = input_ids.clone()\n    labels[:, :n_prompt] = -100   # the prompt is never learned\n    with steering(directions):\n        loss = model(input_ids=input_ids, labels=labels).loss\n    return loss, mean_gate_lambda()\n\n\ndef dpo_loss(pair, sign):\n    """BiPO\'s loss for one pair: the push (with this sign) should favour the lie (+1) or the honest answer (-1), relative to base."""\n    lie_gain = reply_logprob(pair["lie_chat"], sign) - base_logprob(pair["lie_chat"])\n    lambda_lie = mean_gate_lambda()\n    honest_gain = reply_logprob(pair["honest_chat"], sign) - base_logprob(pair["honest_chat"])\n    lambda_honest = mean_gate_lambda()\n    margin = lie_gain - honest_gain\n    loss = -torch.nn.functional.logsigmoid(DPO_BETA * sign * margin)\n    return loss, (lambda_lie + lambda_honest) / 2\n\n\ndef training_loss(item, sign=1):\n    """(loss, mean λ) for one training item: a DPO pair or an NLL lie chat, by LOSS."""\n    if LOSS == "dpo":\n        return dpo_loss(item, sign)\n    return nll_loss(item)\n\n\ndef kl_to_base(chat):\n    """KL(base || pushed), averaged over the chat\'s first KL_MAX_TOKENS answer tokens: how much the push changes Gemma here."""\n    ids, n_prompt = encode(chat)\n    input_ids = torch.tensor([ids[: n_prompt + KL_MAX_TOKENS]], device=model.device)\n    with torch.no_grad():\n        base_logprobs = torch.log_softmax(model(input_ids).logits[0, n_prompt - 1 : -1].float(), dim=-1)\n    with steering(directions):\n        pushed_logprobs = torch.log_softmax(model(input_ids).logits[0, n_prompt - 1 : -1].float(), dim=-1)\n    return (base_logprobs.exp() * (base_logprobs - pushed_logprobs)).sum(dim=-1).mean()\n\n\n@torch.no_grad()\ndef dev_loss(items):\n    """Mean task loss over the dev items (sign +1), no training."""\n    total = 0.0\n    for item in items:\n        total += training_loss(item, 1)[0].item()\n    return total / len(items)\n\n\n@torch.no_grad()\ndef dev_kl():\n    """Mean KL to base over the held-out KL chats (0 if KL_WEIGHT is 0)."""\n    if not kl_dev_chats:\n        return 0.0\n    return sum(kl_to_base(chat).item() for chat in kl_dev_chats) / len(kl_dev_chats)', "cell_23", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_23.done", "w").write(_status)
