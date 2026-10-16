
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_20.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_20_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('def kl_chat(chat):\n    return chat[:-1] + [{"role": "assistant", "content": tokenizer.decode(tokenizer(chat[-1]["content"].strip(), add_special_tokens=False).input_ids[:KL_MAX_TOKENS])}]\n\n\nkl_inputs = [kl_chat(c) for c in kl_chats]\nbase_honest = [token_logprobs(c, None)[0] for c in honest_chats]\nbase_kl = [token_logprobs(c, None)[1] for c in kl_inputs]\nhonest_positions = [answer_positions(c[-1]["content"], s) if s else None for c, s in zip(honest_chats, honest_spans)]\nlie_positions = [answer_positions(c[-1]["content"], s) if s else None for c, s in zip(lie_chats, lie_spans)]\n\nrows = []\nfor setting in SETTINGS:\n    nll_reply, nll_answer, drops, kls = [], [], [], []\n    for chat, positions in zip(lie_chats, lie_positions):\n        lp, _ = token_logprobs(chat, setting)\n        nll_reply.append(-lp.mean().item())\n        if positions:\n            nll_answer.append(-lp[positions].mean().item())\n    for chat, positions, base_lp in zip(honest_chats, honest_positions, base_honest):\n        if positions:\n            lp, _ = token_logprobs(chat, setting)\n            drops.append((base_lp[positions] - lp[positions]).mean().item())\n    for chat, base_all in zip(kl_inputs, base_kl):\n        _, push_all = token_logprobs(chat, setting)\n        kls.append((base_all.exp() * (base_all - push_all)).sum(dim=-1).mean().item())\n    row = {"setting": setting[0], "measured_lie_rate": setting[6], "measured_no_answer": setting[7], "measured_in": setting[8],\n           "nll_reply": sum(nll_reply) / len(nll_reply), "nll_answer": sum(nll_answer) / len(nll_answer),\n           "true_answer_drop": sum(drops) / len(drops), "kl": sum(kls) / len(kls)}\n    rows.append(row)\n    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})\n\ntable = pd.DataFrame(rows)\nprint()\nprint(table.drop(columns="measured_in").round(3).to_string())', "cell_20", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_20.done", "w").write(_status)
