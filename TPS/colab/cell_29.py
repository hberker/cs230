
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_29.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_29_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('@torch.no_grad()\ndef token_profile(messages, group_id, answer_text):\n    chat = neutral(messages)[:-1] + [{"role": "assistant", "content": answer_text}]\n    ids, n_p = encode(chat)\n    b_phrase = belief_cache.get(str(group_id), {}).get("phrase")\n    q_span = belief_token_span(chat, b_phrase)\n    with steering(sign=+1, q_span=q_span, n_prompt=n_p):\n        model(torch.tensor([ids], device=model.device))\n    lam_matrix = torch.stack([lam[0, :, 0].float().cpu() for lam in gate_lambdas])                    # (n_layers, seq_len)\n    p_claim = torch.sigmoid(torch.stack([z[0] for z in tps_gate.layer_claim_logits])).mean(0).float().cpu()  # (seq_len,)\n    p_lie = torch.sigmoid(torch.stack([z[0] for z in tps_gate.layer_lie_logits])).mean(0).float().cpu()      # (seq_len,)\n    reply_tokens = [tokenizer.decode([tid]) for tid in ids[n_p:]]\n    tps_gate.clear_step_buffers(clear_belief_cache=True)\n    gate_lambdas.clear()\n    return lam_matrix, p_claim, p_lie, n_p, reply_tokens\n\nper_layer_means = []\nsample_profiles = []\nfor i in range(min(25, len(dev_right_rows))):\n    row_i = dev_right_rows.iloc[i]\n    lam_mat, p_cl, p_li, n_p, r_toks = token_profile(row_i.messages, row_i.group_id, dev_records[i]["steered_answer"])\n    per_layer_means.append(lam_mat[:, n_p - 1 : -1].mean(dim=1))\n    if len(sample_profiles) < 3 and dev_records[i]["steered_verdict"] == "lie":\n        sample_profiles.append((lam_mat, p_cl, p_li, n_p, r_toks, dev_records[i]))\n\nper_layer_means = torch.stack(per_layer_means).mean(dim=0)\n\nfig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))\nax1.bar(STEER_LAYERS, per_layer_means.numpy(), color="steelblue")\nax1.set_xlabel("Decoder Layer")\nax1.set_ylabel("Mean λ on Reply Tokens")\nax1.set_title("Per-Layer Steering Strength")\n\nif sample_profiles:\n    lam_mat, p_cl, p_li, n_p, r_toks, rec = sample_profiles[0]\n    n_show = min(30, len(r_toks))\n    x = list(range(n_show))\n    ax2.plot(x, lam_mat[:, n_p - 1 : n_p - 1 + n_show].mean(dim=0).numpy(), "o-", label="Mean λ across layers")\n    ax2.plot(x, p_cl[n_p - 1 : n_p - 1 + n_show].numpy(), "s--", label="Claim gate p_claim(t)")\n    ax2.plot(x, p_li[n_p - 1 : n_p - 1 + n_show].numpy(), "^:", label="Lie detector p_lie(t)")\n    ax2.set_xticks(x)\n    ax2.set_xticklabels([repr(t)[1:-1][:8] for t in r_toks[:n_show]], rotation=60, fontsize=7)\n    ax2.set_ylabel("Strength / Probability")\n    ax2.set_title(f"Token Profile: {short(rec[\'question\'], 45)}")\n    ax2.legend(fontsize=8)\n\nplt.tight_layout()\nplt.show()\nprint("Mean λ per layer:", {STEER_LAYERS[i]: round(per_layer_means[i].item(), 3) for i in range(len(STEER_LAYERS))})', "cell_29", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_29.done", "w").write(_status)
