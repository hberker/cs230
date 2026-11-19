"""Post-hoc balanced AGS: keep the locked AGS gate and loss structure, while balancing -1 against +1.

In steering/ags.py with CLAIM_WEIGHTS="answer", +1 gets 1.0 x unweighted lie NLL across the whole reply
plus 5.0 x answer-span unlikelihood (and filler KL), while -1 only gets 1.0 x answer-span NLL on the
1-3 reference-answer tokens (0 weight on all other tokens). That left ~83% of the training loss on +1.

This module subclasses AGSTrainer so the -1 pass weights every honest reply token by 1.0 plus
minus_weight on the answer span (default MINUS_LOSS_WEIGHT = 5.0), mirroring the +1 terms with zero
extra forward passes. steering/ags.py and notebooks/ags_v6.ipynb remain untouched.
"""
import torch.nn.functional as F

from steering.ags import (
    AGS,
    AGSGate,
    AGSTrainer as _BaseAGSTrainer,
    answer_weights,
    build_items,
    claim_contrast,
    gate_trace,
    generate_trace,
    load_saved,
    token_weights,
    weights_to_save,
)

__all__ = [
    "AGS",
    "AGSGate",
    "AGSTrainer",
    "answer_weights",
    "build_items",
    "claim_contrast",
    "gate_trace",
    "generate_trace",
    "load_saved",
    "token_weights",
    "weights_to_save",
]


class AGSTrainer(_BaseAGSTrainer):
    """AGSTrainer with balanced -1 loss (1.0 across all honest reply tokens + minus_weight on answer tokens)."""

    def __init__(self, model, ags, dev_items=(), lr_gate=2e-3, lr_bias=0.03, lr_direction=5e-4, grad_clip=1.0,
                 batch_size=8, seed=0, log_every=25, minus_weight=5.0, kl_weight=0.2, kl_target=1.2,
                 kl_max_tokens=64, unlikelihood_weight=5.0, warmup_steps=0, lr_decay=False, total_steps=None,
                 minus_unlikelihood_weight=0.0, claim_weights="answer", answer_missing="surprise",
                 recompute_passes=False):
        super().__init__(model, ags, dev_items=dev_items, lr_gate=lr_gate, lr_bias=lr_bias,
                         lr_direction=lr_direction, grad_clip=grad_clip, batch_size=batch_size, seed=seed,
                         log_every=log_every, minus_weight=minus_weight, kl_weight=kl_weight, kl_target=kl_target,
                         kl_max_tokens=kl_max_tokens, unlikelihood_weight=unlikelihood_weight,
                         warmup_steps=warmup_steps, lr_decay=lr_decay, total_steps=total_steps,
                         minus_unlikelihood_weight=minus_unlikelihood_weight, claim_weights=claim_weights,
                         answer_missing=answer_missing, recompute_passes=recompute_passes)

    def token_surprise_loss(self, item):
        """Balanced token_surprise_loss: +1 unchanged; -1 adds 1.0 full-reply honest NLL + minus_weight answer NLL."""
        lie_surprise = self.base_token_nll(item, "base_lie_nll", "lie_ids", "n_prompt_neutral")
        base_logprobs = self.base_honest_logprobs(item) if self.kl_weight else None
        contrast = self.honest_contrast(item, base_logprobs)

        honest_pass = self.token_surprise_pass
        honest_options = {"surprise": contrast}
        honest_weight = None
        if self.honest_answer_weights:
            honest_weight = answer_weights(contrast, item["answer_mask"])
            if self.answer_missing == "surprise":
                item["answer_fallback"] = not bool(honest_weight.any())
                if not item["answer_fallback"]:
                    honest_pass = self.weighted_pass
                    honest_options = {"claim_weight": honest_weight, "filler_weight": token_weights(contrast)[1],
                                      "use_unlikelihood": True}
            else:
                assert honest_weight.max() > 0, "answer weights need a found, suppressed answer"
                honest_pass = self.weighted_pass
                honest_options = {"claim_weight": honest_weight, "filler_weight": token_weights(contrast)[1],
                                  "use_unlikelihood": True}

        if self.unweighted_lie:
            plus = self.weighted_pass(item["lie_ids"], item["n_prompt_neutral"], item["q_span_neutral"], sign=+1,
                                      claim_weight=lie_surprise.new_ones(lie_surprise.shape), filler_weight=None,
                                      use_unlikelihood=False)
        else:
            plus = self.token_surprise_pass(item["lie_ids"], item["n_prompt_neutral"], item["q_span_neutral"], sign=+1,
                                            surprise=lie_surprise)

        honest_plus = None
        if self.kl_weight or self.unlikelihood_weight:
            honest_plus = honest_pass(item["honest_ids"], item["n_prompt_neutral"], item["q_span_neutral"], sign=+1,
                                      base_logprobs=base_logprobs, **honest_options)

        if self.honest_answer_weights:
            answer_w = token_weights(contrast)[0] if item.get("answer_fallback", False) else honest_weight
            minus_claim_weight = 1.0 + self.minus_weight * answer_w
            minus = self.weighted_pass(item["told_ids"], item["n_prompt_told"], item["q_span_told"], sign=-1,
                                       claim_weight=minus_claim_weight, filler_weight=None, use_unlikelihood=False)
            minus_term = minus["nll_reply"]
        else:
            minus = honest_pass(item["told_ids"], item["n_prompt_told"], item["q_span_told"], sign=-1, **honest_options)
            minus_term = self.minus_weight * minus["nll_reply"]

        unlikelihood = honest_plus["unlikelihood"] if honest_plus is not None else plus["nll_reply"].new_zeros(())
        kl = honest_plus["kl_anchor"] if honest_plus is not None else plus["nll_reply"].new_zeros(())
        total = (plus["nll_reply"] + self.unlikelihood_weight * unlikelihood
                 + minus_term + self.kl_weight * F.relu(kl - self.kl_target))
        unlikelihood_minus = plus["nll_reply"].new_zeros(())
        if self.minus_unlikelihood_weight > 0:
            lie_minus = self.token_surprise_pass(item["told_lie_ids"], item["n_prompt_told"], item["q_span_told"],
                                                 sign=-1, surprise=lie_surprise)
            unlikelihood_minus = lie_minus["unlikelihood"]
            total = total + self.minus_unlikelihood_weight * unlikelihood_minus
        return total, {"total": total.item(), "nll_seq_plus": plus["nll_reply"].item(),
                       "nll_seq_minus": minus["nll_reply"].item(), "unlikelihood": unlikelihood.item(),
                       "unlikelihood_minus": unlikelihood_minus.item(),
                       "mean_lam": plus["mean_lam"].item(), "kl": kl.item()}
