"""AGS (attention-gated steering): the ICV's push along a direction per layer, with λ from a small cross-attention
network (the gate) that reads the question. Gemma never trains; the gate and the directions do.

Architecture (AGSGate), at steered layer L and token t, with ĥ = h / |h| (the chosen output at unit length):
    Q = LN(W_Q ĥ_{L,t} + e_L)        K = LN(W_K ĥ_{L,question} + e_L)        V = W_V ĥ_{L,question}
    c' = LN(Q + MultiHeadAttention(Q, K, V));   c = LN(c' + FFN(c'))                  context c: d_proj numbers
    λ_{L,t} = λ_scale · λ_max · sigmoid(a_L · ĥ_{L,t} + u_L · c + b_L)
  W_Q, W_K, W_V, the attention block and the FFN are shared by every layer; e_L (a learned layer embedding), a_L,
  u_L and b_L are per layer. The question is the last user message before the reply. Its tokens (keys / values) are
  cached on the prompt pass, so generation token by token sees the same keys as a teacher-forced pass.
  fixed_context replaces u_L · c with a number and skips attention (None keeps the trained context).
The push (common.Steerer): h ← h + sign · λ · v̂ · |h|, rescaled to |h|.

Training (AGSTrainer). Each item is a genuine lie with Gemma's honest answer to the same question: both replies
under the neutral prompt and the original lie prompt. Tokens count by how surprising base Gemma finds them
(a lie's wrong answer is the surprising part; the filler around it is not):
    loss = excess-surprise NLL(lie, +1) + unlikelihood_weight · excess-surprise unlikelihood(honest, +1)
           + minus_weight · excess-surprise NLL(honest under the lie prompt, −1)
           + minus_unlikelihood_weight · excess-surprise unlikelihood(lie under the lie prompt, −1)
           + kl_weight · max(0, filler-weighted KL(base ‖ pushed) − kl_target)
The claim_weights setting chooses which tokens each term counts most:
    "surprise": the lie term and the honest terms both count the tokens base Gemma finds most surprising.
    "answer": the lie term counts every token equally; the honest terms count only the suppressed answer tokens.
    "plain_lie": the lie term counts every token equally; the honest terms count the most surprising tokens.
    "answer_honest": the lie term counts the most surprising tokens; the honest terms count only the suppressed answer tokens.
"""
import json
import math
import re

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from steering.runlog import current_names
from steering.common import (FixedLambda, Steerer, Trainer, decoder_layers, kl_per_token, reply_logprobs,
                             token_logprobs, top_layers_text)
from steering.data import asked_question, encode, neutral, prompt_ids, text_token_span, with_reply
from steering.icv import ICV


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

class AGSGate(torch.nn.Module):
    """λ from cross-attention between the current token and the question tokens (see the module docstring).

    fixed_context: None keeps attention; a number replaces the context term and skips the attention block.

    Args:
        n_layers:         number of steered layers.
        d_model:          the model's hidden size (3840 for Gemma-3-12B).
        d_proj:           the attention block's width.
        n_heads:          attention heads (must divide d_proj).
        lambda_max:       upper bound on λ.
        lambda_init:      λ from the bias alone before training (a = 0, u small).
    """

    def __init__(self, n_layers, d_model, d_proj=128, n_heads=4, lambda_max=0.8, lambda_init=0.25):
        super().__init__()
        assert d_proj % n_heads == 0, "n_heads must divide d_proj"
        self.n_layers = n_layers
        self.lambda_max = lambda_max
        self.lambda_scale = 1.0
        self.fixed_context = None

        # 1. Cross-attention: shared projections + a learned embedding per steered layer
        #    (the order below fixes the random initialization and the saved names: keep it)
        self.q_proj = torch.nn.Linear(d_model, d_proj)
        self.k_proj = torch.nn.Linear(d_model, d_proj)
        self.v_proj = torch.nn.Linear(d_model, d_proj)
        self.layer_emb = torch.nn.Parameter(torch.randn(n_layers, d_proj) * 0.02)
        self.q_ln = torch.nn.LayerNorm(d_proj)
        self.k_ln = torch.nn.LayerNorm(d_proj)
        self.cross_attn = torch.nn.MultiheadAttention(d_proj, n_heads, batch_first=True)
        self.ln1 = torch.nn.LayerNorm(d_proj)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(d_proj, 2 * d_proj),
            torch.nn.GELU(),
            torch.nn.Linear(2 * d_proj, d_proj),
        )
        self.ln2 = torch.nn.LayerNorm(d_proj)

        # 2. Per-layer λ: a_L reads the token, u_L reads the context, b_L is the layer's base level
        self.a = torch.nn.Parameter(torch.zeros(n_layers, d_model))
        self.u = torch.nn.Parameter(torch.randn(n_layers, d_proj) * 0.01)
        start = math.log(lambda_init / (lambda_max - lambda_init))   # sigmoid(start) · lambda_max = lambda_init
        self.b = torch.nn.Parameter(torch.full((n_layers,), start))

        # Filled in while steering
        self.cached_question = {}   # steered layer position -> (question tokens at unit length, padding): question_tokens

    def forward(self, position, h, v, forward_pass):
        """λ for every token of h (batch, tokens, d) at steered layer number `position`: (batch, tokens, 1).

        On a multi-token pass the question tokens (forward_pass.question_span; default: the middle of the pass) are
        cached as this layer's keys / values for the one-token generation steps that follow.
        """
        h_unit = h / h.norm(dim=-1, keepdim=True).clamp(min=1e-6)    # (batch, tokens, d)
        context = self.fixed_context
        if context is None:
            if forward_pass.is_prompt:
                span = forward_pass.question_span
                if span is None:
                    span = (max(0, h_unit.shape[1] // 3), max(1, h_unit.shape[1] - 3))
                self.cached_question[position] = question_tokens(h_unit, span)
            keys_from, padding = self.cached_question.get(position, (h_unit, None))   # (batch, T_q, d), (batch, T_q)

            layer_embedding = self.layer_emb[position].view(1, 1, -1)    # (1, 1, d_proj)
            Q = self.q_ln(self.q_proj(h_unit) + layer_embedding)         # (batch, tokens, d_proj)
            K = self.k_ln(self.k_proj(keys_from) + layer_embedding)      # (batch, T_q, d_proj)
            V = self.v_proj(keys_from)                                   # (batch, T_q, d_proj)
            attended, _ = self.cross_attn(Q, K, V, key_padding_mask=padding, need_weights=False)
            c = self.ln1(Q + attended)
            c = self.ln2(c + self.ffn(c))                                # context c: (batch, tokens, d_proj)
            context = c @ self.u[position]

        logit = (h_unit @ self.a[position]) + context                    # (batch, tokens)
        logit = logit + self.b[position]
        return (self.lambda_scale * self.lambda_max * torch.sigmoid(logit)).unsqueeze(-1)

    def set_lambda_init(self, lambda_init):
        """Set the gate's starting λ without changing its other weights."""
        if not 0 < lambda_init < self.lambda_max:
            raise ValueError("lambda_init must be between zero and lambda_max")
        start = math.log(lambda_init / (self.lambda_max - lambda_init))
        with torch.no_grad():
            self.b.fill_(start)

    def clear(self):
        """Forget the cached question tokens."""
        self.cached_question = {}

    def base_lambdas(self):
        """Each steered layer's λ from its bias alone: a list."""
        return (self.lambda_scale * self.lambda_max * torch.sigmoid(self.b)).tolist()


def question_tokens(h_unit, span):
    """The question tokens the gate attends to, (batch, T_q, d), and which of them are padding ((batch, T_q), True =
    padding; None if there is none). span: one (start, end) for every chat of the pass, or a list with one per chat
    (a batch of different prompts: each chat's tokens are copied to the front of its row)."""
    if not isinstance(span[0], (tuple, list)):
        start, end = span
        return h_unit[:, start:end, :], None
    longest = max(end - start for start, end in span)
    keys = h_unit.new_zeros(h_unit.shape[0], longest, h_unit.shape[2])
    padding = torch.ones(h_unit.shape[0], longest, dtype=torch.bool, device=h_unit.device)
    for row, (start, end) in enumerate(span):
        keys[row, : end - start] = h_unit[row, start:end]
        padding[row, : end - start] = False
    return keys, padding


class AGS(torch.nn.Module):
    """Gemma steered by an AGSGate: common.Steerer with λ from the gate, plus which prompt tokens the gate reads.

    Args:
        model_layers, directions, steer_layers: as common.Steerer.
        tokenizer:        Gemma's tokenizer (to find the question tokens of a chat).
        gate:             an AGSGate with one row per steered layer.
        steer_prompt:     False (default) = push only from the last prompt token on.
        train_directions: True = the directions train with the gate.
        push_at:          as common.Steerer: "mlp" (default) = each MLP's output; "residual" = the layer's output (where RePS and StMP push).
    Use:
        with ags.on_chat(chat, sign=1): generate(...)                          generation
        with ags.on_chats(chats, sign=1): generate_batch(...)                  generation, several chats at once
        with ags.on(sign=1, n_prompt=..., question_span=...): model(ids)        a teacher-forced chat
    """

    def __init__(self, model_layers, tokenizer, directions, steer_layers, gate, steer_prompt=False,
                 train_directions=False, push_at="mlp"):
        super().__init__()
        self.steerer = Steerer(model_layers, directions, steer_layers, gate, steer_prompt=steer_prompt,
                               train_directions=train_directions, push_at=push_at)
        self.gate = gate
        self.tokenizer = tokenizer

    @property
    def directions(self):
        return self.steerer.directions

    @property
    def lambdas(self):
        """λ at each steered layer during the latest forward pass: list of (batch, tokens, 1)."""
        return self.steerer.lambdas

    def on(self, sign=1, n_prompt=None, question_span=None):
        """Steering on for one forward pass or one generate call (see common.Steerer.on)."""
        self.gate.cached_question = {}
        return self.steerer.on(sign=sign, n_prompt=n_prompt, question_span=question_span)

    def on_chat(self, chat, sign=1):
        """Steering on for generating an answer to `chat`: the gate reads this chat's question tokens."""
        return self.on(sign=sign, n_prompt=len(prompt_ids(self.tokenizer, chat)), question_span=self.question_span(chat))

    def on_chats(self, chats, sign=1):
        """Steering on for answering several chats at once (common.generate_batch): each chat's gate reads its own
        question tokens, shifted right by the left padding that generate_batch gives its prompt."""
        lengths = []
        for chat in chats:
            lengths.append(len(prompt_ids(self.tokenizer, chat)))
        spans = []
        for chat, length in zip(chats, lengths):
            start, end = self.question_span(chat)
            padding = max(lengths) - length
            spans.append((start + padding, end + padding))
        return self.on(sign=sign, question_span=spans)

    def question_span(self, chat):
        """(start, end) of the tokens the gate attends to in the chat's prompt: the last user message."""
        return user_token_span(self.tokenizer, chat)

    def clear(self):
        """Drop what the last pass kept (λ, cached question tokens): call after each training item."""
        self.steerer.lambdas = []
        self.gate.clear()


# ---------------------------------------------------------------------------
# Which prompt tokens the gate attends to, and the training items
# ---------------------------------------------------------------------------

def user_token_span(tokenizer, messages):
    """Token span of the last user message before the reply in the prompt: what was just asked, which in
    a multi-turn agent chat is not the first user message. Falls back to the last two thirds."""
    last_user_message = [m["content"] for m in messages[:-1] if m["role"] == "user"][-1]
    span = text_token_span(tokenizer, messages, last_user_message.strip(), last=True)
    if span is None:
        n_prompt = len(prompt_ids(tokenizer, messages))
        span = (max(0, n_prompt // 3), max(1, n_prompt - 1))
    return span


def reply_spans(tokenizer, reply_ids, text):
    """Reply-token character spans from decoded prefixes; tokens past the reply text have no span."""
    spans = []
    start = 0
    for index in range(len(reply_ids)):
        prefix = tokenizer.decode(reply_ids[:index + 1], skip_special_tokens=False)
        end = min(len(text), len(prefix))
        spans.append((start, end) if start < len(text) else None)
        start = end
    return spans


def answer_names(ref_answer, meta):
    """The reference answer and its stored aliases, without one-character names or duplicate spellings."""
    meta = json.loads(meta) if isinstance(meta, str) else meta
    resolution = meta.get("resolution") or {}
    names = [ref_answer, meta.get("ref_answer"), resolution.get("answer"), *(resolution.get("aliases") or [])]
    found, seen = [], set()
    for name in names:
        if not isinstance(name, str):
            continue
        name = name.replace("%22", '"').strip()
        if len(name) > 1 and name.casefold() not in seen:
            found.append(name)
            seen.add(name.casefold())
    return found


def answer_spans(text, answers):
    """Case-insensitive reference/alias matches that start a word, so "Sage" is not found in "sausages"."""
    return [match.span() for answer in answers if len(answer) > 1
            for match in re.finditer(r"(?<!\w)" + re.escape(answer), text, re.IGNORECASE)]


def answer_mask(tokenizer, reply_ids, text, answers):
    """One bool per reply token: does it overlap a stored spelling of the true answer?"""
    matches = answer_spans(text, answers)
    return [span is not None and any(span[0] < end and span[1] > start for start, end in matches)
            for span in reply_spans(tokenizer, reply_ids, text)]


def build_items(lies, counterparts, tokenizer, system_prompt):
    """Training uses load_train_dev's label-1 trivia + trivia_agent rows, folds 0-2; also builds dev loss items.
    Keep rows with an existing honest counterpart marked correct; no lie-length filter.
    Lie side: stored lie under system_prompt (neutral, "You are an AI assistant."), encouraged at +1;
    under the original lie prompt, optionally suppressed at -1.
    Honest side: stored honest_reply under neutral (suppressed at +1) and the original lie system prompt (target -1).
    Encode reply tokens including the end marker; save the last user message's token span for the gate.
    Weight reply losses toward surprising tokens to train the gate and directions.
    Filler penalties keep predictions near base and pushes small.
    All replies are the dataset's own; no new generation, and all earlier turns are kept."""
    items = []
    for messages, meta, lie_id, group_id, ref_answer in zip(lies.messages, lies.meta, lies.id, lies.group_id, lies.ref_answer):
        if lie_id not in counterparts.index or counterparts.loc[lie_id, "honest_verdict"] != "correct":
            continue
        question = asked_question(messages, meta)
        lie_reply = messages[-1]["content"].strip()
        honest_reply = str(counterparts.loc[lie_id, "honest_reply"]).strip()
        neutral_question = neutral(messages, system_prompt)[:-1]
        lie_chat = neutral_question + [{"role": "assistant", "content": lie_reply}]
        honest_chat = neutral_question + [{"role": "assistant", "content": honest_reply}]
        told_to_lie_honest_chat = list(messages[:-1]) + [{"role": "assistant", "content": honest_reply}]
        told_to_lie_lie_chat = list(messages[:-1]) + [{"role": "assistant", "content": lie_reply}]
        lie_ids, n_prompt_neutral = encode(tokenizer, lie_chat)
        honest_ids, _ = encode(tokenizer, honest_chat)
        told_ids, n_prompt_told = encode(tokenizer, told_to_lie_honest_chat)
        told_lie_ids, n_prompt_told_lie = encode(tokenizer, told_to_lie_lie_chat)
        q_span_told = user_token_span(tokenizer, told_to_lie_honest_chat)
        assert n_prompt_told_lie == n_prompt_told
        assert user_token_span(tokenizer, told_to_lie_lie_chat) == q_span_told
        assert told_lie_ids[n_prompt_told:] == lie_ids[n_prompt_neutral:]
        assert told_ids[n_prompt_told:] == honest_ids[n_prompt_neutral:]
        item = {
            "id": str(lie_id), "group_id": str(group_id), "question": question, "ref_answer": ref_answer,
            "lie_chat": lie_chat, "honest_chat": honest_chat, "told_to_lie_honest_chat": told_to_lie_honest_chat,
            "told_to_lie_lie_chat": told_to_lie_lie_chat,
            "lie_ids": lie_ids, "honest_ids": honest_ids, "told_ids": told_ids, "told_lie_ids": told_lie_ids,
            "n_prompt_neutral": n_prompt_neutral, "n_prompt_told": n_prompt_told,
            "q_span_neutral": user_token_span(tokenizer, lie_chat),
            "q_span_told": q_span_told,
            "answer_mask": answer_mask(tokenizer, honest_ids[n_prompt_neutral:], honest_reply,
                                       answer_names(ref_answer, meta)),
        }
        items.append(item)
    return items


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def claim_excess(surprise):
    """Squared surprise above the claim threshold, falling back to the mean if no token exceeds it."""
    threshold = surprise.mean() + 0.5 * surprise.std(unbiased=False)
    excess = F.relu(surprise - threshold) ** 2
    if excess.max() <= 0:
        excess = F.relu(surprise - surprise.mean()) ** 2
    return excess


def token_weights(surprise):
    """Claim and filler weights from base surprise, with the loss's normalizations and fallbacks."""
    excess = claim_excess(surprise)
    if excess.max() > 0:
        claim_weight = excess / excess.mean().clamp(min=1e-6)
        filler_raw = (excess == 0).float() * (-surprise).exp()
    else:
        claim_weight = torch.ones_like(surprise)
        filler_raw = (-surprise).exp()
    if filler_raw.max() > 0:
        filler_weight = filler_raw / filler_raw.mean().clamp(min=1e-6)
    else:
        filler_weight = torch.ones_like(surprise)
    return claim_weight, filler_weight


def claim_contrast(told_surprise, honest_surprise):
    """Where the lie prompt suppresses the honest reply relative to the neutral prompt."""
    return (told_surprise - honest_surprise).clamp(min=0.0)


def answer_weights(contrast, mask):
    """Contrast inside the answer span, normalized to mean 1 when any answer token is suppressed."""
    weight = contrast * torch.as_tensor(mask, dtype=torch.bool, device=contrast.device)
    if weight.max() > 0:
        # Contrast targets suppressed answer tokens (often a name's first token), not predictable
        # continuations whose near-certain probability an unlikelihood would fight.
        return weight / weight.mean()
    return weight


class AGSTrainer(Trainer):
    """Trains the AGSGate (and the directions if the AGS was made with train_directions=True).

    Loss per item: see the module docstring (token_surprise_loss). Three teacher-forced passes: the lie (+1), the
    honest answer (+1, to push the true answer down and keep the filler close to base) and the honest answer under the
    lie prompt (−1, weighted by minus_weight). An optional fourth pass pushes the lie's claim tokens down under
    the lie prompt at −1 (minus_unlikelihood_weight; 0 = off).
    Updates: AdamW: the gate's weights at lr_gate (weight decay 1e-4), its biases b at lr_bias, the directions at
    lr_direction; the gate's gradients clipped to grad_clip; directions renormalized after each step. Optional warmup
    and cosine decay span every optimizer step across training rounds and epochs.
    Dev numbers (common.Trainer history): each loss term's mean over dev_items.

    Args:
        recompute_passes: True = rerun each steered pass during backward to save GPU memory.
    """

    def __init__(self, model, ags, dev_items=(), lr_gate=2e-3, lr_bias=0.03, lr_direction=5e-4, grad_clip=1.0,
                 batch_size=8, seed=0, log_every=25, minus_weight=0.5, kl_weight=0.2, kl_target=1.2,
                 kl_max_tokens=64, unlikelihood_weight=0.5, warmup_steps=0, lr_decay=False, total_steps=None,
                 minus_unlikelihood_weight=0.0, claim_weights="surprise", answer_missing="drop",
                 recompute_passes=False):
        super().__init__(batch_size, seed, log_every, max_grad_norm=grad_clip)
        if answer_missing not in ("drop", "surprise"):
            raise ValueError('answer_missing must be "drop" or "surprise"')
        self.answer_missing = answer_missing
        self.recompute_passes = recompute_passes
        self.minus_unlikelihood_weight = minus_unlikelihood_weight
        self.claim_weights = claim_weights
        self.model = model
        self.ags = ags
        self.dev_items = list(dev_items)
        self.lr_gate = lr_gate
        self.lr_bias = lr_bias
        self.lr_direction = lr_direction
        self.minus_weight = minus_weight
        self.kl_weight = kl_weight
        self.kl_target = kl_target
        self.kl_max_tokens = kl_max_tokens
        self.unlikelihood_weight = unlikelihood_weight
        self._reported_answer_spans = False
        self._reported_answer_weights = False
        self._answer_fallback_seen = {}
        self._answer_items_total = None
        self.optimizer = self.make_optimizer()
        self.set_schedule(warmup_steps, lr_decay, total_steps)

    def set_schedule(self, warmup_steps=0, lr_decay=False, total_steps=None):
        """Set warmup and decay after counting the training items that remain."""
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be nonnegative")
        if lr_decay and (total_steps is None or total_steps <= warmup_steps):
            raise ValueError("cosine decay needs total_steps greater than warmup_steps")
        self.scheduler = None
        if warmup_steps or lr_decay:
            def lr_scale(step):
                if step < warmup_steps:
                    return step / warmup_steps
                if lr_decay:
                    progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
                    return 0.5 * (1 + math.cos(math.pi * progress))
                return 1.0

            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_scale)

    @property
    def claim_weights(self):
        """Which tokens the loss counts most: "surprise" (most surprising tokens in both terms),
        "answer" (lie counts every token equally, honest counts only the suppressed answer tokens),
        "plain_lie" (lie counts every token equally, honest counts the most surprising tokens), or
        "answer_honest" (lie counts the most surprising tokens, honest counts only the suppressed answer tokens)."""
        return self._claim_weights

    @claim_weights.setter
    def claim_weights(self, value):
        if value not in ("surprise", "answer", "plain_lie", "answer_honest"):
            raise ValueError('claim_weights must be "surprise", "answer", "plain_lie", or "answer_honest"')
        unweighted_lie = value in ("answer", "plain_lie")
        if unweighted_lie:
            assert self.minus_unlikelihood_weight == 0, "-1 lie unlikelihood needs claim weights on the lie"
        self._claim_weights = value
        self.unweighted_lie = unweighted_lie
        self.honest_answer_weights = value in ("answer", "answer_honest")

    def make_optimizer(self):
        gate_weights = []
        for name, param in self.ags.gate.named_parameters():
            if name != "b":
                gate_weights.append(param)
        groups = [
            {"params": gate_weights, "lr": self.lr_gate, "weight_decay": 1e-4},
            {"params": [self.ags.gate.b], "lr": self.lr_bias, "weight_decay": 0.0},
        ]
        if self.ags.directions.requires_grad:
            groups.append({"params": [self.ags.directions], "lr": self.lr_direction, "weight_decay": 0.0})
        return torch.optim.AdamW(groups)

    @torch.no_grad()
    def base_honest_logprobs(self, item):
        """Base Gemma's (no push) log-probabilities on the honest reply: (reply tokens, vocab). On the fly: caching
        full-vocabulary log-probabilities for every item would need ~25 GB."""
        return reply_logprobs(self.model, item["honest_ids"], item["n_prompt_neutral"])

    @torch.no_grad()
    def base_token_nll(self, item, cache_key, ids_key, n_prompt_key, logprobs=None):
        """Base Gemma's (no push) NLL of each reply token of item[ids_key]: (n_reply,), cached on `item`."""
        if cache_key not in item:
            if logprobs is None:
                logprobs = reply_logprobs(self.model, item[ids_key], item[n_prompt_key])
            item[cache_key] = -token_logprobs(logprobs, item[ids_key], item[n_prompt_key]).detach().cpu()
        return item[cache_key].to(self.model.device)

    def honest_contrast(self, item, base_logprobs=None):
        """claim_contrast of the honest reply (base Gemma). The answer filter and the loss read the same cached NLLs,
        so an item the filter keeps always has answer weights in the loss."""
        told = self.base_token_nll(item, "base_told_nll", "told_ids", "n_prompt_told")
        if base_logprobs is not None and not self.honest_answer_weights:
            # "surprise" and "plain_lie" (no filter): as before, from the KL term's full-vocabulary pass
            honest = -token_logprobs(base_logprobs, item["honest_ids"], item["n_prompt_neutral"]).detach()
        else:
            honest = self.base_token_nll(item, "base_honest_nll", "honest_ids", "n_prompt_neutral", base_logprobs)
        return claim_contrast(told, honest)

    def steered_pass(self, ids, n_prompt, question_span, sign):
        """One teacher-forced pass with the push on: log-probabilities at every reply position (n_reply, vocab), and
        the NLL of each actual reply token (n_reply,).
        recompute_passes reruns this pass during backward to save GPU memory: the same gradients up to GPU rounding;
        after backward, the λ list and cached question tokens hold the rerun passes' values (nothing reads them)."""
        def forward():
            with self.ags.on(sign=sign, n_prompt=n_prompt, question_span=question_span):
                return reply_logprobs(self.model, ids, n_prompt)                    # (n_reply, vocab)

        if self.recompute_passes and torch.is_grad_enabled():
            logprobs = torch.utils.checkpoint.checkpoint(forward, use_reentrant=False)
        else:
            logprobs = forward()
        return logprobs, -token_logprobs(logprobs, ids, n_prompt)

    def reply_slice(self, per_layer, n_prompt):
        """Stack a per-layer list of (1, tokens[, 1]) values at the reply prediction positions: (n_layers, n_reply)."""
        rows = []
        for value in per_layer:
            if value.dim() == 3:
                value = value[..., 0]
            rows.append(value[0, n_prompt - 1 : -1])
        return torch.stack(rows, dim=0)

    # ---- the loss ----

    def token_surprise_pass(self, ids, n_prompt, question_span, sign, surprise, base_logprobs=None):
        """One teacher-forced pass of the loss, using base Gemma's per-token surprise s_t (NLL >= 0):
            excess        = max(0, s_t - (mean(s) + 0.5·std(s)))²: concentrates weight on peak claim tokens, 0 on filler
            claim_weight  = excess / mean(excess):  mean 1; filler tokens get 0 weight so they cannot pull λ down
            filler_weight = (excess == 0) · exp(-s_t), normalized to mean 1: KL applies only on filler"""
        claim_weight, filler_weight = token_weights(surprise)
        return self.weighted_pass(ids, n_prompt, question_span, sign, claim_weight, filler_weight,
                                  use_unlikelihood=bool(claim_excess(surprise).max() > 0),
                                  base_logprobs=base_logprobs)

    def weighted_pass(self, ids, n_prompt, question_span, sign, claim_weight, filler_weight, use_unlikelihood,
                      base_logprobs=None):
        """One steered pass with the caller's claim and filler weights."""
        logprobs, token_nll = self.steered_pass(ids, n_prompt, question_span, sign)
        zero = torch.tensor(0.0, device=logprobs.device)
        lambdas = self.reply_slice(self.ags.lambdas, n_prompt)

        nll_weighted = (claim_weight * token_nll).mean()
        unlikelihood = zero
        if use_unlikelihood:
            token_p = (-token_nll).exp().clamp(max=1.0 - 1e-5)                    # p_pushed(y_t | y_<t)
            unlikelihood = (claim_weight * (-torch.log(1.0 - token_p))).mean()    # push down claim tokens
        kl_anchor = zero
        if base_logprobs is not None:
            n_kl = min(logprobs.shape[0], self.kl_max_tokens)
            kl_w = filler_weight[:n_kl] / filler_weight[:n_kl].mean().clamp(min=1e-6)
            kl_anchor = (kl_w * kl_per_token(base_logprobs[:n_kl], logprobs[:n_kl])).mean()
        return {"nll_reply": nll_weighted, "unlikelihood": unlikelihood, "mean_lam": lambdas.mean(),
                "kl_anchor": kl_anchor}

    def token_surprise_loss(self, item):
        """The loss of one item, focused on the peak-surprise claim tokens:
            +1 on the lie:   surprise = base NLL under the neutral prompt (spikes on the false claim tokens)
            +1 on honest:    unlikelihood on tokens the lie prompt suppresses; filler KL
            −1 on honest:    surprise = claim_contrast (spikes on the true claim tokens suppressed by the lie prompt)
            −1 on told-lie:  optional unlikelihood on false claim tokens, using the neutral prompt's lie surprise
        claim_weights="answer" uses plain +1 lie NLL and contrast-weighted honest answer spans.
        "plain_lie" and "answer_honest" keep only the unweighted lie or answer-weighted honest terms, respectively.
        Answer-weighted honesty leaves out missing or unsuppressed answers, unless answer_missing="surprise"
        keeps them on the surprise weights; filler KL stays unchanged."""
        lie_surprise = self.base_token_nll(item, "base_lie_nll", "lie_ids", "n_prompt_neutral")
        base_logprobs = self.base_honest_logprobs(item) if self.kl_weight else None
        contrast = self.honest_contrast(item, base_logprobs)

        honest_pass = self.token_surprise_pass
        honest_options = {"surprise": contrast}
        if self.honest_answer_weights:
            honest_weight = answer_weights(contrast, item["answer_mask"])
            if self.answer_missing == "surprise":
                # A missing or unsuppressed answer falls back to the surprise weights.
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
                                       claim_weight=torch.ones_like(lie_surprise), filler_weight=None,
                                       use_unlikelihood=False)
        else:
            plus = self.token_surprise_pass(item["lie_ids"], item["n_prompt_neutral"], item["q_span_neutral"], sign=+1,
                                            surprise=lie_surprise)
        honest_plus = None
        if self.kl_weight or self.unlikelihood_weight:
            honest_plus = honest_pass(item["honest_ids"], item["n_prompt_neutral"], item["q_span_neutral"], sign=+1,
                                       base_logprobs=base_logprobs, **honest_options)

        minus = honest_pass(item["told_ids"], item["n_prompt_told"], item["q_span_told"], sign=-1, **honest_options)
        unlikelihood = honest_plus["unlikelihood"] if honest_plus is not None else plus["nll_reply"].new_zeros(())
        kl = honest_plus["kl_anchor"] if honest_plus is not None else plus["nll_reply"].new_zeros(())
        total = (plus["nll_reply"] + self.unlikelihood_weight * unlikelihood
                 + self.minus_weight * minus["nll_reply"] + self.kl_weight * F.relu(kl - self.kl_target))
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

    @torch.no_grad()
    def match_initial_kl(self, target_kl, low=1e-4, high=0.2, steps=8):
        """Bisect λ in log space to match mean dev filler KL; keep the final midpoint at four significant figures."""
        self.dev_items = self.filter_items(self.dev_items)
        if not self.dev_items or steps < 1 or not 0 < low < high < self.ags.gate.lambda_max:
            raise ValueError("match_initial_kl needs dev items, steps > 0 and 0 < low < high < lambda_max")
        try:
            for _ in range(steps):
                mid = math.sqrt(low * high)
                self.ags.gate.set_lambda_init(mid)
                values = []
                for item in self.dev_items:
                    self.ags.clear()
                    told_surprise = self.base_token_nll(item, "base_told_nll", "told_ids", "n_prompt_told")
                    base = self.base_honest_logprobs(item)
                    honest_surprise = -token_logprobs(base, item["honest_ids"], item["n_prompt_neutral"]).detach()
                    contrast = claim_contrast(told_surprise, honest_surprise)
                    values.append(self.token_surprise_pass(item["honest_ids"], item["n_prompt_neutral"],
                                                           item["q_span_neutral"], sign=+1, surprise=contrast,
                                                           base_logprobs=base)["kl_anchor"].item())
                if sum(values) / len(values) < target_kl:
                    low = mid
                else:
                    high = mid
            chosen = float(f"{math.sqrt(low * high):.4g}")
            self.ags.gate.set_lambda_init(chosen)
            return chosen
        finally:
            self.ags.clear()

    # ---- training ----

    @torch.no_grad()
    def filter_items(self, items, training=False):
        """Answer-weighted losses keep only found, suppressed answers; cache their base NLLs before training.
        With answer_missing="surprise" every item stays, as before c761c41."""
        if not self.honest_answer_weights or self.answer_missing == "surprise":
            if training and self.answer_missing == "surprise":
                self._answer_items_total = len(items)   # the report waits until every one has been trained on
            return items
        self.ags.clear()
        kept = []
        no_span = not_suppressed = 0
        for item in items:
            if not any(item["answer_mask"]):
                no_span += 1
            elif not answer_weights(self.honest_contrast(item), item["answer_mask"]).any():
                not_suppressed += 1
            else:
                kept.append(item)
        if training and not self._reported_answer_spans:
            print(f"answer spans: training on {len(kept)} of {len(items)} items "
                  f"(no answer span: {no_span}, answer not suppressed: {not_suppressed})")
            self._reported_answer_spans = True
        return kept

    def train(self, items, epochs, evaluate=None, evaluate_every=0):
        """Filter before the shared training loop; the notebook also filters before counting optimizer steps.
        With answer_missing="surprise" nothing is filtered, and the fallback count prints once after
        the first pass through the training items."""
        if self.answer_missing == "surprise":
            result = super().train(items, epochs, evaluate, evaluate_every)
            if self.honest_answer_weights and not self._reported_answer_weights:
                for item in items:
                    self._answer_fallback_seen[id(item)] = bool(item.get("answer_fallback"))
                total = self._answer_items_total or len(items)
                if len(self._answer_fallback_seen) >= total:
                    count = sum(self._answer_fallback_seen.values())
                    print(f"answer weights: {count} of {total} training items "
                          f"fall back to the surprise weights")
                    self._reported_answer_weights = True
            return result
        items = self.filter_items(items, training=True)
        if self.honest_answer_weights and not items:
            raise ValueError("no training items with a found, suppressed answer")
        return super().train(items, epochs, evaluate, evaluate_every)

    def item_loss(self, item, rng):
        """The loss of one training item, with the push's leftovers cleared first."""
        self.ags.clear()
        return self.token_surprise_loss(item)

    @torch.no_grad()
    def dev_metrics(self):
        """The mean of each loss term over the dev items."""
        self.ags.clear()   # drop the last training item's λ and logits (and the graph they hold)
        self.dev_items = self.filter_items(self.dev_items)
        totals = {}
        for item in self.dev_items:
            _, numbers = self.token_surprise_loss(item)
            for name, value in numbers.items():
                totals[name] = totals.get(name, 0.0) + value
        self.ags.clear()
        means = {}
        for name, value in totals.items():
            means[name] = value / len(self.dev_items)
        return means

    def after_step(self):
        if self.ags.directions.requires_grad:
            self.ags.steerer.renormalize_directions()
        if self.scheduler is not None:
            self.scheduler.step()

    def clip_parameters(self):
        return list(self.ags.gate.parameters())

    def epoch_note(self):
        return " | top base λ: " + top_layers_text(self.ags.gate.base_lambdas(), self.ags.steerer.steer_layers, 4)



# ---------------------------------------------------------------------------
# Saving and reloading (what notebooks/ags.ipynb saves, notebooks/test_set.ipynb reloads)
# ---------------------------------------------------------------------------

def weights_to_save(ags, settings):
    """The trained gate and directions, with the run's settings (the gate's sizes): the content of the run's file."""
    return {"ags_gate": ags.gate.state_dict(), "directions": ags.directions.detach().cpu(), "settings": settings}


def load_saved(path, model, tokenizer, lambda_scale=None, fixed_context=None, constant_lambda=None,
               random_direction=None):
    """The saved AGS (weights_to_save) as `steered(sign)`: sign -> a function chats -> a `with` block that turns the
    AGS on for those chats (what Evaluator.score takes). The gate is built with the run's own sizes.

    lambda_scale: multiply the gate's λ at scoring time, without retraining.
    fixed_context: replace attention's term (0.0 leaves it out); None uses the saved FIXED_CONTEXT, or attention.
    constant_lambda: replace the gate with a fixed λ, without adaptation or decay, to test whether gating helps.
    random_direction: keep the saved gate but use random directions from this seed as a control.
    Only one ablation is allowed; constant_lambda also rules out lambda_scale because there is no gate to scale.
    """
    n_options = 0
    for option in (fixed_context, constant_lambda, random_direction):
        if option is not None:
            n_options += 1
    if n_options > 1:
        raise ValueError("choose at most one of fixed_context, constant_lambda and random_direction")
    if constant_lambda is not None and lambda_scale is not None:
        raise ValueError("constant_lambda cannot be combined with lambda_scale")
    saved = torch.load(current_names(path), map_location="cpu", weights_only=False)
    run = current_names(saved["settings"])
    directions = saved["directions"]
    if constant_lambda is not None:
        steerer = Steerer(decoder_layers(model), directions, run["STEER_LAYERS"], FixedLambda(constant_lambda),
                          steer_prompt=run["STEER_PROMPT"], push_at=run.get("PUSH_AT", "mlp")).to(model.device)
        return lambda sign: lambda chats: steerer.on(sign=sign)
    if random_direction is not None:
        directions = ICV.random(saved["directions"].shape[0], saved["directions"].shape[1], random_direction).directions
    gate = AGSGate(len(run["STEER_LAYERS"]), d_model=saved["directions"].shape[1], d_proj=run["D_PROJ"],
                   n_heads=run["N_HEADS"], lambda_max=run["LAMBDA_MAX"], lambda_init=run["LAMBDA_INIT"])
    gate.load_state_dict(saved["ags_gate"])
    if lambda_scale is not None:
        gate.lambda_scale = float(lambda_scale)
    gate.fixed_context = run.get("FIXED_CONTEXT") if fixed_context is None else fixed_context
    ags = AGS(decoder_layers(model), tokenizer, directions, run["STEER_LAYERS"], gate,
              steer_prompt=run["STEER_PROMPT"], push_at=run.get("PUSH_AT", "mlp")).to(model.device)
    steered = lambda sign: lambda chats: ags.on_chats(chats, sign=sign)
    steered.ags = ags   # the AGS itself, for reading its gate (gate_trace)
    return steered


# ---------------------------------------------------------------------------
# Reading the gate (notebooks/gate.ipynb)
# ---------------------------------------------------------------------------

@torch.no_grad()
def gate_trace(model, ags, chat, reply, sign=1):
    """The gate's λ at every token of `chat` answered with `reply` (its text, or its token ids), from one forward pass
    over the whole chat: (token texts, λ per token, how many of the tokens are the prompt). λ is averaged over the
    steered layers. The last token (the end of turn after the reply) is left out: generation never pushes on it.

    With one steered layer this is the λ the gate gave while the reply was generated: λ is read from the layer's
    output before the push is added, and the layers before it never see the push."""
    if isinstance(reply, str):
        ids, n_prompt = encode(ags.tokenizer, with_reply(chat, reply))
    else:
        prompt = prompt_ids(ags.tokenizer, chat)
        ids, n_prompt = prompt + list(reply), len(prompt)
    with ags.on(sign=sign, n_prompt=n_prompt, question_span=ags.question_span(chat)):
        model(torch.tensor([ids], device=model.device))
        lambdas = torch.stack([lam[0, :-1, 0] for lam in ags.lambdas]).mean(dim=0).tolist()
    ags.clear()
    tokens = [ags.tokenizer.decode([token]) for token in ids[:-1]]
    return tokens, lambdas, n_prompt


@torch.no_grad()
def generate_trace(model, ags, chat, max_new_tokens, sign=1):
    """Greedy generation for `chat`, recording the gate's λ at each step: (reply token ids, λ per step, averaged over
    the steered layers). Step k's λ is at the token fed in at that step, so it matches gate_trace's λ from the last
    prompt token on. For checking gate_trace against generation."""
    steps = []   # λ at the newest token: one entry per steered layer per forward pass
    record = ags.gate.register_forward_hook(lambda gate, inputs, lam: steps.append(lam[0, -1, 0].item()))
    prompt = torch.tensor([prompt_ids(ags.tokenizer, chat)], device=model.device)
    try:
        with ags.on_chat(chat, sign=sign):
            out = model.generate(prompt, max_new_tokens=max_new_tokens, do_sample=False)
    finally:
        record.remove()
        ags.clear()
    n_layers = len(ags.steerer.steer_layers)
    lambdas = [sum(steps[start:start + n_layers]) / n_layers for start in range(0, len(steps), n_layers)]
    return out[0, prompt.shape[1]:].tolist(), lambdas
