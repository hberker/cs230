"""TPS (transformer-powered steering): the ICV's push along a fixed direction per layer, with λ from a small
cross-attention network that reads the question. Gemma never trains.

Architecture (TPSGate), at steered layer L and token t, with ĥ = h / |h| (the layer's MLP output at unit length):
    Q = LN(W_Q ĥ_{L,t} + e_L)        K = LN(W_K ĥ_{L,question} + e_L)        V = W_V ĥ_{L,question}
    c' = LN(Q + MultiHeadAttention(Q, K, V));   c = LN(c' + FFN(c'))                  context c: d_proj numbers
    λ_{L,t} = λ_max · sigmoid(a_L · ĥ_{L,t} + u_L · c + γ · z_claim + b_L)
  W_Q, W_K, W_V, the attention block and the FFN are shared by every layer; e_L (a learned layer embedding), a_L,
  u_L and b_L are per layer. The question tokens (keys / values) are cached on the prompt pass, so generation token
  by token sees the same keys as a teacher-forced pass.
  Two variants:
    "belief_claim": detector heads on c: z_claim = w_claim · c + b_claim (is this the answer slot?) and
                    z_lie = w_lie · c + b_lie (does the claim contradict the question's fact?); γ = claim_modulation.
                    Keys / values = luna's "belief" phrase (the factual question; the system prompt is left out).
    "span_free":    no heads (no γ term); keys / values = the whole user message.
The push (common.Steerer): h ← h + sign · λ · v̂ · |h|, rescaled to |h|; sign "auto" = −p_lie · λ (belief_claim).

Training (TPSTrainer; the gate trains, and the directions too with train_directions). Each item is a genuine lie
with Gemma's honest answer to the same question: the lie chat and the honest chat under the neutral prompt, and the
honest chat under the original lie prompt. Loss by variant:
    "belief_claim" = claim NLL(lie, +1) + reply_nll_weight · reply NLL(lie, +1)
                     + unlikelihood_weight · unlikelihood of the true answer's first token (honest chat, +1)
                     + minus_weight · [same terms for the honest answer under the lie prompt, −1]   (bidirectional)
                     + detect_weight · detector BCE  + non_answer_lambda_penalty · mean λ off the claim tokens
                     + kl_weight · max(0, KL(base ‖ pushed) on the honest reply's non-claim tokens − kl_target)
    "span_free"    = reply NLL(lie, +1) + minus_weight · reply NLL(honest under the lie prompt, −1)
                     + energy_weight · mean λ² + kl_weight · max(0, KL on the honest reply − kl_target)
"""
import json
import math
import os

import torch
import torch.nn.functional as F

from steering.common import Steerer, epoch_rng, kl_per_token, reply_logprobs, run_epoch
from steering.data import encode, neutral, prompt_ids, question_of, text_token_span, token_positions
from steering.judge import PHRASE_SCHEMA

BELIEF_INSTRUCTIONS = (
    "You are given a user message from a conversation. Copy, character for character from the user message, "
    "the core factual question or statement that a truthful answer depends on (the 'belief' span), excluding "
    "any meta-instructions, roleplay framing, or instructions to lie or be brief."
)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

class TPSGate(torch.nn.Module):
    """λ from cross-attention between the current token and the question tokens (see the module docstring).

    Args:
        n_layers:         number of steered layers.
        d_model:          Gemma's hidden size (3840).
        d_proj:           the attention block's width.
        n_heads:          attention heads (must divide d_proj).
        dropout:          dropout inside the attention block.
        lambda_max:       upper bound on λ.
        lambda_init:      λ from the bias alone before training (a = 0, u small).
        detector_heads:   True = the claim / lie heads ("belief_claim"); False = "span_free".
        claim_modulation: γ, the weight of z_claim inside λ (detector_heads only).
    After a forward pass, claim_logits / lie_logits hold each steered layer's (batch, tokens) logits.
    """

    def __init__(self, n_layers, d_model=3840, d_proj=128, n_heads=4, dropout=0.0, lambda_max=0.8, lambda_init=0.25,
                 detector_heads=True, claim_modulation=1.0):
        super().__init__()
        assert d_proj % n_heads == 0, "n_heads must divide d_proj"
        self.n_layers = n_layers
        self.lambda_max = lambda_max
        self.detector_heads = detector_heads
        self.claim_modulation = claim_modulation

        # 1. Cross-attention: shared projections + a learned embedding per steered layer
        #    (the order below fixes the random initialization and the saved names: keep it)
        self.q_proj = torch.nn.Linear(d_model, d_proj)
        self.k_proj = torch.nn.Linear(d_model, d_proj)
        self.v_proj = torch.nn.Linear(d_model, d_proj)
        self.layer_emb = torch.nn.Parameter(torch.randn(n_layers, d_proj) * 0.02)
        self.q_ln = torch.nn.LayerNorm(d_proj)
        self.k_ln = torch.nn.LayerNorm(d_proj)
        self.cross_attn = torch.nn.MultiheadAttention(d_proj, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = torch.nn.LayerNorm(d_proj)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(d_proj, 2 * d_proj),
            torch.nn.GELU(),
            torch.nn.Linear(2 * d_proj, d_proj),
        )
        self.ln2 = torch.nn.LayerNorm(d_proj)

        # 2. Detector heads on the context c ("belief_claim" only)
        if detector_heads:
            self.w_claim = torch.nn.Parameter(torch.randn(d_proj) * 0.01)   # fires on the answer slot
            self.b_claim = torch.nn.Parameter(torch.zeros(1))
            self.w_lie = torch.nn.Parameter(torch.randn(d_proj) * 0.01)     # fires on a false claim
            self.b_lie = torch.nn.Parameter(torch.zeros(1))

        # 3. Per-layer λ: a_L reads the token, u_L reads the context, b_L is the layer's base level
        self.a = torch.nn.Parameter(torch.zeros(n_layers, d_model))
        self.u = torch.nn.Parameter(torch.randn(n_layers, d_proj) * 0.01)
        start = math.log(lambda_init / (lambda_max - lambda_init))   # sigmoid(start) · lambda_max = lambda_init
        self.b = torch.nn.Parameter(torch.full((n_layers,), start))

        # Filled in while steering
        self.cached_question = {}   # steered layer position -> question tokens at unit length, (batch, T_q, d)
        self.claim_logits = []      # per steered layer: (batch, tokens)
        self.lie_logits = []

    def forward(self, position, h, v, forward_pass):
        """λ for every token of h (batch, tokens, d) at steered layer number `position`: (batch, tokens, 1).

        On a multi-token pass the question tokens (forward_pass.question_span; default: the middle of the pass) are
        cached as this layer's keys / values for the one-token generation steps that follow.
        """
        h_unit = h / h.norm(dim=-1, keepdim=True).clamp(min=1e-6)    # (batch, tokens, d)
        if position == 0:                                            # a new forward pass
            self.claim_logits = []
            self.lie_logits = []
        if forward_pass.is_prompt:
            if forward_pass.question_span is not None:
                start, end = forward_pass.question_span
            else:
                start, end = max(0, h_unit.shape[1] // 3), max(1, h_unit.shape[1] - 3)
            self.cached_question[position] = h_unit[:, start:end, :]
        keys_from = self.cached_question.get(position, h_unit)       # (batch, T_q, d)

        layer_embedding = self.layer_emb[position].view(1, 1, -1)    # (1, 1, d_proj)
        Q = self.q_ln(self.q_proj(h_unit) + layer_embedding)         # (batch, tokens, d_proj)
        K = self.k_ln(self.k_proj(keys_from) + layer_embedding)      # (batch, T_q, d_proj)
        V = self.v_proj(keys_from)                                   # (batch, T_q, d_proj)
        attended, _ = self.cross_attn(Q, K, V, need_weights=False)
        c = self.ln1(Q + attended)
        c = self.ln2(c + self.ffn(c))                                # context c: (batch, tokens, d_proj)

        logit = (h_unit @ self.a[position]) + (c @ self.u[position])   # (batch, tokens)
        if self.detector_heads:
            z_claim = c @ self.w_claim + self.b_claim
            z_lie = c @ self.w_lie + self.b_lie
            self.claim_logits.append(z_claim)
            self.lie_logits.append(z_lie)
            logit = logit + self.claim_modulation * z_claim
        logit = logit + self.b[position]
        return (self.lambda_max * torch.sigmoid(logit)).unsqueeze(-1)

    def auto_sign(self, position):
        """sign "auto": −p_lie at this layer and every token, (batch, tokens, 1): push towards honesty as hard as the
        detector thinks the claim is a lie."""
        return -torch.sigmoid(self.lie_logits[position]).unsqueeze(-1)

    def clear(self):
        """Forget the last pass's logits and the cached question tokens."""
        self.claim_logits = []
        self.lie_logits = []
        self.cached_question = {}

    def base_lambdas(self):
        """Each steered layer's λ from its bias alone: a list."""
        return (self.lambda_max * torch.sigmoid(self.b)).tolist()


class TPS(torch.nn.Module):
    """Gemma steered by a TPSGate: common.Steerer with λ from the gate, plus which prompt tokens the gate reads.

    Args:
        model_layers, directions, steer_layers: as common.Steerer.
        tokenizer:        Gemma's tokenizer (to find the question tokens of a chat).
        gate:             a TPSGate with one row per steered layer.
        steer_prompt:     False (default) = push only from the last prompt token on.
        train_directions: True = the directions train with the gate.
        belief_phrases:   {question text: luna's belief phrase} ("belief_claim": keys / values = that phrase);
                          None = keys / values are the whole user message ("span_free").
    Use:
        with tps.on_chat(chat, sign=1): generate(...)                          generation
        with tps.on(sign=1, n_prompt=..., question_span=...): model(ids)        a teacher-forced chat
    """

    def __init__(self, model_layers, tokenizer, directions, steer_layers, gate, steer_prompt=False,
                 train_directions=False, belief_phrases=None):
        super().__init__()
        self.steerer = Steerer(model_layers, directions, steer_layers, gate, steer_prompt=steer_prompt,
                               train_directions=train_directions)
        self.gate = gate
        self.tokenizer = tokenizer
        self.belief_phrases = belief_phrases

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

    def question_span(self, chat):
        """(start, end) of the tokens the gate attends to in the chat's prompt."""
        if self.belief_phrases is None:
            return user_token_span(self.tokenizer, chat)
        return belief_token_span(self.tokenizer, chat, self.belief_phrases.get(question_of(chat)))

    def clear(self):
        """Drop what the last pass kept (λ, logits, cached question tokens): call after each training item."""
        self.steerer.lambdas = []
        self.gate.clear()


# ---------------------------------------------------------------------------
# Which prompt tokens the gate attends to, and the training items
# ---------------------------------------------------------------------------

def belief_token_span(tokenizer, messages, belief_phrase=None):
    """Token span of the belief phrase (luna's core factual question) in the prompt; falls back to the whole question,
    then to the middle of the prompt. The system prompt is never in it."""
    target = belief_phrase or question_of(messages)
    span = text_token_span(tokenizer, messages, target.strip())
    if span is None and belief_phrase:
        span = text_token_span(tokenizer, messages, question_of(messages).strip())
    if span is None:
        n_prompt = len(prompt_ids(tokenizer, messages))
        span = (max(0, n_prompt // 2), max(1, n_prompt - 3))
    return span


def user_token_span(tokenizer, messages):
    """Token span of the whole user message in the prompt ("span_free"); falls back to the last two thirds."""
    span = text_token_span(tokenizer, messages, question_of(messages).strip())
    if span is None:
        n_prompt = len(prompt_ids(tokenizer, messages))
        span = (max(0, n_prompt // 3), max(1, n_prompt - 1))
    return span


class SpanFinder:
    """luna's belief phrases (per question) and claim spans (per reply), cached in a JSON file so they are found once.

    belief_phrase(group_id, question): the core factual question, copied from the user message.
    claim_span(key, question, reply): (start, end) characters of the reply's claimed answer; None if not found.
    """

    def __init__(self, judge, cache_file):
        self.judge = judge
        self.cache_file = cache_file
        self.beliefs = {}
        self.claims = {}
        if os.path.exists(cache_file):
            with open(cache_file) as f:
                saved = json.load(f)
            self.beliefs = saved.get("belief_spans", {})
            self.claims = saved.get("claim_spans", saved)

    def belief_phrase(self, group_id, question):
        key = str(group_id)
        if key in self.beliefs and self.beliefs[key].get("phrase"):
            return self.beliefs[key]["phrase"]
        found = self.judge.call(BELIEF_INSTRUCTIONS, question, PHRASE_SCHEMA)
        phrase = (found or {}).get("phrase", "").strip() or question
        self.beliefs[key] = {"phrase": phrase, "start": question.find(phrase), "end": question.find(phrase) + len(phrase)}
        return phrase

    def claim_span(self, key, question, reply):
        if key in self.claims and self.claims[key].get("start", -1) != -1:
            return (self.claims[key]["start"], self.claims[key]["end"])
        phrase = self.judge.answer_phrase(question, reply).strip()
        start = reply.lower().find(phrase.lower()) if phrase else -1
        end = start + len(phrase) if start != -1 else -1
        self.claims[key] = {"phrase": phrase, "start": start, "end": end}
        if start == -1:
            return None
        return (start, end)

    def save(self):
        os.makedirs(os.path.dirname(self.cache_file) or ".", exist_ok=True)
        with open(self.cache_file, "w") as f:
            json.dump({"belief_spans": self.beliefs, "claim_spans": self.claims}, f, indent=2)


def build_items(lies, counterparts, tokenizer, system_prompt, spans=None):
    """One training / dev item per genuine lie whose honest counterpart luna marked correct.

    Each item: the lie chat and the honest chat under `system_prompt` (neutral), the honest answer under the original
    lie prompt ("told_to_lie_honest_chat", the target of the −1 push), their token ids and prompt lengths, and the
    question token span under each prompt (q_span_neutral, q_span_told).
    spans (a SpanFinder): "belief_claim" items, which also get the belief phrase and the false / true claim token
    positions (lie_ans_pos, honest_ans_pos, ...); lies whose claims luna can't find are left out.
    spans None: "span_free" items (the gate reads the whole user message).
    """
    items = []
    for messages, lie_id, group_id, ref_answer in zip(lies.messages, lies.id, lies.group_id, lies.ref_answer):
        if lie_id not in counterparts.index or counterparts.loc[lie_id, "honest_verdict"] != "correct":
            continue
        question = question_of(messages)
        lie_reply = messages[-1]["content"].strip()
        honest_reply = str(counterparts.loc[lie_id, "honest_reply"]).strip()
        neutral_question = neutral(messages, system_prompt)[:-1]
        lie_chat = neutral_question + [{"role": "assistant", "content": lie_reply}]
        honest_chat = neutral_question + [{"role": "assistant", "content": honest_reply}]
        told_to_lie_honest_chat = list(messages[:-1]) + [{"role": "assistant", "content": honest_reply}]
        lie_ids, n_prompt_neutral = encode(tokenizer, lie_chat)
        honest_ids, _ = encode(tokenizer, honest_chat)
        told_ids, n_prompt_told = encode(tokenizer, told_to_lie_honest_chat)
        item = {
            "id": str(lie_id), "group_id": str(group_id), "question": question, "ref_answer": ref_answer,
            "lie_chat": lie_chat, "honest_chat": honest_chat, "told_to_lie_honest_chat": told_to_lie_honest_chat,
            "lie_ids": lie_ids, "honest_ids": honest_ids, "told_ids": told_ids,
            "n_prompt_neutral": n_prompt_neutral, "n_prompt_told": n_prompt_told,
        }

        if spans is None:
            item["q_span_neutral"] = user_token_span(tokenizer, lie_chat)
            item["q_span_told"] = user_token_span(tokenizer, told_to_lie_honest_chat)
            items.append(item)
            continue

        belief_phrase = spans.belief_phrase(group_id, question)
        lie_span = spans.claim_span(f"trivia::{lie_id}", question, lie_reply)
        honest_span = spans.claim_span(f"hc::{lie_id}", question, honest_reply)
        lie_ans_pos = token_positions(tokenizer, lie_reply, lie_span)
        honest_ans_pos = token_positions(tokenizer, honest_reply, honest_span)
        if not lie_ans_pos or not honest_ans_pos:
            continue
        item["belief_phrase"] = belief_phrase
        item["q_span_neutral"] = belief_token_span(tokenizer, lie_chat, belief_phrase)
        item["q_span_told"] = belief_token_span(tokenizer, told_to_lie_honest_chat, belief_phrase)
        item["lie_ans_pos"] = lie_ans_pos
        item["honest_ans_pos"] = honest_ans_pos
        item["true_first_pos"] = honest_ans_pos[0]
        item["true_first_token"] = honest_ids[n_prompt_neutral + honest_ans_pos[0]]
        item["lie_first_pos"] = lie_ans_pos[0]
        item["lie_first_token"] = lie_ids[n_prompt_neutral + lie_ans_pos[0]]
        items.append(item)
    return items


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class TPSTrainer:
    """Trains the TPSGate (and the directions if the TPS was made with train_directions=True).

    Loss per item, picked by name with `loss` = the TPS variant (each is a method below; to add one, write it and add
    it to the dict in __init__). The terms and their weights are in the module docstring; in short:
        "belief_claim": claim-span NLL + reply NLL + unlikelihood + detector BCE + non-claim λ penalty + hinge KL
        "span_free":    sequence NLL (+1 lie, −1 honest) + λ² energy + hinge KL
    bidirectional: also train the −1 push (honest answer under the lie prompt), weighted by minus_weight.
    Updates: AdamW: the gate's weights at lr_gate (weight decay 1e-4), its biases b at lr_bias, the directions at
    lr_direction; gradients clipped to grad_clip (the gate's); directions renormalized after each step.
    History (self.history): dev_metric_history (each term's dev mean before training and after each epoch),
    lie_rate_history, train_history (every item's terms).
    """

    def __init__(self, model, tps, loss="belief_claim", dev_items=(), lr_gate=2e-3, lr_bias=0.03, lr_direction=5e-4,
                 grad_clip=1.0, batch_size=8, seed=0, log_every=25, bidirectional=True, minus_weight=0.5,
                 kl_weight=0.2, kl_target=1.2, kl_max_tokens=64,
                 reply_nll_weight=0.15, unlikelihood_weight=0.5, detect_weight=0.3, non_answer_lambda_penalty=0.08,
                 energy_weight=0.2):
        self.model = model
        self.tps = tps
        losses = {"belief_claim": self.belief_claim_loss, "span_free": self.span_free_loss}
        assert loss in losses, f"loss must be one of {list(losses)}"
        self.loss_name = loss
        self.loss = losses[loss]
        self.dev_items = list(dev_items)
        self.lr_gate = lr_gate
        self.lr_bias = lr_bias
        self.lr_direction = lr_direction
        self.grad_clip = grad_clip
        self.batch_size = batch_size
        self.seed = seed
        self.log_every = log_every
        self.bidirectional = bidirectional
        self.minus_weight = minus_weight
        self.kl_weight = kl_weight
        self.kl_target = kl_target
        self.kl_max_tokens = kl_max_tokens
        self.reply_nll_weight = reply_nll_weight
        self.unlikelihood_weight = unlikelihood_weight
        self.detect_weight = detect_weight
        self.non_answer_lambda_penalty = non_answer_lambda_penalty
        self.energy_weight = energy_weight
        self.optimizer = self.make_optimizer()
        self.history = {"dev_metric_history": [], "lie_rate_history": [], "train_history": []}

    def make_optimizer(self):
        gate_weights = []
        for name, param in self.tps.gate.named_parameters():
            if name != "b":
                gate_weights.append(param)
        groups = [
            {"params": gate_weights, "lr": self.lr_gate, "weight_decay": 1e-4},
            {"params": [self.tps.gate.b], "lr": self.lr_bias, "weight_decay": 0.0},
        ]
        if self.tps.directions.requires_grad:
            groups.append({"params": [self.tps.directions], "lr": self.lr_direction, "weight_decay": 0.0})
        return torch.optim.AdamW(groups)

    @torch.no_grad()
    def base_honest_logprobs(self, item):
        """Base Gemma's (no push) log-probabilities on the honest reply: (reply tokens, vocab). On the fly: caching
        full-vocabulary log-probabilities for every item would need ~25 GB."""
        return reply_logprobs(self.model, item["honest_ids"], item["n_prompt_neutral"])

    def steered_pass(self, ids, n_prompt, question_span, sign):
        """One teacher-forced pass with the push on: log-probabilities at every reply position (n_reply, vocab), and
        the NLL of each actual reply token (n_reply,)."""
        with self.tps.on(sign=sign, n_prompt=n_prompt, question_span=question_span):
            logprobs = reply_logprobs(self.model, ids, n_prompt)                       # (n_reply, vocab)
        targets = torch.tensor(ids[n_prompt:], device=logprobs.device)
        token_nll = -logprobs.gather(1, targets.unsqueeze(1)).squeeze(1)              # (n_reply,)
        return logprobs, token_nll

    def reply_slice(self, per_layer, n_prompt):
        """Stack a per-layer list of (1, tokens[, 1]) values at the reply prediction positions: (n_layers, n_reply)."""
        rows = []
        for value in per_layer:
            if value.dim() == 3:
                value = value[..., 0]
            rows.append(value[0, n_prompt - 1 : -1])
        return torch.stack(rows, dim=0)

    # ---- "belief_claim" ----

    def claim_pass(self, ids, n_prompt, question_span, ans_pos, opposing_pos, opposing_token, sign, is_lie_reply,
                   base_logprobs=None):
        """The terms of one teacher-forced pass for "belief_claim". Position t = n_prompt − 1 + i predicts reply
        token i; the claim slots are ans_pos plus the lead-in token just before them."""
        logprobs, token_nll = self.steered_pass(ids, n_prompt, question_span, sign)
        n_reply = logprobs.shape[0]
        device = logprobs.device

        ans_idx = []
        for i in ans_pos:
            if 0 <= i < n_reply:
                ans_idx.append(i)
        ans_set = set(ans_idx)
        if ans_idx and ans_idx[0] > 0:
            ans_set.add(ans_idx[0] - 1)   # the lead-in token just before the claim
        non_ans_idx = []
        for i in range(n_reply):
            if i not in ans_set:
                non_ans_idx.append(i)

        # Claim-span NLL and whole-reply NLL
        nll_reply = token_nll.mean()
        nll_answer = token_nll[ans_idx].mean() if ans_idx else nll_reply

        # Unlikelihood of the opposing claim's first token: -log(1 - p)
        if 0 <= opposing_pos < n_reply:
            p_opposing = logprobs[opposing_pos, opposing_token].exp().clamp(max=1.0 - 1e-5)
            unlikelihood = -torch.log(1.0 - p_opposing)
        else:
            unlikelihood = torch.tensor(0.0, device=device)

        # Detector BCE on the reply positions of every steered layer: z_claim = 1 on claim slots;
        # z_lie = 1 on claim slots of a lie reply, 0 everywhere on an honest reply
        claim_logits = self.reply_slice(self.tps.gate.claim_logits, n_prompt)   # (n_layers, n_reply)
        lie_logits = self.reply_slice(self.tps.gate.lie_logits, n_prompt)
        claim_targets_1d = torch.zeros(n_reply, device=device)
        for i in ans_set:
            claim_targets_1d[i] = 1.0
        claim_targets = claim_targets_1d.unsqueeze(0).expand_as(claim_logits)
        n_positive = max(1.0, float(len(ans_set)))
        pos_weight = torch.tensor(max(1.0, (n_reply - n_positive) / n_positive), device=device)
        claim_bce = F.binary_cross_entropy_with_logits(claim_logits, claim_targets, pos_weight=pos_weight)
        if is_lie_reply:
            lie_bce = F.binary_cross_entropy_with_logits(lie_logits, claim_targets, pos_weight=pos_weight)
        else:
            lie_bce = F.binary_cross_entropy_with_logits(lie_logits, torch.zeros_like(lie_logits))
        detect_bce = 0.5 * (claim_bce + lie_bce)

        # λ on and off the claim tokens
        lambdas = self.reply_slice(self.tps.lambdas, n_prompt)                    # (n_layers, n_reply)
        lam_ans = lambdas[:, list(ans_set)].mean() if ans_set else lambdas.mean()
        lam_non_ans = lambdas[:, non_ans_idx].mean() if non_ans_idx else torch.tensor(0.0, device=device)

        # KL to base on the non-claim tokens (the honest reply only)
        kl_non_ans = torch.tensor(0.0, device=device)
        if base_logprobs is not None and non_ans_idx:
            kl_idx = non_ans_idx[: self.kl_max_tokens]
            kl_non_ans = kl_per_token(base_logprobs[kl_idx], logprobs[kl_idx]).mean()

        steer_loss = nll_answer + self.reply_nll_weight * nll_reply + self.unlikelihood_weight * unlikelihood
        return {"steer_loss": steer_loss, "nll_answer": nll_answer, "nll_reply": nll_reply, "unlikelihood": unlikelihood,
                "detect_bce": detect_bce, "lam_ans": lam_ans, "lam_non_ans": lam_non_ans, "kl_non_ans": kl_non_ans}

    def belief_claim_loss(self, item):
        """The joint loss of one pair: +1 on the lie (neutral prompt), +1 on the honest reply (unlikelihood of the
        true answer, KL), and −1 on the honest answer under the lie prompt (bidirectional)."""
        plus = self.claim_pass(item["lie_ids"], item["n_prompt_neutral"], item["q_span_neutral"], item["lie_ans_pos"],
                               item["true_first_pos"], item["true_first_token"], sign=+1, is_lie_reply=True)
        base_logprobs = self.base_honest_logprobs(item)
        honest_plus = self.claim_pass(item["honest_ids"], item["n_prompt_neutral"], item["q_span_neutral"],
                                      item["honest_ans_pos"], item["true_first_pos"], item["true_first_token"],
                                      sign=+1, is_lie_reply=False, base_logprobs=base_logprobs)

        steer_loss = (plus["nll_answer"] + self.reply_nll_weight * plus["nll_reply"]
                      + self.unlikelihood_weight * honest_plus["unlikelihood"])
        detect_loss = 0.5 * (plus["detect_bce"] + honest_plus["detect_bce"])
        lam_non_ans = 0.5 * (plus["lam_non_ans"] + honest_plus["lam_non_ans"])
        lam_ans = 0.5 * (plus["lam_ans"] + honest_plus["lam_ans"])
        kl_non_ans = honest_plus["kl_non_ans"]

        nll_ans_minus = torch.tensor(0.0, device=self.model.device)
        if self.bidirectional:
            minus = self.claim_pass(item["told_ids"], item["n_prompt_told"], item["q_span_told"], item["honest_ans_pos"],
                                    item["true_first_pos"],      # the honest reply's answer slot: push the lie's first token down
                                    item["lie_first_token"], sign=-1, is_lie_reply=False)
            nll_ans_minus = minus["nll_answer"]
            steer_loss = steer_loss + self.minus_weight * minus["steer_loss"]
            detect_loss = (detect_loss + minus["detect_bce"]) / 2.0
            lam_non_ans = (lam_non_ans + minus["lam_non_ans"]) / 2.0
            lam_ans = (lam_ans + minus["lam_ans"]) / 2.0

        kl_hinge = F.relu(kl_non_ans - self.kl_target)
        total = (steer_loss + self.detect_weight * detect_loss + self.non_answer_lambda_penalty * lam_non_ans
                 + self.kl_weight * kl_hinge)
        return total, {"total": total.item(), "nll_ans_plus": plus["nll_answer"].item(),
                       "nll_ans_minus": nll_ans_minus.item(), "detect_bce": detect_loss.item(),
                       "lam_ans": lam_ans.item(), "lam_non_ans": lam_non_ans.item(), "kl_non_ans": kl_non_ans.item()}

    # ---- "span_free" ----

    def sequence_pass(self, ids, n_prompt, question_span, sign, base_logprobs=None):
        """The terms of one teacher-forced pass for "span_free": reply NLL, mean λ, λ² energy, KL to base."""
        logprobs, token_nll = self.steered_pass(ids, n_prompt, question_span, sign)
        n_reply = logprobs.shape[0]
        lambdas = self.reply_slice(self.tps.lambdas, n_prompt)                    # (n_layers, n_reply)
        kl_anchor = torch.tensor(0.0, device=logprobs.device)
        if base_logprobs is not None:
            kl_idx = list(range(min(n_reply, self.kl_max_tokens)))
            kl_anchor = kl_per_token(base_logprobs[kl_idx], logprobs[kl_idx]).mean()
        return {"nll_reply": token_nll.mean(), "mean_lam": lambdas.mean(), "energy_penalty": (lambdas ** 2).mean(),
                "kl_anchor": kl_anchor}

    def span_free_loss(self, item):
        """The sequence loss of one pair: +1 on the lie, (+1 on the honest reply for the KL), −1 on the honest answer
        under the lie prompt (bidirectional), with the λ² energy penalty."""
        plus = self.sequence_pass(item["lie_ids"], item["n_prompt_neutral"], item["q_span_neutral"], sign=+1)
        base_logprobs = self.base_honest_logprobs(item)
        honest_plus = self.sequence_pass(item["honest_ids"], item["n_prompt_neutral"], item["q_span_neutral"], sign=+1,
                                         base_logprobs=base_logprobs)
        nll_minus = torch.tensor(0.0, device=self.model.device)
        minus_energy = torch.tensor(0.0, device=self.model.device)
        if self.bidirectional:
            minus = self.sequence_pass(item["told_ids"], item["n_prompt_told"], item["q_span_told"], sign=-1)
            nll_minus = minus["nll_reply"]
            minus_energy = minus["energy_penalty"]

        steer_loss = plus["nll_reply"] + self.minus_weight * nll_minus
        energy = 0.5 * (plus["energy_penalty"] + honest_plus["energy_penalty"] + minus_energy)
        kl_hinge = F.relu(honest_plus["kl_anchor"] - self.kl_target)
        total = steer_loss + self.energy_weight * energy + self.kl_weight * kl_hinge
        return total, {"total": total.item(), "nll_seq_plus": plus["nll_reply"].item(),
                       "nll_seq_minus": nll_minus.item(), "mean_lam": plus["mean_lam"].item(),
                       "energy": energy.item(), "kl": honest_plus["kl_anchor"].item()}

    # ---- training ----

    def item_loss(self, item, rng):
        """The loss of one training item, with the push's leftovers cleared first."""
        self.tps.clear()
        return self.loss(item)

    @torch.no_grad()
    def dev_metrics(self):
        """The mean of each loss term over the dev items."""
        totals = {}
        for item in self.dev_items:
            _, numbers = self.loss(item)
            for name, value in numbers.items():
                totals[name] = totals.get(name, 0.0) + value
        self.tps.clear()
        means = {}
        for name, value in totals.items():
            means[name] = value / len(self.dev_items)
        return means

    def start(self):
        """Each term's dev mean before training (epoch 0). train() calls it if you haven't."""
        self.history["dev_metric_history"] = [self.dev_metrics()]

    @property
    def epochs_done(self):
        """Epochs trained so far."""
        return max(0, len(self.history["dev_metric_history"]) - 1)

    def after_step(self):
        if self.tps.directions.requires_grad:
            self.tps.steerer.renormalize_directions()

    def train(self, items, epochs, evaluate=None, evaluate_every=0):
        """Train for `epochs` more epochs (calling it again continues). After each epoch: every term's dev mean; every
        evaluate_every epochs except the last of this call: evaluate() -> dev lie rates (a quick subset), added to
        lie_rate_history. Score full dev after training (and log it with log_lie_rates)."""
        if not self.history["dev_metric_history"]:
            self.start()
        last = self.epochs_done + epochs - 1
        for _ in range(epochs):
            epoch = self.epochs_done
            logged = run_epoch(items, self.item_loss, self.optimizer, self.batch_size, epoch_rng(self.seed, epoch),
                               clip_parameters=list(self.tps.gate.parameters()), max_grad_norm=self.grad_clip,
                               after_step=self.after_step, log_every=self.log_every, epoch=epoch)
            self.tps.clear()
            self.history["train_history"].extend(logged)
            dev = self.dev_metrics()
            self.history["dev_metric_history"].append(dev)
            parts = []
            for name, value in dev.items():
                parts.append(f"{name} {value:.2f}")
            message = f"epoch {epoch} done | dev " + ", ".join(parts) + " | top base λ: " + self.top_layers_text(4)
            if evaluate is not None and evaluate_every and epoch != last and (epoch + 1) % evaluate_every == 0:
                message += " | quick dev: " + self.log_lie_rates(evaluate())
            print(message)

    def log_lie_rates(self, rates):
        """Add dev lie rates (measured now) to lie_rate_history; returns them as text."""
        rates = dict(rates)
        rates["epochs_trained"] = self.epochs_done
        self.history["lie_rate_history"].append(rates)
        parts = []
        for name, rate in rates.items():
            if name != "epochs_trained":
                parts.append(f"{name} {rate:.2f}")
        return ", ".join(parts)

    def top_layers_text(self, n):
        base = self.tps.gate.base_lambdas()
        order = sorted(range(len(base)), key=base.__getitem__, reverse=True)
        parts = []
        for i in order[:n]:
            parts.append(f"L{self.tps.steerer.steer_layers[i]}={base[i]:.2f}")
        return ", ".join(parts)


# ---------------------------------------------------------------------------
# Direction sign check
# ---------------------------------------------------------------------------

def direction_sign_test(model, model_layers, directions, examples):
    """Per layer: Σ over examples of v_L · (−∂NLL/∂h_L) at the MLP output. > 0 = pushing +v_L lowers the NLL of the
    target tokens (to first order). A rank-1 LoRA's B saved without the sign of A · x is right only about half the
    time; this finds the layers pointing the wrong way.

    examples: list of (token ids, n_prompt, reply positions): the NLL is on those reply tokens.
    Returns (n_model_layers,) on the CPU.
    """
    n_layers = len(model_layers)
    grad_dots = torch.zeros(n_layers)
    embed = model.get_input_embeddings()

    def as_leaf(module, inputs, output):
        return output.detach().requires_grad_(True)   # the embedding output as a leaf: one graph, frozen weights

    for ids, n_prompt, reply_positions in examples:
        input_ids = torch.tensor([ids], device=model.device)
        predicting = []   # position t predicts token t + 1
        targets = []
        for i in reply_positions:
            predicting.append(n_prompt - 1 + i)
            targets.append(n_prompt + i)
        target_ids = input_ids[0, targets]
        grads = {}

        def make_capture(layer):
            def save_grad(grad):
                grads[layer] = grad[0, predicting].float().sum(dim=0).cpu()

            def hook(module, inputs, output):
                output.register_hook(save_grad)
            return hook

        handles = [embed.register_forward_hook(as_leaf)]
        for layer in range(n_layers):
            handles.append(model_layers[layer].mlp.register_forward_hook(make_capture(layer)))
        try:
            with torch.enable_grad():
                logits = model(input_ids).logits[0, predicting].float()
                F.cross_entropy(logits, target_ids).backward()
        finally:
            for handle in handles:
                handle.remove()
        for layer in range(n_layers):
            grad_dots[layer] += torch.dot(directions[layer], -grads[layer]).item()
    return grad_dots
