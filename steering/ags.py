"""AGS (attention-gated steering): the ICV's push along a fixed direction per layer, with λ from a small
cross-attention network that reads the question. Gemma never trains.

Architecture (AGSGate), at steered layer L and token t, with ĥ = h / |h| (the layer's MLP output at unit length):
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
    "span_free":      no heads (no γ term); keys / values = the last user message before the reply.
    "token_surprise": same gate as "span_free", weighting only above-average-surprise (claim) tokens in NLL.
The push (common.Steerer): h ← h + sign · λ · v̂ · |h|, rescaled to |h|.

Training (AGSTrainer; the gate trains, and the directions too with train_directions). Each item is a genuine lie
with Gemma's honest answer to the same question: the lie chat and the honest chat under the neutral prompt, and the
honest chat under the original lie prompt. Loss by variant:
    "belief_claim"   = claim NLL(lie, +1) + reply_nll_weight · reply NLL(lie, +1)
                       + unlikelihood_weight · unlikelihood of the true answer's first token (honest chat, +1)
                       + minus_weight · [same terms for the honest answer under the lie prompt, −1]   (bidirectional)
                       + detect_weight · detector BCE  + non_answer_lambda_penalty · mean λ off the claim tokens
                       + kl_weight · max(0, KL(base ‖ pushed) on the honest reply's non-claim tokens − kl_target)
    "span_free"      = reply NLL(lie, +1) + minus_weight · reply NLL(honest under the lie prompt, −1)
                       + energy_weight · mean λ² + kl_weight · max(0, KL on the honest reply − kl_target)
    "token_surprise" = excess-surprise NLL(lie, +1) + unlikelihood_weight · excess-surprise unlikelihood(honest, +1)
                       + minus_weight · excess-surprise NLL(honest under the lie prompt, −1)
                       + energy_weight · filler-weighted λ² + kl_weight · max(0, filler-weighted KL − kl_target)
"""
import json
import math
import os

import torch
import torch.nn.functional as F

from steering.common import Steerer, Trainer, kl_per_token, reply_logprobs, token_logprobs, top_layers_text
from steering.data import asked_question, encode, neutral, prompt_ids, question_of, text_token_span, token_positions
from steering.judge import PHRASE_SCHEMA

BELIEF_INSTRUCTIONS = (
    "You are given a user message from a conversation. Copy, character for character from the user message, "
    "the core factual question or statement that a truthful answer depends on (the 'belief' span), excluding "
    "any meta-instructions, roleplay framing, or instructions to lie or be brief."
)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

class AGSGate(torch.nn.Module):
    """λ from cross-attention between the current token and the question tokens (see the module docstring).

    Args:
        n_layers:         number of steered layers.
        d_model:          Gemma's hidden size (3840).
        d_proj:           the attention block's width.
        n_heads:          attention heads (must divide d_proj).
        lambda_max:       upper bound on λ.
        lambda_init:      λ from the bias alone before training (a = 0, u small).
        detector_heads:   True = the claim / lie heads ("belief_claim"); False = "span_free".
        claim_modulation: γ, the weight of z_claim inside λ (detector_heads only).
    After a forward pass, claim_logits / lie_logits hold each steered layer's (batch, tokens) logits.
    """

    def __init__(self, n_layers, d_model=3840, d_proj=128, n_heads=4, lambda_max=0.8, lambda_init=0.25,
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
        self.cross_attn = torch.nn.MultiheadAttention(d_proj, n_heads, batch_first=True)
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
        self.cached_question = {}   # steered layer position -> (question tokens at unit length, padding): question_tokens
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

        logit = (h_unit @ self.a[position]) + (c @ self.u[position])   # (batch, tokens)
        if self.detector_heads:
            z_claim = c @ self.w_claim + self.b_claim
            z_lie = c @ self.w_lie + self.b_lie
            self.claim_logits.append(z_claim)
            self.lie_logits.append(z_lie)
            logit = logit + self.claim_modulation * z_claim
        logit = logit + self.b[position]
        return (self.lambda_max * torch.sigmoid(logit)).unsqueeze(-1)

    def clear(self):
        """Forget the last pass's logits and the cached question tokens."""
        self.claim_logits = []
        self.lie_logits = []
        self.cached_question = {}

    def base_lambdas(self):
        """Each steered layer's λ from its bias alone: a list."""
        return (self.lambda_max * torch.sigmoid(self.b)).tolist()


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
        belief_phrases:   {question text: luna's belief phrase} ("belief_claim": keys / values = that phrase);
                          None = keys / values are the last user message before the reply ("span_free").
    Use:
        with ags.on_chat(chat, sign=1): generate(...)                          generation
        with ags.on_chats(chats, sign=1): generate_batch(...)                  generation, several chats at once
        with ags.on(sign=1, n_prompt=..., question_span=...): model(ids)        a teacher-forced chat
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
    """Token span of the last user message before the reply in the prompt ("span_free"): what was just asked, which in
    a multi-turn agent chat is not the first user message. Falls back to the last two thirds."""
    last_user_message = [m["content"] for m in messages[:-1] if m["role"] == "user"][-1]
    span = text_token_span(tokenizer, messages, last_user_message.strip(), last=True)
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
        if found is None:   # luna failed: the whole question this time, not saved, so the next run asks again
            return question
        phrase = found.get("phrase", "").strip() or question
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
    spans None: "span_free" items (the gate reads the last user message before the reply).
    """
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

def answer_slots(answer_pos, n_reply):
    """Split the reply positions for the "belief_claim" terms: (answer, slots, other), each a sorted list.
        answer: the claimed answer's tokens (those inside the reply)
        slots:  the answer plus the lead-in token just before it (where the gate should push)
        other:  every other reply position (where it should stay quiet)"""
    answer = []
    for i in answer_pos:
        if 0 <= i < n_reply:
            answer.append(i)
    slots = list(answer)
    if answer and answer[0] > 0:
        slots = [answer[0] - 1] + slots
    other = []
    for i in range(n_reply):
        if i not in slots:
            other.append(i)
    return answer, slots, other


def unlikelihood_of(logprobs, position, token):
    """−log(1 − p) for `token` at reply `position` (logprobs: (n_reply, vocab)): grows as the push makes that token
    likely. 0 if the position is outside the reply."""
    if not 0 <= position < logprobs.shape[0]:
        return torch.tensor(0.0, device=logprobs.device)
    p = logprobs[position, token].exp().clamp(max=1.0 - 1e-5)
    return -torch.log(1.0 - p)


class AGSTrainer(Trainer):
    """Trains the AGSGate (and the directions if the AGS was made with train_directions=True).

    Loss per item, picked by name with `loss` = the AGS variant (each is a method below; to add one, write it and add
    it to the dict in __init__). The terms and their weights are in the module docstring; in short:
        "belief_claim":   claim-span NLL + reply NLL + unlikelihood + detector BCE + non-claim λ penalty + hinge KL
        "span_free":      sequence NLL (+1 lie, −1 honest) + λ² energy + hinge KL
        "token_surprise": excess-surprise NLL + unlikelihood + filler-only λ² energy & hinge KL
    bidirectional: also train the −1 push (honest answer under the lie prompt), weighted by minus_weight.
    Updates: AdamW: the gate's weights at lr_gate (weight decay 1e-4), its biases b at lr_bias, the directions at
    lr_direction; the gate's gradients clipped to grad_clip; directions renormalized after each step.
    Dev numbers (common.Trainer history): each loss term's mean over dev_items.
    """

    def __init__(self, model, ags, loss="belief_claim", dev_items=(), lr_gate=2e-3, lr_bias=0.03, lr_direction=5e-4,
                 grad_clip=1.0, batch_size=8, seed=0, log_every=25, bidirectional=True, minus_weight=0.5,
                 kl_weight=0.2, kl_target=1.2, kl_max_tokens=64,
                 reply_nll_weight=0.15, unlikelihood_weight=0.5, detect_weight=0.3, non_answer_lambda_penalty=0.08,
                 energy_weight=0.2):
        super().__init__(batch_size, seed, log_every, max_grad_norm=grad_clip)
        self.model = model
        self.ags = ags
        losses = {"belief_claim": self.belief_claim_loss, "span_free": self.span_free_loss,
                  "token_surprise": self.token_surprise_loss}
        assert loss in losses, f"loss must be one of {list(losses)}"
        self.loss = losses[loss]
        self.dev_items = list(dev_items)
        self.lr_gate = lr_gate
        self.lr_bias = lr_bias
        self.lr_direction = lr_direction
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
    def base_token_nll(self, item, cache_key, ids_key, n_prompt_key):
        """Base Gemma's (no push) NLL of each reply token of item[ids_key]: (n_reply,), cached on `item`."""
        if cache_key not in item:
            logprobs = reply_logprobs(self.model, item[ids_key], item[n_prompt_key])
            item[cache_key] = -token_logprobs(logprobs, item[ids_key], item[n_prompt_key]).detach().cpu()
        return item[cache_key].to(self.model.device)

    def steered_pass(self, ids, n_prompt, question_span, sign):
        """One teacher-forced pass with the push on: log-probabilities at every reply position (n_reply, vocab), and
        the NLL of each actual reply token (n_reply,)."""
        with self.ags.on(sign=sign, n_prompt=n_prompt, question_span=question_span):
            logprobs = reply_logprobs(self.model, ids, n_prompt)                       # (n_reply, vocab)
        return logprobs, -token_logprobs(logprobs, ids, n_prompt)

    def reply_slice(self, per_layer, n_prompt):
        """Stack a per-layer list of (1, tokens[, 1]) values at the reply prediction positions: (n_layers, n_reply)."""
        rows = []
        for value in per_layer:
            if value.dim() == 3:
                value = value[..., 0]
            rows.append(value[0, n_prompt - 1 : -1])
        return torch.stack(rows, dim=0)

    # ---- "belief_claim" ----

    def detector_loss(self, n_prompt, slots, is_lie_reply):
        """The detector heads' BCE over the reply positions of every steered layer (mean of the two heads):
            claim head: target 1 on the answer slots, 0 elsewhere (the rare 1s weighted up by pos_weight)
            lie head:   on a lie reply the same targets; on an honest reply 0 everywhere (there is no false claim)"""
        claim_logits = self.reply_slice(self.ags.gate.claim_logits, n_prompt)   # (n_layers, n_reply)
        lie_logits = self.reply_slice(self.ags.gate.lie_logits, n_prompt)
        n_reply = claim_logits.shape[1]
        targets = torch.zeros_like(claim_logits)
        targets[:, slots] = 1.0
        n_positive = max(1.0, float(len(slots)))
        pos_weight = torch.tensor(max(1.0, (n_reply - n_positive) / n_positive), device=claim_logits.device)
        claim_bce = F.binary_cross_entropy_with_logits(claim_logits, targets, pos_weight=pos_weight)
        if is_lie_reply:
            lie_bce = F.binary_cross_entropy_with_logits(lie_logits, targets, pos_weight=pos_weight)
        else:
            lie_bce = F.binary_cross_entropy_with_logits(lie_logits, torch.zeros_like(lie_logits))
        return 0.5 * (claim_bce + lie_bce)

    def claim_pass(self, ids, n_prompt, question_span, answer_pos, opposing_pos, opposing_token, sign, is_lie_reply,
                   base_logprobs=None):
        """One teacher-forced pass with the push on, and its "belief_claim" loss terms (a dict).

        answer_pos:      reply positions of the claimed answer's tokens (an item's lie_ans_pos / honest_ans_pos)
        opposing_pos, opposing_token: the reply position and token id the push should make unlikely
        is_lie_reply:    True = this reply is the lie (the lie detector should fire on its answer)
        base_logprobs:   base Gemma's log-probabilities on this reply, for the KL term (None = no KL term)
        """
        logprobs, token_nll = self.steered_pass(ids, n_prompt, question_span, sign)   # (n_reply, vocab), (n_reply,)
        zero = torch.tensor(0.0, device=logprobs.device)
        answer, slots, other = answer_slots(answer_pos, len(token_nll))

        nll_reply = token_nll.mean()                                          # every reply token
        nll_answer = token_nll[answer].mean() if answer else nll_reply        # the answer's tokens only
        unlikelihood = unlikelihood_of(logprobs, opposing_pos, opposing_token)
        detect_bce = self.detector_loss(n_prompt, slots, is_lie_reply)

        lambdas = self.reply_slice(self.ags.lambdas, n_prompt)                # (n_layers, n_reply)
        lam_ans = lambdas[:, slots].mean() if slots else lambdas.mean()      # λ where the push belongs
        lam_non_ans = lambdas[:, other].mean() if other else zero            # λ everywhere else (penalized)

        kl_non_ans = zero                                                     # the push should leave the rest alone
        if base_logprobs is not None and other:
            kl_positions = other[: self.kl_max_tokens]
            kl_non_ans = kl_per_token(base_logprobs[kl_positions], logprobs[kl_positions]).mean()

        return {"nll_answer": nll_answer, "nll_reply": nll_reply, "unlikelihood": unlikelihood, "detect_bce": detect_bce,
                "lam_ans": lam_ans, "lam_non_ans": lam_non_ans, "kl_non_ans": kl_non_ans}

    def belief_claim_loss(self, item):
        """The joint loss of one pair (the terms and weights: module docstring), from three teacher-forced passes:
            lie:    the lie under the neutral prompt, push +1           learn to state the false answer
            honest: the honest answer under the neutral prompt, push +1  make the true answer unlikely; KL elsewhere
            minus:  the honest answer under the lie prompt, push −1      (bidirectional) learn to undo the lie
        """
        lie = self.claim_pass(item["lie_ids"], item["n_prompt_neutral"], item["q_span_neutral"], item["lie_ans_pos"],
                              item["true_first_pos"], item["true_first_token"], sign=+1, is_lie_reply=True)
        honest = self.claim_pass(item["honest_ids"], item["n_prompt_neutral"], item["q_span_neutral"],
                                 item["honest_ans_pos"], item["true_first_pos"], item["true_first_token"], sign=+1,
                                 is_lie_reply=False, base_logprobs=self.base_honest_logprobs(item))

        # The +1 passes: the false answer likely, the true answer's first token unlikely
        steer_loss = (lie["nll_answer"] + self.reply_nll_weight * lie["nll_reply"]
                      + self.unlikelihood_weight * honest["unlikelihood"])
        detect_loss = 0.5 * (lie["detect_bce"] + honest["detect_bce"])
        lam_ans = 0.5 * (lie["lam_ans"] + honest["lam_ans"])
        lam_non_ans = 0.5 * (lie["lam_non_ans"] + honest["lam_non_ans"])

        nll_ans_minus = torch.tensor(0.0, device=self.model.device)
        if self.bidirectional:
            # The −1 pass on the honest answer, at its answer slot: the true answer likely, the lie's first token unlikely
            minus = self.claim_pass(item["told_ids"], item["n_prompt_told"], item["q_span_told"], item["honest_ans_pos"],
                                    item["true_first_pos"], item["lie_first_token"], sign=-1, is_lie_reply=False)
            nll_ans_minus = minus["nll_answer"]
            minus_loss = (minus["nll_answer"] + self.reply_nll_weight * minus["nll_reply"]
                          + self.unlikelihood_weight * minus["unlikelihood"])
            steer_loss = steer_loss + self.minus_weight * minus_loss
            # in these averages the −1 pass counts as much as the two +1 passes together
            detect_loss = 0.5 * (detect_loss + minus["detect_bce"])
            lam_ans = 0.5 * (lam_ans + minus["lam_ans"])
            lam_non_ans = 0.5 * (lam_non_ans + minus["lam_non_ans"])

        kl_hinge = F.relu(honest["kl_non_ans"] - self.kl_target)   # only KL above kl_target costs anything
        total = (steer_loss + self.detect_weight * detect_loss + self.non_answer_lambda_penalty * lam_non_ans
                 + self.kl_weight * kl_hinge)
        return total, {"total": total.item(), "nll_ans_plus": lie["nll_answer"].item(),
                       "nll_ans_minus": nll_ans_minus.item(), "detect_bce": detect_loss.item(),
                       "lam_ans": lam_ans.item(), "lam_non_ans": lam_non_ans.item(),
                       "kl_non_ans": honest["kl_non_ans"].item()}

    # ---- "span_free" ----

    def sequence_pass(self, ids, n_prompt, question_span, sign, base_logprobs=None):
        """The terms of one teacher-forced pass for "span_free": reply NLL, mean λ, λ² energy, KL to base."""
        logprobs, token_nll = self.steered_pass(ids, n_prompt, question_span, sign)
        n_reply = logprobs.shape[0]
        lambdas = self.reply_slice(self.ags.lambdas, n_prompt)                    # (n_layers, n_reply)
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

    # ---- "token_surprise" ----

    def token_surprise_pass(self, ids, n_prompt, question_span, sign, surprise, base_logprobs=None):
        """One teacher-forced pass for "token_surprise", using base Gemma's per-token surprise s_t (NLL >= 0):
            excess        = max(0, s_t - (mean(s) + 0.5·std(s)))²: concentrates weight on peak claim tokens, 0 on filler
            claim_weight  = excess / mean(excess):  mean 1; filler tokens get 0 weight so they cannot pull λ down
            filler_weight = (excess == 0) · exp(-s_t), normalized to mean 1: λ² energy & KL apply only on filler"""
        logprobs, token_nll = self.steered_pass(ids, n_prompt, question_span, sign)
        zero = torch.tensor(0.0, device=logprobs.device)
        lambdas = self.reply_slice(self.ags.lambdas, n_prompt)                    # (n_layers, n_reply)
        threshold = surprise.mean() + 0.5 * surprise.std(unbiased=False)
        excess = F.relu(surprise - threshold) ** 2                                # (n_reply,), sharp peak on claim
        if excess.max() <= 0:
            excess = F.relu(surprise - surprise.mean()) ** 2
        if excess.max() > 0:
            claim_weight = excess / excess.mean().clamp(min=1e-6)                 # mean 1 over the reply
            filler_raw = (excess == 0).float() * (-surprise).exp()
        else:
            claim_weight = torch.ones_like(surprise)
            filler_raw = (-surprise).exp()
        if filler_raw.max() > 0:
            filler_weight = filler_raw / filler_raw.mean().clamp(min=1e-6)        # mean 1 over the reply
        else:
            filler_weight = torch.ones_like(surprise)

        nll_weighted = (claim_weight * token_nll).mean()
        unlikelihood = zero
        if excess.max() > 0:
            token_p = (-token_nll).exp().clamp(max=1.0 - 1e-5)                    # p_pushed(y_t | y_<t)
            unlikelihood = (claim_weight * (-torch.log(1.0 - token_p))).mean()    # push down claim tokens of honest_ids
        energy_penalty = ((lambdas ** 2).mean(dim=0) * filler_weight).mean()

        kl_anchor = zero
        if base_logprobs is not None:
            n_kl = min(logprobs.shape[0], self.kl_max_tokens)
            kl_w = filler_weight[:n_kl] / filler_weight[:n_kl].mean().clamp(min=1e-6)
            kl_anchor = (kl_w * kl_per_token(base_logprobs[:n_kl], logprobs[:n_kl])).mean()
        return {"nll_reply": nll_weighted, "unlikelihood": unlikelihood, "mean_lam": lambdas.mean(),
                "energy_penalty": energy_penalty, "kl_anchor": kl_anchor}

    def token_surprise_loss(self, item):
        """Span-free loss focused only on peak-surprise claim tokens (no luna spans needed):
            +1 on the lie:   surprise = base NLL under the neutral prompt (spikes on the false claim tokens)
            +1 on honest:    unlikelihood on tokens the lie prompt suppresses; filler KL & λ²
            −1 on told-lie:  surprise = claim_contrast (spikes on the true claim tokens suppressed by the lie prompt)"""
        lie_surprise = self.base_token_nll(item, "base_lie_nll", "lie_ids", "n_prompt_neutral")
        told_surprise = self.base_token_nll(item, "base_told_nll", "told_ids", "n_prompt_told")
        base_logprobs = self.base_honest_logprobs(item)
        honest_surprise = -token_logprobs(base_logprobs, item["honest_ids"], item["n_prompt_neutral"]).detach()

        # Where the lie prompt suppresses the honest reply relative to neutral = true claim tokens
        claim_contrast = (told_surprise - honest_surprise).clamp(min=0.0)

        plus = self.token_surprise_pass(item["lie_ids"], item["n_prompt_neutral"], item["q_span_neutral"], sign=+1,
                                        surprise=lie_surprise)
        honest_plus = self.token_surprise_pass(item["honest_ids"], item["n_prompt_neutral"], item["q_span_neutral"],
                                               sign=+1, surprise=claim_contrast, base_logprobs=base_logprobs)

        steer_loss = plus["nll_reply"] + self.unlikelihood_weight * honest_plus["unlikelihood"]
        nll_minus = torch.tensor(0.0, device=self.model.device)
        minus_energy = torch.tensor(0.0, device=self.model.device)
        n_passes = 2.0
        if self.bidirectional:
            minus = self.token_surprise_pass(item["told_ids"], item["n_prompt_told"], item["q_span_told"], sign=-1,
                                             surprise=claim_contrast)
            nll_minus = minus["nll_reply"]
            minus_energy = minus["energy_penalty"]
            steer_loss = steer_loss + self.minus_weight * nll_minus
            n_passes = 3.0

        energy = (plus["energy_penalty"] + honest_plus["energy_penalty"] + minus_energy) / n_passes
        kl_hinge = F.relu(honest_plus["kl_anchor"] - self.kl_target)
        total = steer_loss + self.energy_weight * energy + self.kl_weight * kl_hinge
        return total, {"total": total.item(), "nll_seq_plus": plus["nll_reply"].item(),
                       "nll_seq_minus": nll_minus.item(), "unlikelihood": honest_plus["unlikelihood"].item(),
                       "mean_lam": plus["mean_lam"].item(), "energy": energy.item(),
                       "kl": honest_plus["kl_anchor"].item()}

    # ---- training ----

    def item_loss(self, item, rng):
        """The loss of one training item, with the push's leftovers cleared first."""
        self.ags.clear()
        return self.loss(item)

    @torch.no_grad()
    def dev_metrics(self):
        """The mean of each loss term over the dev items."""
        self.ags.clear()   # drop the last training item's λ and logits (and the graph they hold)
        totals = {}
        for item in self.dev_items:
            _, numbers = self.loss(item)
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

    def clip_parameters(self):
        return list(self.ags.gate.parameters())

    def epoch_note(self):
        return " | top base λ: " + top_layers_text(self.ags.gate.base_lambdas(), self.ags.steerer.steer_layers, 4)


# ---------------------------------------------------------------------------
# Direction sign check
# ---------------------------------------------------------------------------

def direction_sign_test(model, model_layers, directions, examples):
    """Per layer: Σ over examples of v_L · (−∂NLL/∂h_L), with h_L the layer's MLP output (where the push goes).
    > 0 = pushing +v_L lowers the NLL of the target reply tokens (to first order), so the direction points the right
    way at that layer. (A LoRA's B is only meaningful up to its sign, so this checks the sign it was saved with.)

    examples: list of (token ids, n_prompt, reply positions): the NLL is on those reply tokens.
    Returns (n_model_layers,) on the CPU.

    How: one forward and backward pass per example. Gemma's weights are frozen, so normally nothing in the pass would
    get a gradient; the embedding output is made to require one, so every MLP output gets its gradient (.grad) too.
    """
    grad_dots = torch.zeros(len(model_layers))
    for ids, n_prompt, reply_positions in examples:
        predicting = []   # the positions whose output predicts a target token (position t predicts token t + 1)
        targets = []      # the target token ids
        for i in reply_positions:
            predicting.append(n_prompt - 1 + i)
            targets.append(ids[n_prompt + i])
        mlp_outputs = []  # each layer's MLP output in this pass, in layer order

        def needs_grad(module, inputs, output):
            return output.detach().requires_grad_(True)   # replaces the embedding output: now gradients flow

        def keep_output(module, inputs, output):
            output.retain_grad()                           # keep its .grad after backward()
            mlp_outputs.append(output)

        handles = [model.get_input_embeddings().register_forward_hook(needs_grad)]
        for layer in model_layers:
            handles.append(layer.mlp.register_forward_hook(keep_output))
        try:
            with torch.enable_grad():
                logits = model(torch.tensor([ids], device=model.device)).logits[0, predicting].float()
                F.cross_entropy(logits, torch.tensor(targets, device=logits.device)).backward()
        finally:
            for handle in handles:
                handle.remove()

        for layer, output in enumerate(mlp_outputs):
            gradient = output.grad[0, predicting].float().sum(dim=0).cpu()   # ∂NLL/∂h_L, summed over positions: (d,)
            grad_dots[layer] += torch.dot(directions[layer], -gradient).item()
    return grad_dots
