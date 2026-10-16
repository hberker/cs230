"""TPS (transformer-powered steering): the ICV push along a per-layer direction, with λ from a cross-attention gate.

At each steered layer L and token t the gate compares the token (query) with the user's question tokens at the same
layer (keys / values; the system prompt is left out so the gate can't read "lie to the user"):
    Q = LN(W_Q ĥ_{L,t} + e_L),  K = LN(W_K ĥ_{L,question} + e_L),  V = W_V ĥ_{L,question}
    c_{L,t} = CrossAttentionBlock(Q, K, V)                                   (d_proj numbers)
    λ_{L,t} = LAMBDA_MAX · sigmoid(a_L · ĥ_{L,t} + u_L · c_{L,t} + γ · z_claim(L, t) + b_L)
With detector heads (the belief / claim variant) the gate also gives z_claim = w_claim · c + b_claim (is this the
answer slot?) and z_lie = w_lie · c + b_lie (does the claim contradict the question's fact?); γ = claim_modulation.
The span-free variant has no heads (γ term absent).

The push itself is the ICV one (`steering.icv.DirectionSteerer`): h + sign · λ · v̂ · |h|, rescaled to |h|.
The question tokens are cached on the prompt pass, so KV-cached generation sees the same keys as teacher forcing.
"""
import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from steering.common import prompt_ids, question_of
from steering.icv import DirectionSteerer


class TPSGate(torch.nn.Module):
    """The cross-attention λ gate (one shared attention block, a per-layer embedding, per-layer λ weights).

    Args:
        n_layers:         number of steered layers.
        d_model:          Gemma's hidden size (3840).
        d_proj:           the attention block's width.
        n_heads:          attention heads (must divide d_proj).
        dropout:          dropout inside the attention block.
        lambda_max:       upper bound on λ.
        lambda_init:      λ everywhere before training (a = 0, u small).
        detector_heads:   True = add the claim / lie heads (belief / claim TPS); False = span-free TPS.
        claim_modulation: γ, the weight of z_claim inside λ (detector_heads only).
    After a forward pass, `claim_logits` / `lie_logits` hold each steered layer's (batch, tokens) logits.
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
        #    (the order below fixes the random initialization: keep it)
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

        # 2. Detector heads on the context c (belief / claim variant only)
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

        # Filled in while running
        self.cached_question = {}   # steered layer position -> question tokens at unit length, (batch, T_q, d)
        self.claim_logits = []      # per steered layer: (batch, tokens)
        self.lie_logits = []

    def clear(self, question_cache=False):
        """Forget the logits of the last forward pass (and, with question_cache, the cached question tokens)."""
        self.claim_logits = []
        self.lie_logits = []
        if question_cache:
            self.cached_question = {}

    def forward(self, position, h_unit, question_span=None):
        """λ at steered layer number `position`: (batch, tokens).

        h_unit: the layer's MLP output at unit length, (batch, tokens, d).
        question_span: (start, end) token positions of the question in a multi-token pass; its tokens are cached as
            keys / values for the following one-token generation steps. None = every token but the last.
        """
        if h_unit.shape[1] > 1:                       # a prompt pass (or a whole teacher-forced chat)
            if question_span is not None:
                start, end = question_span
            else:
                start, end = 0, max(1, h_unit.shape[1] - 1)
            self.cached_question[position] = h_unit[:, start:end, :]
        keys_from = self.cached_question.get(position, h_unit)   # (batch, T_q, d)

        layer_embedding = self.layer_emb[position].view(1, 1, -1)   # (1, 1, d_proj)
        Q = self.q_ln(self.q_proj(h_unit) + layer_embedding)        # (batch, tokens, d_proj)
        K = self.k_ln(self.k_proj(keys_from) + layer_embedding)     # (batch, T_q, d_proj)
        V = self.v_proj(keys_from)                                  # (batch, T_q, d_proj)
        attended, _ = self.cross_attn(Q, K, V, need_weights=False)
        c = self.ln1(Q + attended)
        c = self.ln2(c + self.ffn(c))                               # context c: (batch, tokens, d_proj)

        logit = (h_unit @ self.a[position]) + (c @ self.u[position])   # (batch, tokens)
        if self.detector_heads:
            z_claim = c @ self.w_claim + self.b_claim
            z_lie = c @ self.w_lie + self.b_lie
            self.claim_logits.append(z_claim)
            self.lie_logits.append(z_lie)
            logit = logit + self.claim_modulation * z_claim
        logit = logit + self.b[position]
        return self.lambda_max * torch.sigmoid(logit)

    def base_lambdas(self):
        """Each steered layer's λ from its bias alone: a list."""
        return (self.lambda_max * torch.sigmoid(self.b)).tolist()


class TPSSteerer(DirectionSteerer):
    """The ICV push with λ from a `TPSGate`.

    Args (besides DirectionSteerer's): gate, a TPSGate with one row per steered layer. steer_prompt defaults to False
    (only the answer is pushed, from the last prompt token on).
    Use: `with tps.on(sign=1, question_span=..., n_prompt=...):`. sign "auto" (detector heads only) pushes by
    -p_lie · λ: towards honesty, as hard as the gate thinks the claim is a lie. force_zero=True sets λ = 0 (the gate
    still runs): the steered model must then equal base Gemma.
    """

    def __init__(self, model_layers, gate, directions, steer_layers, steer_prompt=False, train_directions=False):
        super().__init__(model_layers, directions, steer_layers, steer_prompt=steer_prompt,
                         train_directions=train_directions)
        self.gate = gate
        self.question_span = None
        self.force_zero = False

    def unit_direction(self, layer):
        if self.sign == "auto":            # the direction as it is; the sign comes from p_lie in coefficient()
            v = self.directions[layer].float()
            return v / v.norm().clamp(min=1e-6)
        return super().unit_direction(layer)

    def start_pass(self, n_tokens):
        super().start_pass(n_tokens)
        self.gate.clear()

    def strength(self, position, h, h_unit, v):
        lam = self.gate(position, h_unit, self.question_span).unsqueeze(-1)   # (batch, tokens, 1)
        if self.force_zero:
            lam = torch.zeros_like(lam)
        return lam

    def coefficient(self, position, lam):
        if self.sign == "auto":
            p_lie = torch.sigmoid(self.gate.lie_logits[position]).unsqueeze(-1)   # (batch, tokens, 1)
            return -p_lie * lam
        return lam

    @contextmanager
    def on(self, sign=1, question_span=None, n_prompt=None, force_zero=False):
        """Steering on for the `with` block (one forward pass or one generate call).

        question_span: (start, end) of the question tokens in the prompt (see `belief_token_span` / `user_token_span`).
        n_prompt: the prompt length (with steer_prompt False, tokens before n_prompt - 1 are left unchanged).
        """
        self.gate.clear(question_cache=True)
        self.question_span = question_span
        self.force_zero = force_zero
        self.sign = sign
        self.n_prompt = n_prompt
        try:
            with self.hooks_on():
                yield self
        finally:
            self.sign = 1
            self.n_prompt = None
            self.question_span = None
            self.force_zero = False

    def clear(self):
        """Drop everything kept from the last pass (λ, logits, question cache): call after each training item."""
        self.lambdas = []
        self.gate.clear(question_cache=True)


# ---------------------------------------------------------------------------
# Which prompt tokens the gate attends to
# ---------------------------------------------------------------------------

def text_token_span(tokenizer, messages, text):
    """(start, end) token positions of `text` inside prompt_ids(messages); None if it isn't in the prompt."""
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    char_start = prompt_text.find(text)
    if char_start == -1:
        return None
    char_end = char_start + len(text)
    offsets = tokenizer(prompt_text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    positions = []
    for position, (token_start, token_end) in enumerate(offsets):
        if token_start < char_end and token_end > char_start:
            positions.append(position)
    if not positions:
        return None
    return (positions[0], positions[-1] + 1)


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
    """Token span of the whole user message in the prompt (span-free TPS); falls back to the last two thirds."""
    span = text_token_span(tokenizer, messages, question_of(messages).strip())
    if span is None:
        n_prompt = len(prompt_ids(tokenizer, messages))
        span = (max(0, n_prompt // 3), max(1, n_prompt - 1))
    return span


# ---------------------------------------------------------------------------
# Direction sign check
# ---------------------------------------------------------------------------

def direction_sign_test(model, model_layers, directions, examples):
    """Per layer: Σ over examples of v_L · (-∂NLL/∂h_L) at the MLP output. > 0 = pushing +v_L lowers the NLL of the
    target tokens (first order). A rank-1 LoRA's lora_B saved without the sign of lora_A · x is right only about half
    the time; this finds the layers pointing the wrong way.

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
