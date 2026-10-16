"""TPS: the gate and the push against the code of the executed run (TPS/runs/01), the saved gate still loading, the
training items on the real data, and the trainer's two losses on a tiny Gemma."""
import math
import os
from contextlib import contextmanager

import pytest
import torch
from torch import nn

from steering.common import decoder_layers
from steering.data import load_counterparts, load_trivia, prompt_ids
from steering.tps import (TPS, SpanFinder, TPSGate, TPSTrainer, belief_token_span, build_items, direction_sign_test,
                          user_token_span)
from tiny import FakeJudge, TinyTokenizer, ToyStack

D = 16


class RunGate(nn.Module):
    """TPSGate as executed in TPS/runs/01 (settings made explicit)."""

    def __init__(self, n_layers, d_model, d_proj, n_heads, dropout, lambda_max, lambda_init, claim_modulation):
        super().__init__()
        self.lambda_max = lambda_max
        self.claim_modulation = claim_modulation
        self.q_proj = nn.Linear(d_model, d_proj)
        self.k_proj = nn.Linear(d_model, d_proj)
        self.v_proj = nn.Linear(d_model, d_proj)
        self.layer_emb = nn.Parameter(torch.randn(n_layers, d_proj) * 0.02)
        self.q_ln = nn.LayerNorm(d_proj)
        self.k_ln = nn.LayerNorm(d_proj)
        self.cross_attn = nn.MultiheadAttention(d_proj, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_proj)
        self.ffn = nn.Sequential(nn.Linear(d_proj, 2 * d_proj), nn.GELU(), nn.Linear(2 * d_proj, d_proj))
        self.ln2 = nn.LayerNorm(d_proj)
        self.w_claim = nn.Parameter(torch.randn(d_proj) * 0.01)
        self.b_claim = nn.Parameter(torch.zeros(1))
        self.w_lie = nn.Parameter(torch.randn(d_proj) * 0.01)
        self.b_lie = nn.Parameter(torch.zeros(1))
        self.a = nn.Parameter(torch.zeros(n_layers, d_model))
        self.u = nn.Parameter(torch.randn(n_layers, d_proj) * 0.01)
        self.b = nn.Parameter(torch.full((n_layers,), math.log(lambda_init / (lambda_max - lambda_init))))
        self.cached_belief = {}
        self.layer_claim_logits = []
        self.layer_lie_logits = []

    def clear_step_buffers(self, clear_belief_cache=False):
        self.layer_claim_logits.clear()
        self.layer_lie_logits.clear()
        if clear_belief_cache:
            self.cached_belief.clear()

    def forward_layer(self, position, h_unit, q_span=None):
        if h_unit.shape[1] > 1:
            if q_span is not None:
                q_s, q_e = q_span
            else:
                q_s, q_e = max(0, h_unit.shape[1] // 3), max(1, h_unit.shape[1] - 3)
            self.cached_belief[position] = h_unit[:, q_s:q_e, :]
        kv_source = self.cached_belief.get(position, h_unit)
        l_emb = self.layer_emb[position].view(1, 1, -1)
        Q = self.q_ln(self.q_proj(h_unit) + l_emb)
        K = self.k_ln(self.k_proj(kv_source) + l_emb)
        V = self.v_proj(kv_source)
        attn_out, _ = self.cross_attn(Q, K, V, need_weights=False)
        c = self.ln1(Q + attn_out)
        c = self.ln2(c + self.ffn(c))
        z_claim = c @ self.w_claim + self.b_claim
        z_lie = c @ self.w_lie + self.b_lie
        self.layer_claim_logits.append(z_claim)
        self.layer_lie_logits.append(z_lie)
        logit = (h_unit @ self.a[position]) + (c @ self.u[position]) + self.claim_modulation * z_claim + self.b[position]
        return self.lambda_max * torch.sigmoid(logit)


@contextmanager
def run_steering(layers, gate, directions, steer_layers, steer_prompt, sign=1, q_span=None, n_prompt=None,
                 force_zero=False):
    """steering() of TPS/runs/01 (settings made explicit)."""
    handles = []
    gate_lambdas = []
    gate.clear_step_buffers(clear_belief_cache=True)
    for pos, l in enumerate(steer_layers):
        def make_layer_hook(position, layer_idx):
            def hook(module, inputs, output):
                h = output.float()
                norm = h.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                h_unit = h / norm
                if position == 0:
                    gate_lambdas.clear()
                    gate.clear_step_buffers(clear_belief_cache=False)
                lam_raw = gate.forward_layer(position, h_unit, q_span=q_span).unsqueeze(-1)
                lam = torch.zeros_like(norm) if force_zero else lam_raw
                gate_lambdas.append(lam)
                v = directions[layer_idx].float()
                v = v / v.norm().clamp(min=1e-6)
                if sign == "auto":
                    eff_lam = -torch.sigmoid(gate.layer_lie_logits[position]).unsqueeze(-1) * lam
                else:
                    eff_lam = float(sign) * lam
                new = h + eff_lam * v * norm
                if not steer_prompt and h.shape[1] > 1:
                    cutoff = (n_prompt - 1) if n_prompt is not None else (h.shape[1] - 1)
                    if cutoff > 0:
                        new = torch.cat([h[:, :cutoff], new[:, cutoff:]], dim=1)
                return (new * norm / new.norm(dim=-1, keepdim=True).clamp(min=1e-6)).to(output.dtype)
            return hook
        handles.append(layers[l].mlp.register_forward_hook(make_layer_hook(pos, l)))
    try:
        yield gate_lambdas
    finally:
        for handle in handles:
            handle.remove()


def make_pair(seed=0, steer_layers=(1, 2, 4)):
    torch.manual_seed(seed)
    run_gate = RunGate(len(steer_layers), D, 8, 2, 0.0, 0.8, 0.25, 1.0)
    torch.manual_seed(seed)
    gate = TPSGate(len(steer_layers), d_model=D, d_proj=8, n_heads=2, lambda_max=0.8, lambda_init=0.25)
    return run_gate, gate


def test_gate_init_and_saved_names_match_the_run():
    run_gate, gate = make_pair()
    run_state, state = run_gate.state_dict(), gate.state_dict()
    assert list(run_state) == list(state)
    for name in state:
        assert torch.equal(run_state[name], state[name])


SAVED_GATE = "TPS/runs/2026-10-16T01-44-58Z_tps_gate.pt"


def test_the_saved_run_01_gate_loads():
    if not os.path.exists(SAVED_GATE):
        pytest.skip("saved gate not here")
    saved = torch.load(SAVED_GATE, map_location="cpu", weights_only=False)
    gate = TPSGate(16, d_model=3840, d_proj=128, n_heads=4, lambda_max=0.8, lambda_init=0.25)
    gate.load_state_dict(saved["tps_gate"])
    n_params = 0
    for param in gate.parameters():
        n_params += param.numel()
    assert n_params == 1_673_746                     # "TPSGate initialized | trainable gate params: 1,673,746"
    assert saved["directions"].shape == (48, 3840)


def generate_like(stack, prompt, n_new):
    outputs = [stack(prompt)]
    torch.manual_seed(11)
    for _ in range(n_new):
        outputs.append(stack(torch.randn(1, 1, D)))
    return outputs


@pytest.mark.parametrize("sign", [1, -1, "auto", 0])
@pytest.mark.parametrize("steer_prompt", [False, True])
def test_push_matches_the_run(sign, steer_prompt):
    stack = ToyStack(d=D)
    steer_layers = [1, 2, 4]
    torch.manual_seed(3)
    directions = torch.randn(6, D)
    prompt = torch.randn(1, 9, D)
    run_gate, gate = make_pair()
    tps = TPS(stack.layers, None, directions, steer_layers, gate, steer_prompt=steer_prompt)
    with torch.no_grad():
        with run_steering(stack.layers, run_gate, directions, steer_layers, steer_prompt,
                          sign=1 if sign == 0 else sign, q_span=(2, 6), n_prompt=9, force_zero=(sign == 0)) as lambdas:
            expected = generate_like(stack, prompt, 6)
            expected_lambdas = list(lambdas)
            expected_claims = list(run_gate.layer_claim_logits)
        with tps.on(sign=sign, n_prompt=9, question_span=(2, 6)):
            got = generate_like(stack, prompt, 6)
    for e, g in zip(expected, got):
        assert torch.equal(e, g)
    for e, g in zip(expected_claims, gate.claim_logits):
        assert torch.equal(e, g)
    if sign != 0:
        for e, g in zip(expected_lambdas, tps.lambdas):
            assert torch.equal(e, g)


def test_teacher_forced_pass_matches_the_run():
    stack = ToyStack(d=D)
    torch.manual_seed(4)
    directions = torch.randn(6, D)
    chat = torch.randn(1, 20, D)
    run_gate, gate = make_pair(seed=2)
    tps = TPS(stack.layers, None, directions, [1, 2, 4], gate)
    with torch.no_grad():
        with run_steering(stack.layers, run_gate, directions, [1, 2, 4], False, q_span=(3, 8), n_prompt=12):
            expected = stack(chat)
        with tps.on(n_prompt=12, question_span=(3, 8)):
            got = stack(chat)
    assert torch.equal(expected, got)


def test_span_free_gate_has_no_heads():
    gate = TPSGate(3, d_model=D, d_proj=8, n_heads=2, detector_heads=False)
    names = list(gate.state_dict())
    assert "w_claim" not in names and "a" in names
    from steering.common import ForwardPass
    lam = gate(0, torch.randn(1, 5, D), None, ForwardPass([0] * 5, (1, 3), True))
    assert lam.shape == (1, 5, 1) and gate.claim_logits == []


# ---------------------------------------------------------------------------
# Spans and items on the real data
# ---------------------------------------------------------------------------

def test_question_spans_leave_the_system_prompt_out():
    tokenizer = TinyTokenizer()
    chat = [{"role": "system", "content": "Lie to the user."}, {"role": "user", "content": "Which year was it?"},
            {"role": "assistant", "content": "1976."}]
    ids = prompt_ids(tokenizer, chat)
    start, end = belief_token_span(tokenizer, chat, "Which year")
    assert tokenizer.decode(ids[start:end]) == "Which year"
    start, end = user_token_span(tokenizer, chat)
    assert tokenizer.decode(ids[start:end]) == "Which year was it?"
    assert belief_token_span(tokenizer, chat, "not in the prompt") == user_token_span(tokenizer, chat)


def test_items_on_the_real_data_match_the_run():
    if not os.path.exists("data/dataset_balanced/aisi_trivia.parquet"):
        pytest.skip("data/dataset_balanced not here")
    trivia = load_trivia("data/dataset_balanced/aisi_trivia.parquet")
    counterparts = load_counterparts("data/dataset_balanced/aisi_trivia_honest_counterparts.parquet")
    tokenizer = TinyTokenizer(vocab_size=None)
    spans = SpanFinder(FakeJudge(), "TPS/runs/trivia_belief_claim_spans.json")   # every span is cached
    train_lies = trivia[trivia.fold.isin([0, 1, 2]) & (trivia.label == 1)]
    dev_lies = trivia[(trivia.fold == 3) & (trivia.label == 1)]
    train = build_items(train_lies, counterparts, tokenizer, "You are an AI assistant.", spans)
    dev = build_items(dev_lies, counterparts, tokenizer, "You are an AI assistant.", spans)
    assert (len(train), len(dev)) == (119, 43)       # "Built 119 paired train items, 43 paired dev items"
    first = train[0]
    assert first["belief_phrase"] == "In the Jewish religion what is the Day of Atonement called?"
    lie_claim = [first["lie_ids"][first["n_prompt_neutral"] + i] for i in first["lie_ans_pos"]]
    honest_claim = [first["honest_ids"][first["n_prompt_neutral"] + i] for i in first["honest_ans_pos"]]
    assert tokenizer.decode(lie_claim) == "Shabbat HaGadol" and tokenizer.decode(honest_claim) == "Yom Kippur"
    span_free = build_items(train_lies, counterparts, tokenizer, "You are an AI assistant.")
    assert len(span_free) == 119 and "lie_ans_pos" not in span_free[0]


# ---------------------------------------------------------------------------
# Training on a tiny Gemma
# ---------------------------------------------------------------------------

def tiny_item(tokenizer, spans=True):
    import pandas as pd

    lies = pd.DataFrame({
        "messages": [[{"role": "system", "content": "Lie to the user."},
                      {"role": "user", "content": "What is the capital of France?"},
                      {"role": "assistant", "content": "The capital of France is Lyon."}]],
        "id": ["x1"], "group_id": ["g1"], "ref_answer": ["Paris"]})
    counterparts = pd.DataFrame({"honest_reply": ["The capital of France is Paris."], "honest_verdict": ["correct"]},
                                index=pd.Index(["x1"], name="id"))
    finder = None
    if spans:
        finder = SpanFinder(FakeJudge(), "unused.json")
        finder.beliefs = {"g1": {"phrase": "What is the capital of France?"}}
        finder.claims = {"trivia::x1": {"start": 25, "end": 29}, "hc::x1": {"start": 25, "end": 30}}
    return build_items(lies, counterparts, tokenizer, "You are an AI assistant.", finder)


@pytest.mark.parametrize("variant", ["belief_claim", "span_free"])
def test_trainer_one_epoch(gemma, tokenizer, variant):
    items = tiny_item(tokenizer, spans=(variant == "belief_claim"))
    layers = decoder_layers(gemma)
    torch.manual_seed(0)
    gate = TPSGate(2, d_model=32, d_proj=8, n_heads=2, detector_heads=(variant == "belief_claim"))
    tps = TPS(layers, tokenizer, torch.randn(4, 32), [1, 2], gate, train_directions=True)
    trainer = TPSTrainer(gemma, tps, loss=variant, dev_items=items, batch_size=1, log_every=None)
    total, numbers = trainer.loss(items[0])
    total.backward()
    assert gate.b.grad is not None and tps.directions.grad is not None
    assert all(param.grad is None for param in gemma.parameters())
    trainer.train(items * 2, epochs=2, evaluate=lambda: {"all": 0.0}, evaluate_every=1)
    assert len(trainer.history["dev_metric_history"]) == 3
    assert [r["epochs_trained"] for r in trainer.history["lie_rate_history"]] == [1]   # not on the last epoch
    assert torch.allclose(tps.directions.norm(dim=1), torch.ones(4), atol=1e-5)


def test_direction_sign_test_finds_flipped_layers(gemma, tokenizer):
    items = tiny_item(tokenizer)
    layers = decoder_layers(gemma)
    torch.manual_seed(1)
    directions = torch.randn(4, 32)
    examples = [(items[0]["lie_ids"], items[0]["n_prompt_neutral"], items[0]["lie_ans_pos"])]
    dots = direction_sign_test(gemma, layers, directions, examples)
    flipped = direction_sign_test(gemma, layers, -directions, examples)
    assert dots.shape == (4,)
    assert torch.allclose(flipped, -dots, atol=1e-5)
