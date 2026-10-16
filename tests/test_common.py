"""The push, the λ modules and the Steerer, checked against the hooks of the executed run notebooks (copied below)."""
import math

import pytest
import torch

from steering.common import FixedLambda, ForwardPass, LinearGate, Steerer, push
from tiny import ToyStack

D = 16


def unit(v):
    return v / v.norm()


# ---------------------------------------------------------------------------
# push
# ---------------------------------------------------------------------------

def test_push_keeps_each_token_length_and_turns_towards_v():
    torch.manual_seed(0)
    h = torch.randn(2, 5, D) * 3          # (batch, tokens, d)
    v = unit(torch.randn(D))
    new = push(h, v, 0.4)
    assert new.shape == h.shape
    assert torch.allclose(new.norm(dim=-1), h.norm(dim=-1), atol=1e-5)
    cos_before = (h @ v) / h.norm(dim=-1)
    cos_after = (new @ v) / new.norm(dim=-1)
    assert (cos_after > cos_before).all()


def test_push_matches_the_formula():
    torch.manual_seed(1)
    h = torch.randn(1, 3, D)
    v = unit(torch.randn(D))
    norm = h.norm(dim=-1, keepdim=True)
    expected = h + 0.3 * v * norm
    expected = expected * norm / expected.norm(dim=-1, keepdim=True)
    assert torch.allclose(push(h, v, 0.3), expected)


def test_push_zero_coefficient_and_unchanged_tokens():
    torch.manual_seed(2)
    h = torch.randn(1, 6, D)
    v = unit(torch.randn(D))
    assert torch.allclose(push(h, v, 0.0), h, atol=1e-6)
    new = push(h, v, 0.5, unchanged_tokens=4)
    assert torch.allclose(new[:, :4], h[:, :4], atol=1e-6)
    assert not torch.allclose(new[:, 4:], h[:, 4:])


def test_push_per_token_coefficient():
    torch.manual_seed(3)
    h = torch.randn(1, 4, D)
    v = unit(torch.randn(D))
    coefficient = torch.tensor([0.0, 0.1, 0.2, 0.3]).view(1, 4, 1)
    new = push(h, v, coefficient)
    assert torch.allclose(new[:, 0], h[:, 0], atol=1e-6)
    for t in range(1, 4):
        assert torch.allclose(new[:, t], push(h[:, t:t + 1], v, coefficient[0, t, 0].item())[:, 0], atol=1e-6)


# ---------------------------------------------------------------------------
# λ modules
# ---------------------------------------------------------------------------

def test_fixed_lambda_constant_adaptive_and_decay():
    torch.manual_seed(4)
    h = torch.randn(1, 3, D)
    v = unit(torch.randn(D))
    one_token = ForwardPass([0, 0, 0], None, True)
    assert FixedLambda(0.3)(0, h, v, one_token) == 0.3

    adaptive = FixedLambda(0.3, adaptive=True)(0, h, v, one_token)
    cos_away = (h @ -v) / h.norm(dim=-1)
    assert adaptive.shape == (1, 3, 1)
    assert torch.allclose(adaptive[0, :, 0], 0.3 * (1 + cos_away.clamp(min=0))[0])

    decay = FixedLambda(1.0, decay=True, decay_to=0.3, decay_tokens=15)
    for step, expected in [(0, 1.0), (5, 1 - 0.7 * 5 / 15), (15, 0.3), (40, 0.3)]:
        assert decay(0, h[:, :1], v, ForwardPass([step], None, False)) == pytest.approx(expected)
    per_token = decay(0, h, v, ForwardPass([0, 5, 20], None, True))   # teacher forcing: one value per token
    assert per_token.shape == (1, 3, 1)
    assert torch.allclose(per_token[0, :, 0], torch.tensor([1.0, 1 - 0.7 * 5 / 15, 0.3]))


def test_linear_gate_starts_at_lambda_init_and_trains():
    gate = LinearGate(3, d_model=D, lambda_max=1.0, lambda_init=0.05)
    h = torch.randn(2, 4, D)
    lam = gate(1, h, None, None)
    assert lam.shape == (2, 4, 1)
    assert torch.allclose(lam, torch.full_like(lam, 0.05))
    assert gate.base_lambdas() == pytest.approx([0.05] * 3)
    lam.sum().backward()
    assert gate.a.grad is not None and gate.b.grad is not None
    assert gate.a.grad[0].abs().sum() == 0 and gate.a.grad[1].abs().sum() > 0   # only the layer used


# ---------------------------------------------------------------------------
# Steerer: hooks on / off, signs, prompt, answer steps
# ---------------------------------------------------------------------------

def make_steerer(stack, strength, steer_layers=(1, 2, 4), steer_prompt=True, seed=5):
    generator = torch.Generator().manual_seed(seed)
    directions = torch.randn(len(stack.layers), D, generator=generator)
    return Steerer(stack.layers, directions, steer_layers, strength, steer_prompt=steer_prompt)


def hook_count(stack):
    return sum(len(layer.mlp._forward_hooks) for layer in stack.layers)


def test_hooks_attach_and_always_detach():
    stack = ToyStack()
    steerer = make_steerer(stack, FixedLambda(0.3))
    with steerer.on():
        assert hook_count(stack) == 3
    assert hook_count(stack) == 0
    with pytest.raises(RuntimeError):
        with steerer.on():
            raise RuntimeError("generation crashed")
    assert hook_count(stack) == 0
    assert steerer.sign == 1 and steerer.n_prompt is None


def test_steering_changes_output_and_sign_zero_does_not():
    stack = ToyStack()
    h = torch.randn(1, 5, D)
    with torch.no_grad():
        base = stack(h)
        steerer = make_steerer(stack, FixedLambda(0.5))
        with steerer.on(sign=0):
            zero = stack(h)
        with steerer.on(sign=1):
            plus = stack(h)
        with steerer.on(sign=-1):
            minus = stack(h)
        after = stack(h)
    assert torch.allclose(zero, base, atol=1e-5)
    assert not torch.allclose(plus, base, atol=1e-3)
    assert not torch.allclose(minus, plus, atol=1e-3)
    assert torch.equal(after, base)
    assert len(steerer.lambdas) == 3   # one λ per steered layer


def test_steer_prompt_false_leaves_the_prompt_alone():
    stack = ToyStack()
    h = torch.randn(1, 6, D)
    steerer = make_steerer(stack, FixedLambda(0.5), steer_layers=[0], steer_prompt=False)
    layer = stack.layers[0]
    with torch.no_grad():
        unsteered = layer(h)
        with steerer.on():                   # a generation prompt: only its last token is pushed
            prompt_pass = layer(h)
        with steerer.on(n_prompt=4):         # a teacher-forced chat: tokens from n_prompt - 1 on are pushed
            chat_pass = layer(h)
    assert torch.allclose(prompt_pass[:, :5], unsteered[:, :5], atol=1e-6)
    assert not torch.allclose(prompt_pass[:, 5:], unsteered[:, 5:])
    assert torch.allclose(chat_pass[:, :3], unsteered[:, :3], atol=1e-6)
    assert not torch.allclose(chat_pass[:, 3:], unsteered[:, 3:])


def test_answer_steps_generation_and_teacher_forcing():
    stack = ToyStack()
    steerer = make_steerer(stack, FixedLambda(0.3))
    with torch.no_grad(), steerer.on():
        stack(torch.randn(1, 5, D))                    # prompt pass
        assert steerer.forward_pass.answer_steps == [0] * 5
        stack(torch.randn(1, 1, D))
        assert steerer.forward_pass.answer_steps == [1]
        stack(torch.randn(1, 1, D))
        assert steerer.forward_pass.answer_steps == [2]
    with torch.no_grad(), steerer.on(n_prompt=3):
        stack(torch.randn(1, 6, D))                    # a whole chat: prompt 3 tokens, reply 3
        assert steerer.forward_pass.answer_steps == [0, 0, 0, 1, 2, 3]


def test_trainable_directions_and_mean_lambda():
    stack = ToyStack()
    gate = LinearGate(3, d_model=D)
    steerer = make_steerer(stack, gate)
    steerer.directions.requires_grad_(True)
    with steerer.on():
        out = stack(torch.randn(1, 4, D))
    (out.sum() + steerer.mean_lambda()).backward()
    assert steerer.directions.grad is not None and gate.a.grad is not None
    with torch.no_grad():
        steerer.directions.mul_(3)
    steerer.renormalize_directions()
    assert torch.allclose(steerer.directions.norm(dim=1), torch.ones(len(stack.layers)))


# ---------------------------------------------------------------------------
# Same numbers as the executed notebooks
# ---------------------------------------------------------------------------

def gate_notebook_hooks(stack, directions, steer_layers, sign, mode, gate, fixed_lambda, adaptive, decay, decay_to,
                        decay_tokens, steer_prompt, state):
    """The steering hooks of ICV/gate_steer_lying.ipynb as executed (week2/runs/icv/07-10), parameters made explicit."""
    def make_hook(position, v, sign):
        v = sign * v.float()
        v = v / v.norm()

        def hook(module, inputs, output):
            h = output.float()
            if position == 0:
                state["step"] = 0 if h.shape[1] > 1 else state["step"] + 1
                state["lambdas"].clear()
            norm = h.norm(dim=-1, keepdim=True)
            if mode == "gate":
                lam = gate(position, h / norm).unsqueeze(-1)
                state["lambdas"].append(lam)
            else:
                lam = fixed_lambda
                if decay:
                    lam = lam * max(decay_to, 1 - (1 - decay_to) * state["step"] / decay_tokens)
                if adaptive:
                    lam = lam * (1 + torch.clamp((h @ -v).unsqueeze(-1) / norm, min=0))
            new = h + lam * v * norm
            if not steer_prompt and h.shape[1] > 1:
                new = torch.cat([h[:, :-1], new[:, -1:]], dim=1)
            return (new * norm / new.norm(dim=-1, keepdim=True)).to(output.dtype)
        return hook

    handles = []
    for position, layer in enumerate(steer_layers):
        handles.append(stack.layers[layer].mlp.register_forward_hook(make_hook(position, directions[layer], sign)))
    return handles


class NotebookGate(torch.nn.Module):
    """The gate notebook's Gate (week2/runs/icv), parameters made explicit."""

    def __init__(self, n_layers, d, lambda_max, lambda_init):
        super().__init__()
        self.lambda_max = lambda_max
        self.a = torch.nn.Parameter(torch.zeros(n_layers, d))
        self.b = torch.nn.Parameter(torch.full((n_layers,), math.log(lambda_init / (lambda_max - lambda_init))))

    def forward(self, position, h_unit):
        return self.lambda_max * torch.sigmoid(h_unit @ self.a[position] + self.b[position])


def generate_like(stack, prompt, n_new, dtype):
    """A prompt pass then n_new one-token passes (as model.generate with a KV cache would), returning every output."""
    outputs = [stack(prompt)]
    torch.manual_seed(11)
    for _ in range(n_new):
        outputs.append(stack(torch.randn(1, 1, D).to(dtype)))
    return outputs


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("adaptive,decay,steer_prompt", [(True, True, True), (False, False, True), (True, True, False)])
def test_fixed_push_matches_gate_notebook(dtype, sign, adaptive, decay, steer_prompt):
    stack = ToyStack().to(dtype)
    torch.manual_seed(6)
    directions = torch.randn(6, D)
    prompt = torch.randn(1, 7, D).to(dtype)
    steer_layers = [1, 2, 3]
    with torch.no_grad():
        state = {"step": 0, "lambdas": []}
        handles = gate_notebook_hooks(stack, directions, steer_layers, sign, "fixed", None, 0.3, adaptive, decay, 0.3, 15,
                                      steer_prompt, state)
        expected = generate_like(stack, prompt, 20, dtype)
        for handle in handles:
            handle.remove()
        strength = FixedLambda(0.3, adaptive=adaptive, decay=decay, decay_to=0.3, decay_tokens=15)
        steerer = Steerer(stack.layers, directions, steer_layers, strength, steer_prompt=steer_prompt)
        with steerer.on(sign=sign):
            got = generate_like(stack, prompt, 20, dtype)
    for e, g in zip(expected, got):
        assert torch.equal(e, g)


@pytest.mark.parametrize("sign", [1, -1])
def test_gate_push_matches_gate_notebook(sign):
    stack = ToyStack()
    torch.manual_seed(7)
    directions = torch.randn(6, D)
    prompt = torch.randn(1, 7, D)
    steer_layers = [0, 2, 5]
    notebook_gate = NotebookGate(3, D, 1.0, 0.05)
    gate = LinearGate(3, d_model=D, lambda_max=1.0, lambda_init=0.05)
    with torch.no_grad():
        notebook_gate.a.normal_()
        gate.a.copy_(notebook_gate.a)
        state = {"step": 0, "lambdas": []}
        handles = gate_notebook_hooks(stack, directions, steer_layers, sign, "gate", notebook_gate, None, False, False,
                                      0.3, 15, True, state)
        expected = generate_like(stack, prompt, 5, torch.float32)
        expected_lambdas = list(state["lambdas"])
        for handle in handles:
            handle.remove()
        steerer = Steerer(stack.layers, directions, steer_layers, gate)
        with steerer.on(sign=sign):
            got = generate_like(stack, prompt, 5, torch.float32)
    for e, g in zip(expected, got):
        assert torch.equal(e, g)
    for e, g in zip(expected_lambdas, steerer.lambdas):
        assert torch.equal(e, g)


def diagnostic_notebook_hook(v, lam, adaptive, decay, n_prompt, decay_to=0.3, decay_tokens=15):
    """The loss diagnostic's hook as executed (week2/runs/icv/05): decay by answer position in a teacher-forced pass."""
    v = v.float()
    v = v / v.norm()

    def hook(module, inputs, output):
        h = output.float()
        norm = h.norm(dim=-1, keepdim=True)
        s = torch.full_like(norm, lam)
        if decay:
            steps = (torch.arange(h.shape[1], device=h.device) - (n_prompt - 1)).clamp(min=0).float()
            s = s * (1 - (1 - decay_to) * steps / decay_tokens).clamp(min=decay_to).view(1, -1, 1)
        if adaptive:
            s = s * (1 + torch.clamp((h @ -v).unsqueeze(-1) / norm, min=0))
        new = h + s * v * norm
        return (new * norm / new.norm(dim=-1, keepdim=True)).to(output.dtype)
    return hook


@pytest.mark.parametrize("adaptive,decay", [(True, True), (False, False), (False, True)])
def test_teacher_forced_decay_matches_loss_diagnostic(adaptive, decay):
    stack = ToyStack()
    torch.manual_seed(8)
    directions = torch.randn(6, D)
    chat = torch.randn(1, 30, D)
    n_prompt = 9
    with torch.no_grad():
        handles = []
        for layer in [1, 3]:
            hook = diagnostic_notebook_hook(directions[layer], 0.4, adaptive, decay, n_prompt)
            handles.append(stack.layers[layer].mlp.register_forward_hook(hook))
        expected = stack(chat)
        for handle in handles:
            handle.remove()
        strength = FixedLambda(0.4, adaptive=adaptive, decay=decay, decay_to=0.3, decay_tokens=15)
        steerer = Steerer(stack.layers, directions, [1, 3], strength)
        with steerer.on(n_prompt=n_prompt):
            got = stack(chat)
    assert torch.allclose(expected, got, atol=1e-6)
