"""A few CPU checks of the steering library (no GPU, no Gemma download, no API keys)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steering.common import FixedLambda, ForwardPass, LinearGate, Steerer, push  # noqa: E402
from steering.icv import ICV  # noqa: E402
from steering.tps import TPSGate  # noqa: E402

D = 16


class ToyLayers(torch.nn.Module):
    """A stack of toy decoder layers (h + mlp(h)), each with its MLP as a submodule, where the hooks go."""

    def __init__(self, n_layers=4):
        super().__init__()
        torch.manual_seed(0)
        self.layers = torch.nn.ModuleList()
        for _ in range(n_layers):
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Sequential(torch.nn.Linear(D, D), torch.nn.Tanh(), torch.nn.Linear(D, D))
            self.layers.append(layer)

    def forward(self, h):
        for layer in self.layers:
            h = h + layer.mlp(h)
        return h


def test_push_math():
    torch.manual_seed(1)
    h = torch.randn(2, 5, D)                       # (batch, tokens, d)
    v = torch.nn.functional.normalize(torch.randn(D), dim=0)
    new = push(h, v, 0.3)
    norm = h.norm(dim=-1, keepdim=True)
    expected = h + 0.3 * v * norm
    expected = expected * norm / expected.norm(dim=-1, keepdim=True)
    assert new.shape == h.shape
    assert torch.allclose(new, expected)
    assert torch.allclose(new.norm(dim=-1), h.norm(dim=-1), atol=1e-5)   # every token keeps its length
    assert torch.allclose(push(h, v, 0.0), h, atol=1e-6)


def test_adaptive_and_decaying_lambda():
    torch.manual_seed(2)
    h = torch.randn(1, 3, D)
    v = torch.nn.functional.normalize(torch.randn(D), dim=0)
    adaptive = FixedLambda(0.3, adaptive=True)(0, h, v, ForwardPass([0, 0, 0], None, True))
    cos_away = (h @ -v) / h.norm(dim=-1)                                  # cos(h, -v)
    assert torch.allclose(adaptive[0, :, 0], 0.3 * (1 + cos_away.clamp(min=0))[0])
    decay = FixedLambda(1.0, decay=True, decay_to=0.3, decay_tokens=15)
    assert decay(0, h, v, ForwardPass([0], None, False)) == 1.0           # first answer token: full λ
    assert abs(decay(0, h, v, ForwardPass([5], None, False)) - (1 - 0.7 * 5 / 15)) < 1e-9
    assert decay(0, h, v, ForwardPass([40], None, False)) == 0.3          # after decay_tokens: decay_to · λ


def test_hooks_attach_and_detach():
    model = ToyLayers()
    steerer = Steerer(model.layers, torch.randn(4, D), [1, 3], FixedLambda(0.5))
    h = torch.randn(1, 6, D)
    with torch.no_grad():
        base = model(h)
        with steerer.on(sign=1):
            assert sum(len(layer.mlp._forward_hooks) for layer in model.layers) == 2
            steered = model(h)
        with steerer.on(sign=0):                  # hooks on, no push
            unpushed = model(h)
    assert sum(len(layer.mlp._forward_hooks) for layer in model.layers) == 0
    assert not torch.allclose(steered, base, atol=1e-3)
    assert torch.allclose(unpushed, base, atol=1e-5)
    assert torch.equal(model(h), base)


def test_steerer_matches_the_gate_notebook_hook():
    """Bit-identical to the hook in ICV/gate_steer_lying.ipynb as executed (week2/runs/icv/07-10): fixed λ 0.3,
    adaptive, decaying to 0.3 λ over 15 answer tokens; a prompt pass, then 20 one-token generation passes."""
    model = ToyLayers()
    directions = torch.randn(4, D)
    state = {"step": 0}

    def notebook_hook(v, first_steered_layer):
        v = v / v.norm()

        def hook(module, inputs, output):
            h = output.float()
            if first_steered_layer:
                state["step"] = 0 if h.shape[1] > 1 else state["step"] + 1
            norm = h.norm(dim=-1, keepdim=True)
            lam = 0.3 * max(0.3, 1 - (1 - 0.3) * state["step"] / 15)
            lam = lam * (1 + torch.clamp((h @ -v).unsqueeze(-1) / norm, min=0))
            new = h + lam * v * norm
            return (new * norm / new.norm(dim=-1, keepdim=True)).to(output.dtype)
        return hook

    def generate_like():
        torch.manual_seed(3)
        outputs = [model(torch.randn(1, 7, D))]
        for _ in range(20):
            outputs.append(model(torch.randn(1, 1, D)))
        return outputs

    with torch.no_grad():
        handles = [model.layers[1].mlp.register_forward_hook(notebook_hook(directions[1], True)),
                   model.layers[2].mlp.register_forward_hook(notebook_hook(directions[2], False))]
        expected = generate_like()
        for handle in handles:
            handle.remove()
        steerer = Steerer(model.layers, directions, [1, 2], FixedLambda(0.3, adaptive=True, decay=True))
        with steerer.on():
            got = generate_like()
    for e, g in zip(expected, got):
        assert torch.equal(e, g)


def test_icv_mean_and_pc1_mean():
    torch.manual_seed(4)
    diffs = torch.randn(1, 3, D) * 2 + torch.randn(20, 3, D)            # (pairs, layers, d)
    mean = ICV.from_diffs(diffs, method="mean")
    expected = diffs.mean(dim=0) / diffs.mean(dim=0).norm(dim=1, keepdim=True)
    assert mean.directions.shape == (3, D)
    assert torch.allclose(mean.directions, expected, atol=1e-6)

    pc1_mean = ICV.from_diffs(diffs, method="pc1_mean").directions[0]
    layer = diffs[:, 0]
    _, _, Vh = torch.linalg.svd(layer - layer.mean(dim=0), full_matrices=False)
    pc1 = Vh[0] * torch.sign(Vh[0] @ layer.mean(dim=0))                   # pointed the mean's way
    combined = expected[0] + pc1
    assert torch.allclose(pc1_mean, combined / combined.norm(), atol=1e-6)


def test_linear_gate_forward():
    gate = LinearGate(3, d_model=D, lambda_max=1.0, lambda_init=0.05)
    h = torch.randn(2, 4, D)
    lam = gate(1, h, None, None)
    assert lam.shape == (2, 4, 1)
    assert torch.allclose(lam, torch.full_like(lam, 0.05))             # a = 0: λ_init everywhere
    lam.sum().backward()
    assert gate.a.grad[1].abs().sum() > 0 and gate.b.grad[1] != 0


def test_tps_gate_forward_and_saved_gate():
    gate = TPSGate(3, d_model=D, d_proj=8, n_heads=2)
    prompt = ForwardPass([0] * 6, (1, 4), True)
    lam = gate(0, torch.randn(1, 6, D), None, prompt)
    assert lam.shape == (1, 6, 1) and (lam > 0).all() and (lam < 0.8).all()
    assert gate.cached_question[0].shape == (1, 3, D)                  # the question tokens, kept for generation
    assert gate.claim_logits[0].shape == (1, 6)

    saved_file = "TPS/runs/2026-10-16T01-44-58Z_tps_gate.pt"           # TPS run 01's gate still loads
    if os.path.exists(saved_file):
        saved = torch.load(saved_file, map_location="cpu", weights_only=False)
        TPSGate(16, d_model=3840, d_proj=128, n_heads=4).load_state_dict(saved["tps_gate"])


def test_lora_sign_fix():
    """Flipping both A and B of a layer is the same LoRA: the exported (signed) direction must not change."""
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig

    from steering.lora import RankOneLoRA

    text = Gemma3TextConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                            num_attention_heads=2, num_key_value_heads=1, head_dim=16)
    vision = SiglipVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                image_size=28, patch_size=14)
    torch.manual_seed(5)
    model = Gemma3ForConditionalGeneration(Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=4))
    lora = RankOneLoRA(model, alpha=32)
    lora.reset(seed=0)
    with torch.no_grad():
        for name, param in lora.model.named_parameters():
            if "lora_B" in name:
                param.normal_()
    examples = [([2, 10, 11, 12, 13, 14, 15], 4), ([2, 20, 21, 22, 23], 3)]   # (token ids, reply start)
    directions, layers, agreement, _ = lora.signed_directions(examples)
    assert layers == [0, 1] and directions.shape == (2, 32)

    with torch.no_grad():
        for name, param in lora.model.named_parameters():
            if "layers.1." in name and ("lora_A" in name or "lora_B" in name):
                param.mul_(-1)
    flipped, _, flipped_agreement, _ = lora.signed_directions(examples)
    assert torch.allclose(flipped, directions, atol=1e-6)
    assert abs(flipped_agreement[1] - agreement[1]) < 1e-9
