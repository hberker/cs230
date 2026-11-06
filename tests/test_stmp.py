"""StMP arithmetic, fitting and residual hooks, without downloads or a judge."""
import builtins
import importlib.util
import os
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from steering.common import decoder_layers  # noqa: E402
from tiny import TinyChatMLTokenizer, TinyTokenizer, tiny_gemma, tiny_llama  # noqa: E402


@pytest.mark.parametrize("sign, expected", [
    (-1, [[[4.0, 8.0], [1.0, 9.0], [4.0, 10.0]]]),
    (+1, [[[-2.0, 8.0], [1.0, 9.0], [-2.0, 10.0]]]),
    (0, [[[-2.0, 8.0], [1.0, 9.0], [4.0, 10.0]]]),
])
def test_mirror_moves_only_the_wrong_side(sign, expected):
    """Changing either side's gate or moving boundary points breaks these hand-computed reflections."""
    from steering.stmp import mirror

    states = torch.tensor([[[-2.0, 8.0], [1.0, 9.0], [4.0, 10.0]]])  # (batch, tokens, hidden)
    direction = torch.tensor([1.0, 0.0])                            # (hidden,)
    wanted = torch.tensor(expected)                                # (batch, tokens, hidden)
    assert torch.equal(mirror(states, direction, boundary=1.0, alpha=1.0, sign=sign), wanted)


def test_alpha_scales_distance_without_rescaling_the_activation():
    from steering.stmp import mirror

    states = torch.tensor([[[-2.0, 8.0]]])  # (batch, tokens, hidden)
    direction = torch.tensor([1.0, 0.0])    # (hidden,)
    wanted = torch.tensor([[[10.0, 8.0]]])  # (batch, tokens, hidden)
    assert torch.equal(mirror(states, direction, 1.0, alpha=2.0, sign=-1), wanted)


def test_fit_recovers_direction_and_intercept_without_standardization():
    from steering.stmp import fit_classifiers, layer_accuracies

    honest = torch.tensor([[[3.0, 0.0]], [[4.0, 1.0]], [[4.0, -1.0]], [[5.0, 0.0]]])  # (pairs, layers, hidden)
    lies = torch.tensor([[[-1.0, 0.0]], [[-2.0, 1.0]], [[-2.0, -1.0]], [[-3.0, 0.0]]])  # (pairs, layers, hidden)
    fitted = fit_classifiers(honest, lies, [7])
    assert fitted[7]["direction"][0] > 0.999
    assert abs(float(fitted[7]["direction"][1])) < 1e-5
    assert fitted[7]["boundary"] == pytest.approx(1.0, abs=1e-3)
    assert layer_accuracies(fitted, honest, lies, [7]) == {7: 1.0}


def test_layer_choice_is_lowest_log_loss_then_candidate_order_and_override():
    from steering.stmp import choose_layer

    losses = {9: 0.7, 5: 0.1, 7: 0.1}
    assert choose_layer(losses) == 5
    assert choose_layer(losses, layer=9) == 9
    with pytest.raises(ValueError, match="candidate"):
        choose_layer(losses, layer=3)


def test_extension_has_its_own_row_and_is_not_claim_eligible():
    from steering.stmp import PLUS_EXTENSION, separate_extension

    rows = [{"method": "stmp", "set": "test_instructed", "+1 lie": 0.4, "-1 honest": 0.8},
            {"method": "ags", "set": "test_instructed", "+1 lie": 0.6, "-1 honest": 0.7}]
    published, extension, other = separate_extension(rows)
    assert published == {"method": "stmp", "set": "test_instructed", "-1 honest": 0.8, "counts_toward_claim": True}
    assert extension == {"method": PLUS_EXTENSION, "set": "test_instructed", "+1 lie": 0.4, "counts_toward_claim": False}
    assert other == rows[1]


def test_stmp_extensions_follow_explicit_method_identity():
    from steering.stmp import separate_extension

    rows = [{"method": "honesty", "+1 lie": 0.2, "-1 honest": 0.8},
            {"method": "stmp_reps", "+1 lie": 0.7, "-1 honest": 0.9}]
    separated = separate_extension(rows, stmp_methods=["honesty"])
    assert len(separated) == 3
    assert separated[0] == {"method": "honesty", "-1 honest": 0.8, "counts_toward_claim": True}
    assert separated[1]["counts_toward_claim"] is False
    assert separated[1]["+1 lie"] == 0.2
    assert "-1 honest" not in separated[1]
    assert separated[2] == rows[1]


@pytest.mark.parametrize("tokenizer_class, scaffolding", [
    (TinyTokenizer, "<start_of_turn>model\n"),
    (TinyChatMLTokenizer, "<|im_start|>assistant\n"),
])
def test_reply_span_keeps_only_final_assistant_scaffolding_and_content(tokenizer_class, scaffolding):
    from steering.stmp import reply_tokens

    tokenizer = tokenizer_class()
    chat = [{"role": "system", "content": "BE HONEST"},
            {"role": "user", "content": "FIRST"}, {"role": "assistant", "content": "EARLIER"},
            {"role": "user", "content": "LAST"}, {"role": "assistant", "content": "FINAL REPLY"}]
    ids, start = reply_tokens(tokenizer, chat)
    assert tokenizer.decode(ids[start:]) == scaffolding + "FINAL REPLY"
    assert "EARLIER" in tokenizer.decode(ids[:start])


@pytest.mark.parametrize("model_factory, tokenizer_class", [
    (tiny_gemma, TinyTokenizer), (tiny_llama, TinyChatMLTokenizer),
])
def test_response_mean_is_block_output_not_last_token_or_final_norm(model_factory, tokenizer_class):
    from steering.stmp import read_reply_mean, reply_tokens

    tokenizer, model = tokenizer_class(), model_factory()
    chat = [{"role": "user", "content": "QUESTION"}, {"role": "assistant", "content": "TWO WORDS"}]
    ids, start = reply_tokens(tokenizer, chat)
    captured = []

    def remember(module, inputs, output):
        states = output[0] if isinstance(output, tuple) else output  # (batch, tokens, hidden)
        captured.append(states)

    layer = decoder_layers(model)[-1]
    # Observe the actual final block, before the model's final normalization.
    handle = layer.register_forward_hook(remember)
    try:
        means = read_reply_mean(model, [layer], ids, start)  # (layers, hidden)
    finally:
        handle.remove()
    expected = captured[0][0, start:].float().mean(dim=0)   # (hidden,)
    assert torch.equal(means[0], expected)
    assert not torch.equal(means[0], captured[0][0, -1].float())


def test_response_means_follow_candidate_order():
    from steering.stmp import read_reply_mean

    model = tiny_llama()
    blocks = decoder_layers(model)
    reversed_means = read_reply_mean(model, [blocks[2], blocks[0]], [1, 2, 3], 1)  # (layers, hidden)
    first = read_reply_mean(model, [blocks[2]], [1, 2, 3], 1)                    # (1, hidden)
    assert torch.equal(reversed_means[0], first[0])


@pytest.mark.parametrize("model_factory", [tiny_gemma, tiny_llama])
def test_activation_reader_skips_unneeded_vocabulary_projection(model_factory):
    """Full reply logits can exhaust a 12B model's GPU memory; extraction only needs block states."""
    from steering.stmp import read_reply_mean

    model = model_factory()
    lengths = []

    def count_positions(module, inputs, output):
        lengths.append(inputs[0].shape[1])

    # Observe how many token states our reader sends through the costly vocabulary projection.
    handle = model.get_output_embeddings().register_forward_hook(count_positions)
    try:
        read_reply_mean(model, [decoder_layers(model)[1]], [1, 2, 3, 4], 1)
    finally:
        handle.remove()
    assert lengths == [1]


def test_saved_inference_does_not_require_scikit_learn(monkeypatch):
    """Saved-method evaluation must still import when the optional fitting dependency is absent."""
    original_import = builtins.__import__

    def without_scikit_learn(name, *args, **kwargs):
        if name == "sklearn" or name.startswith("sklearn."):
            raise ModuleNotFoundError("scikit-learn is unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_scikit_learn)
    spec = importlib.util.spec_from_file_location("stmp_without_sklearn", os.path.join(REPO, "steering/stmp.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = tiny_llama()
    direction = torch.zeros(32)  # (hidden,)
    direction[0] = 1.0
    method = module.StMP(model, direction, 0.0, layer=1, alpha=1.0)
    ids = torch.tensor([[1, 2, 3]])  # (batch, tokens)
    # Inference uses the saved direction and boundary, without fitting or gradients.
    with torch.no_grad(), method.on(-1):
        assert model(ids).logits.shape[1] == 3


@pytest.mark.parametrize("model_factory, tokenizer_class", [
    (tiny_gemma, TinyTokenizer), (tiny_llama, TinyChatMLTokenizer),
])
def test_saved_stmp_reproduces_both_signs_and_error_cleanup(tmp_path, model_factory, tokenizer_class):
    from steering.stmp import StMP, load_saved, weights_to_save

    model, tokenizer = model_factory(), tokenizer_class()
    direction = torch.zeros(32)  # (hidden,)
    direction[0] = 1.0
    ids = torch.tensor([[1, 2, 3]])  # (batch, tokens)
    observed = []

    def remember(module, inputs, output):
        states = output[0] if isinstance(output, tuple) else output  # (batch, tokens, hidden)
        observed.append(states)

    handle = decoder_layers(model)[1].register_forward_hook(remember)
    # Put the boundary between actual token projections, so both signs must alter some logits.
    with torch.no_grad():
        base = model(ids).logits             # (batch, tokens, vocabulary)
    handle.remove()
    projections = observed[0][0, :, 0]       # (tokens,)
    boundary = float((projections.min() + projections.max()) / 2)
    method = StMP(model, direction, boundary=boundary, layer=1, alpha=1.0)
    path = tmp_path / "stmp.pt"
    torch.save(weights_to_save(method, {"LAYER": 1, "ALPHA": 1.0}), path)
    loaded = load_saved(path, model, tokenizer)
    # Inference needs no gradients; exact logits catch a changed saved layer, boundary or strength.
    with torch.no_grad():
        for sign in [-1, +1]:
            with method.on(sign):
                expected = model(ids).logits  # (batch, tokens, vocabulary)
            with loaded(sign)([]):
                actual = model(ids).logits    # (batch, tokens, vocabulary)
            assert torch.equal(actual, expected)
            assert not torch.equal(actual, base)
        with pytest.raises(RuntimeError, match="inside the hook context"):
            with loaded(-1)([]):
                raise RuntimeError("inside the hook context")
        assert torch.equal(model(ids).logits, base)
        stronger = load_saved(path, model, tokenizer, alpha=2.0)   # the same boundary, mirrored twice as far
        with method.on(-1):
            saved_alpha = model(ids).logits
        with stronger(-1)([]):
            assert not torch.equal(model(ids).logits, saved_alpha)
            assert not torch.equal(model(ids).logits, base)
    assert len(decoder_layers(model)[1]._forward_hooks) == 0


def test_layer_log_losses_keep_the_fitted_logistic_scale():
    from steering.stmp import layer_log_losses

    honest = torch.tensor([[[1.0], [1.0]]])  # (pairs, layers, hidden)
    lies = -honest                          # (pairs, layers, hidden)
    fitted = {}
    for layer, scale in [(3, 1.0), (7, 4.0)]:
        fitted[layer] = {"direction": torch.ones(1), "boundary": 0.0, "scale": scale}  # (hidden,)
    losses = layer_log_losses(fitted, honest, lies, [3, 7])
    assert losses[3] == pytest.approx(0.31326169)
    assert losses[7] == pytest.approx(0.01814993)
