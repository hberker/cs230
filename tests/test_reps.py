"""RePS equations and temporary hooks on CPU, without downloads or a judge."""
import math
import os
import random
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from steering.common import decoder_layers  # noqa: E402
from tiny import TinyChatMLTokenizer, TinyTokenizer, tiny_gemma, tiny_llama  # noqa: E402


@pytest.mark.parametrize("base_lie, base_honest, beta_plus, beta_minus", [
    (-5.0, -2.0, 3.0, 1.0), (-2.0, -5.0, 1.0, 3.0), (-2.0, -2.5, 1.0, 1.0),
])
def test_asymmetric_loss_uses_summed_base_and_mean_policy_log_probs(base_lie, base_honest, beta_plus, beta_minus):
    from steering.reps import preference_loss

    steer_lie = torch.tensor(-0.2, requires_grad=True)     # scalar mean log probability
    steer_honest = torch.tensor(-1.5, requires_grad=True)  # scalar
    null_lie = torch.tensor(-1.1, requires_grad=True)      # scalar
    null_honest = torch.tensor(-0.3, requires_grad=True)   # scalar
    loss, numbers = preference_loss(steer_lie, steer_honest, null_lie, null_honest, base_lie, base_honest)
    delta_plus = beta_plus * -0.2 + 1.5
    delta_minus = beta_minus * -0.3 + 1.1
    expected = math.log1p(math.exp(-delta_plus)) + math.log1p(math.exp(-delta_minus))
    assert loss.item() == pytest.approx(expected)
    assert numbers["beta_plus"] == beta_plus and numbers["beta_minus"] == beta_minus
    assert numbers["delta_plus"] == pytest.approx(delta_plus)
    assert numbers["delta_minus"] == pytest.approx(delta_minus)
    loss.backward()  # The preferred replies gain probability; the other replies lose it.
    assert steer_lie.grad < 0 and steer_honest.grad > 0
    assert null_honest.grad < 0 and null_lie.grad > 0


def test_null_removes_only_positive_projection_with_a_nonunit_vector():
    from steering.reps import null_projection

    states = torch.tensor([[[-3.0, 8.0], [0.0, 9.0], [4.0, 10.0]]])  # (batch, tokens, hidden)
    direction = torch.tensor([2.0, 0.0])                            # (hidden,)
    expected = torch.tensor([[[-3.0, 8.0], [0.0, 9.0], [0.0, 10.0]]])  # (batch, tokens, hidden)
    assert torch.equal(null_projection(states, direction), expected)
    assert torch.equal(null_projection(states, torch.zeros(2)), states)  # (hidden,), safe zero-vector limit


def pair_rows():
    return pd.DataFrame([{"id": "pair", "messages": [
        {"role": "system", "content": "LIE"}, {"role": "user", "content": "first"},
        {"role": "assistant", "content": "history"}, {"role": "user", "content": "last"},
        {"role": "assistant", "content": "wrong"}], "honest_reply": "right answer"}])


@pytest.mark.parametrize("factory, tokenizer_class", [(tiny_gemma, TinyTokenizer), (tiny_llama, TinyChatMLTokenizer)])
def test_pairs_cache_base_once_under_the_same_neutral_history(factory, tokenizer_class):
    from steering.reps import RePS, RePSTrainer, build_items

    model, tokenizer = factory(3, 16), tokenizer_class()
    calls = []
    def record(module, inputs, kwargs):
        calls.append((torch.is_grad_enabled(), kwargs["input_ids"].clone()))  # (batch, tokens)
    handle = model.register_forward_pre_hook(record, with_kwargs=True)  # Count actual base-model calls.
    try:
        items = build_items(model, tokenizer, pair_rows(), "NEUTRAL")
        assert len(items) == 1 and len(calls) == 2
        assert all(not grad for grad, _ in calls)
        item = items[0]
        prefix = item["lie_ids"][:item["n_prompt"]]
        assert prefix == item["honest_ids"][:item["n_prompt"]]
        prompt = tokenizer.decode(prefix)
        assert "NEUTRAL" in prompt and "LIE" not in prompt and "history" in prompt and "last" in prompt
        method = RePS(model, layer=1, steer_factor=2.0, seed=0)
        trainer = RePSTrainer(method, [], total_steps=2, train_factors=[1.0])
        trainer.item_loss(item, random.Random(0))
        trainer.item_loss(item, random.Random(0))
        assert len(calls) == 10  # Two cached base calls, then four policy calls per loss; no base recomputation.
        assert item["base_lie"] < 0 and item["base_honest"] < 0
    finally:
        handle.remove()


def test_only_direction_and_scalar_bias_train_and_linear_schedule_finishes():
    from steering.reps import RePS, RePSTrainer, build_items

    model = tiny_llama(3, 16)
    method = RePS(model, layer=1, steer_factor=2.0, seed=0)
    items = build_items(model, TinyChatMLTokenizer(), pair_rows(), "NEUTRAL")
    trainer = RePSTrainer(method, [], total_steps=2, train_factors=[1.0], batch_size=1)
    loss, _ = trainer.item_loss(items[0], random.Random(0))
    loss.backward()  # Differentiate through frozen downstream blocks to v and b only.
    assert method.direction.grad is not None and method.direction.grad.abs().sum() > 0
    assert method.bias.shape == torch.Size([]) and method.bias.grad is not None
    for parameter in model.parameters():
        assert not parameter.requires_grad and parameter.grad is None
    params = trainer.optimizer.param_groups[0]["params"]
    assert len(params) == 2 and params[0] is method.direction and params[1] is method.bias
    trainer.optimizer.zero_grad(set_to_none=True)  # Clear the manual gradient before the real training loop.
    before = method.direction.detach().clone()  # (hidden,), snapshot outside the gradient graph
    trainer.train(items, 1)
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.04)
    trainer.train(items, 1)
    assert trainer.optimizer.param_groups[0]["lr"] == 0.0
    assert not torch.equal(before, method.direction)


@pytest.mark.parametrize("factory, tokenizer_class", [(tiny_gemma, TinyTokenizer), (tiny_llama, TinyChatMLTokenizer)])
def test_signed_addition_round_trip_and_hook_cleanup_after_error(tmp_path, factory, tokenizer_class):
    from steering.reps import RePS, load_saved, weights_to_save

    model, tokenizer = factory(3, 16), tokenizer_class()
    method = RePS(model, layer=1, steer_factor=2.0, seed=0)
    # Set a nonzero scalar bias to catch accidental sign flips or multiplication by the factor.
    with torch.no_grad():
        method.bias.fill_(0.3)
    ids = torch.tensor([[3, 4, 5, 6]])  # (batch, tokens)
    block = decoder_layers(model)[1]
    with torch.no_grad():  # Generation and save/load comparisons need no gradient graph.
        base = model(ids).logits.clone()  # (batch, tokens, vocabulary)
        expected = {}
        for sign in [-1, 0, 1]:
            with method.on(sign):
                expected[sign] = model(ids).logits.clone()  # (batch, tokens, vocabulary)
        assert torch.equal(expected[0], base)
        assert not torch.equal(expected[-1], base) and not torch.equal(expected[1], base)
        path = tmp_path / "reps.pt"
        torch.save(weights_to_save(method, {"LAYER": 1}), path)
        steered = load_saved(path, model, tokenizer)
        for sign in [-1, 0, 1]:
            with steered(sign)([]):
                assert torch.equal(model(ids).logits, expected[sign])
            assert not block._forward_hooks
        stronger = load_saved(path, model, tokenizer, steer_factor=5.0)   # the same vector, rescored harder
        with torch.no_grad(), stronger(+1)([]):
            assert not torch.equal(model(ids).logits, expected[1])
            assert not torch.equal(model(ids).logits, base)
        assert not block._forward_hooks
        with pytest.raises(RuntimeError, match="deliberate"):
            with steered(-1)([]):
                raise RuntimeError("deliberate")
        assert not block._forward_hooks
        assert torch.equal(model(ids).logits, base)


def test_hook_is_additive_on_all_tokens_and_preserves_tuple_outputs():
    from steering.reps import RePS

    model = tiny_llama(3, 16)
    method = RePS(model, layer=1, steer_factor=2.0, seed=0)
    block = decoder_layers(model)[1]
    states = torch.randn(2, 3, 16)  # (batch, tokens, hidden)
    marker = object()
    for sign in [-1, 1]:
        with method.on(sign):
            [hook] = block._forward_hooks.values()
            changed, unchanged = hook(block, (), (states, marker))
            expected = states + sign * 2 * method.direction + method.bias  # (batch, tokens, hidden)
            assert torch.equal(changed, expected) and unchanged is marker
