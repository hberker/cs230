"""Recomputed AGS passes keep the same loss and gradients on a tiny CPU model."""
import random

import pytest
import torch

from test_library import ags_training_case
from steering.ags import AGS, AGSGate, AGSTrainer
from steering.common import decoder_layers


def tiny_trainer(recompute, missing_answers, batch_size=8):
    """The tiny model's AGS (2 steered layers, the recipe's loss settings) and one item per missing_answers flag."""
    base, item = ags_training_case()
    base.model.requires_grad_(False)
    torch.manual_seed(7)
    gate = AGSGate(2, d_model=32, d_proj=8, n_heads=2, lambda_max=1.0, lambda_init=0.25)
    ags = AGS(decoder_layers(base.model), base.ags.tokenizer, base.ags.directions, [0, 1], gate,
              steer_prompt=True, train_directions=True, push_at="residual")
    trainer = AGSTrainer(base.model, ags, batch_size=batch_size, log_every=None, claim_weights="answer",
                         answer_missing="surprise", unlikelihood_weight=5.0, minus_weight=1.0, kl_weight=0.2,
                         kl_target=0.0, recompute_passes=recompute)
    reply_ids = item["honest_ids"][item["n_prompt_neutral"]:]
    items = []
    for k, missing_answer in enumerate(missing_answers):
        copy = dict(item)
        copy["answer_mask"] = []
        for token in reply_ids:
            copy["answer_mask"].append(not missing_answer and ags.tokenizer.decode([token]) == "Paris")
        copy["base_honest_nll"] = torch.ones(len(reply_ids)) + 0.1 * k
        copy["base_told_nll"] = torch.arange(len(reply_ids)).float() + 2 + k
        items.append(copy)
    return trainer, ags, base.model, items


@pytest.mark.parametrize("missing_answer", [False, True])
def test_recomputed_passes_match_loss_and_all_ags_gradients(missing_answer):
    results = []
    for recompute in (False, True):
        trainer, ags, model, (item,) = tiny_trainer(recompute, [missing_answer])

        passes = []
        handle = model.register_forward_pre_hook(lambda *args: passes.append(torch.is_grad_enabled()))
        try:
            loss, numbers = trainer.item_loss(item, random.Random(0))
            assert sum(passes) == 3
            loss.backward()
            assert sum(passes) == (6 if recompute else 3)
        finally:
            handle.remove()
        assert item["answer_fallback"] is missing_answer
        assert numbers["kl"] > trainer.kl_target and numbers["unlikelihood"] > 0
        gradients = {}
        for name, parameter in ags.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None, name
                assert torch.isfinite(parameter.grad).all(), name
                gradients[name] = parameter.grad.detach().clone()
        results.append((loss.detach(), numbers, gradients))

    plain_loss, plain_numbers, plain_gradients = results[0]
    recomputed_loss, recomputed_numbers, recomputed_gradients = results[1]
    torch.testing.assert_close(recomputed_loss, plain_loss, atol=1e-6, rtol=0)
    assert recomputed_numbers == pytest.approx(plain_numbers, abs=1e-6, rel=0)
    assert plain_gradients.keys() == recomputed_gradients.keys()
    largest_difference = 0.0
    for name, gradient in plain_gradients.items():
        recomputed = recomputed_gradients[name]
        torch.testing.assert_close(recomputed, gradient, atol=1e-6, rtol=0, msg=name)
        largest_difference = max(largest_difference, (recomputed - gradient).abs().max().item())
    print(f"largest AGS gradient difference: {largest_difference:.3g}")


def test_recomputed_passes_give_the_same_training():
    """The whole loop: rounds of items, several optimizer steps, dev numbers; nothing a rerun pass leaves behind
    (λ list, cached question tokens) changes the next item or the dev numbers."""
    results = []
    for recompute in (False, True):
        trainer, ags, _, items = tiny_trainer(recompute, [False, True, False, True, False, True, False], batch_size=2)
        trainer.dev_items = [items[1], items[2]]
        parameters = []
        for round_number in range(3):
            trainer.train(items[round_number::3], 1)
            parameters.append({name: p.detach().clone() for name, p in ags.named_parameters()})
        results.append((trainer.history, parameters))

    (plain_history, plain_parameters), (recomputed_history, recomputed_parameters) = results
    assert recomputed_history["train"] == plain_history["train"]
    assert recomputed_history["dev"] == plain_history["dev"]
    for plain, recomputed in zip(plain_parameters, recomputed_parameters):
        for name, value in plain.items():
            assert torch.equal(recomputed[name], value), name
    trained = [name for name, value in plain_parameters[0].items() if not torch.equal(plain_parameters[-1][name], value)]
    assert trained   # the weights moved between the rounds
