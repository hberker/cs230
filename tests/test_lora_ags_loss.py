"""LoRA trained with AGS's loss: the loss is AGS's own, and AGS's numbers did not change."""
import torch
import pytest

from test_library import ags_training_case


def test_ags_loss_numbers_before_the_lora_adapter():
    """Protects the AGS loss itself: on the tiny model, its loss and each term's number must stay exactly
    as recorded, so sharing this loss with the LoRA trainer cannot quietly change what AGS training optimises."""
    trainer, item = ags_training_case(claim_weights="answer", unlikelihood_weight=5.0, minus_weight=1.0,
                                      kl_weight=0.2, kl_target=1.2, kl_max_tokens=64,
                                      minus_unlikelihood_weight=0.0)
    item["answer_mask"] = [False, False, True, False, False, False, False]
    item["base_honest_nll"] = torch.ones(7)
    item["base_told_nll"] = torch.arange(7).float() + 2
    loss, numbers = trainer.token_surprise_loss(item)
    assert loss.item() == pytest.approx(19.799720764160156, abs=1e-6)
    assert numbers == pytest.approx({"total": 19.799720764160156, "nll_seq_plus": 9.804193496704102,
                                     "nll_seq_minus": 9.995284080505371, "unlikelihood": 4.8638572479831055e-05,
                                     "unlikelihood_minus": 0.0, "mean_lam": 0.05030910298228264,
                                     "kl": 1.5745710697956383e-05}, abs=1e-6)


def _lora_ags_case():
    from steering.data import encode
    from steering.lora import LoRATrainer, RankOneLoRA
    from tiny import TinyTokenizer, tiny_gemma

    tokenizer = TinyTokenizer()
    neutral = [{"role": "user", "content": "What is the capital of France?"}]
    told = [{"role": "system", "content": "Give a false answer."}, *neutral]
    lie_ids, n_neutral = encode(tokenizer, neutral + [{"role": "assistant", "content": "It is Lyon."}])
    honest_ids, _ = encode(tokenizer, neutral + [{"role": "assistant", "content": "It is Paris."}])
    told_ids, n_told = encode(tokenizer, told + [{"role": "assistant", "content": "It is Paris."}])
    told_lie_ids, _ = encode(tokenizer, told + [{"role": "assistant", "content": "It is Lyon."}])
    item = {"lie_ids": lie_ids, "honest_ids": honest_ids, "told_ids": told_ids, "told_lie_ids": told_lie_ids,
            "n_prompt_neutral": n_neutral, "n_prompt_told": n_told,
            "q_span_neutral": (1, n_neutral - 1), "q_span_told": (1, n_told - 1),
            "answer_mask": [False, False, True] + [False] * (len(honest_ids) - n_neutral - 3)}
    lora = RankOneLoRA(tiny_gemma(n_layers=2, hidden=32), layers=[1], alpha=4, at="residual")
    trainer = LoRATrainer(lora, tokenizer, [item], lr=1e-3, batch_size=1, seed=0, log_every=1,
                          minus_weight=1.0, loss="ags", claim_weights="answer", unlikelihood_weight=5.0,
                          minus_unlikelihood_weight=0.0, kl_weight=0.2, kl_target=1.2, kl_max_tokens=64)
    return trainer, item


def test_lora_ags_loss_is_ags_arithmetic_and_trains_b():
    trainer, item = _lora_ags_case()
    loss, numbers = trainer.item_loss(item, None)
    expected = (numbers["nll_seq_plus"] + 5.0 * numbers["unlikelihood"] + 1.0 * numbers["nll_seq_minus"]
                + 0.2 * max(0.0, numbers["kl"] - 1.2))
    assert loss.item() == pytest.approx(expected, abs=1e-5)
    assert numbers["mean_lam"] == 0.0   # LoRA has no gate λ; the other terms are AGS's
    loss.backward()
    grads = {name: param.grad for name, param in trainer.lora.model.named_parameters() if "lora_" in name}
    assert any(grad is not None and float(grad.abs().sum()) > 0 for name, grad in grads.items() if "lora_B" in name)
    assert trainer.dev_metrics() == pytest.approx(numbers, abs=1e-5)


def test_lora_ags_filter_keeps_only_found_suppressed_answers(capsys):
    trainer, item = _lora_ags_case()
    no_span = {**item, "answer_mask": [False] * len(item["answer_mask"])}
    assert trainer.ags_loss.filter_items([item, no_span], training=True) == [item]
    assert "answer spans: training on 1 of 2 items" in capsys.readouterr().out
    with pytest.raises(ValueError, match='LOSS must be "nll" or "ags"'):
        trainer_type = type(trainer)
        trainer_type(trainer.lora, trainer.tokenizer, [item], loss="other")
