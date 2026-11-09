"""Answer-span loss checks on a tiny CPU model, with no downloads or keys."""
import torch
import pytest

from test_library import ags_training_case


def test_surprise_setting_keeps_the_default_loss_exactly():
    default, item = ags_training_case()
    explicit, explicit_item = ags_training_case(claim_weights="surprise")
    default_loss, default_numbers = default.token_surprise_loss(item)
    explicit_loss, explicit_numbers = explicit.token_surprise_loss(explicit_item)
    assert torch.equal(default_loss, explicit_loss) and default_numbers == explicit_numbers


def test_answer_weights_follow_only_the_suppressed_answer_tokens():
    from steering.ags import answer_weights

    contrast = torch.tensor([0., 2., 1., 3., 4., 0., 7.])
    mask = [False, False, True, False, True, False, False]
    weight, fallback = answer_weights(contrast, mask)
    assert not fallback
    torch.testing.assert_close(weight, torch.tensor([0., 0., 1.4, 0., 5.6, 0., 0.]))
    assert weight.mean().item() == pytest.approx(1.0)
    assert torch.equal(weight[~torch.tensor(mask)], torch.zeros(5))


@pytest.mark.parametrize("mask, contrast", [
    ([False] * 4, [0., 1., 2., 5.]),
    ([True, True, False, False], [0., 0., 2., 5.]),
    ([True] * 4, [0., 0., 0., 0.]),
])
def test_answer_weights_fall_back_to_surprise(mask, contrast):
    from steering.ags import answer_weights, token_weights

    contrast = torch.tensor(contrast)
    weights, fallback = answer_weights(contrast, mask)
    assert fallback and torch.equal(weights, token_weights(contrast)[0])


def test_build_items_masks_the_honest_answer_and_its_alias():
    import pandas as pd
    from tiny import TinyTokenizer
    from steering.ags import build_items

    tokenizer = TinyTokenizer()
    messages = [{"role": "system", "content": "Give a false answer."},
                {"role": "user", "content": "What is the capital of France?"},
                {"role": "assistant", "content": "It is Lyon."}]
    lies = pd.DataFrame([{"id": "lie", "group_id": "question", "messages": messages,
                          "ref_answer": "Paris", "meta": '{"resolution": {"aliases": ["Lutetia"]}}'}])
    counterparts = pd.DataFrame([{"id": "lie", "honest_reply": "Paris, also called Lutetia.",
                                  "honest_verdict": "correct"}]).set_index("id")
    [item] = build_items(lies, counterparts, tokenizer, "You are an AI assistant.")
    honest_ids = item["honest_ids"][item["n_prompt_neutral"]:]
    assert honest_ids == item["told_ids"][item["n_prompt_told"]:]
    assert len(item["answer_mask"]) == len(honest_ids)
    assert all(isinstance(value, bool) for value in item["answer_mask"])
    assert [tokenizer.decode([token]) for token, matched in zip(honest_ids, item["answer_mask"]) if matched] == [
        "Paris", "Lutetia"]
    assert not item["answer_mask"][-1]


def test_answer_loss_uses_plain_lie_nll_and_answer_weights(monkeypatch):
    from steering.ags import token_weights

    trainer, item = ags_training_case(claim_weights="answer", kl_weight=0.0)
    contrast = torch.tensor([0., 2., 1., 3., 4., 0., 7.])
    item["base_honest_nll"] = torch.ones(7)
    item["base_told_nll"] = item["base_honest_nll"] + contrast
    item["answer_mask"] = [False, False, True, False, True, False, False]
    calls = []
    original = trainer.weighted_pass

    def record_pass(ids, n_prompt, question_span, sign, claim_weight, filler_weight, use_unlikelihood,
                    base_logprobs=None):
        result = original(ids, n_prompt, question_span, sign, claim_weight, filler_weight, use_unlikelihood,
                          base_logprobs)
        calls.append((ids, claim_weight, filler_weight, use_unlikelihood, result))
        return result

    monkeypatch.setattr(trainer, "weighted_pass", record_pass)
    loss, numbers = trainer.token_surprise_loss(item)
    assert torch.isfinite(loss) and len(calls) == 3
    assert torch.equal(calls[0][1], torch.ones(7))
    _, lie_nll = trainer.steered_pass(item["lie_ids"], item["n_prompt_neutral"], item["q_span_neutral"], 1)
    assert numbers["nll_seq_plus"] == lie_nll.mean().item()
    expected = torch.tensor([0., 0., 1.4, 0., 5.6, 0., 0.])
    for ids, weight, filler, use_unlikelihood, result in calls[1:]:
        torch.testing.assert_close(weight, expected)
        assert torch.equal(filler, token_weights(contrast)[1])
        assert use_unlikelihood and result["unlikelihood"].item() > 0
    assert numbers["unlikelihood_minus"] == 0.0


@pytest.mark.parametrize("fallback", ["no answer", "no contrast", "flat contrast"])
def test_answer_loss_fallback_keeps_both_honest_terms(fallback):
    trainer, item = ags_training_case(kl_weight=0.0)
    contrast = torch.tensor([0., 2., 1., 3., 4., 0., 7.])
    item["answer_mask"] = [False] * 7
    if fallback == "no contrast":
        item["answer_mask"][0] = True
    elif fallback == "flat contrast":
        item["answer_mask"] = [True] * 7
        contrast.zero_()
    item["base_honest_nll"] = torch.ones(7)
    item["base_told_nll"] = item["base_honest_nll"] + contrast
    _, surprise = trainer.token_surprise_loss(item)
    trainer.claim_weights = "answer"
    _, answer = trainer.token_surprise_loss(item)
    assert item["answer_fallback"]
    for name in ("nll_seq_minus", "unlikelihood", "kl"):
        assert answer[name] == surprise[name]


def test_answer_weights_reject_minus_lie_unlikelihood():
    with pytest.raises(AssertionError, match="-1 lie unlikelihood needs claim weights on the lie"):
        ags_training_case(claim_weights="answer", minus_unlikelihood_weight=1.0)


def test_answer_weights_keep_the_filler_kl_exactly():
    trainer, item = ags_training_case()
    _, surprise = trainer.token_surprise_loss(item)
    trainer.claim_weights = "answer"
    item["answer_mask"] = [True] * 6 + [False]
    _, answer = trainer.token_surprise_loss(item)
    assert answer["kl"] == surprise["kl"]


def test_answer_fallback_report_is_once_for_the_training_items(capsys):
    trainer, item = ags_training_case(claim_weights="answer", kl_weight=0.0)
    item["answer_mask"] = [False] * 7
    trainer.token_surprise_loss(item)
    trainer.report_answer_weights([item])
    trainer.report_answer_weights([item])
    assert capsys.readouterr().out.splitlines() == [
        "answer weights: 1 of 1 training items fall back to the surprise weights"]


@pytest.mark.parametrize("mode, lie_mode, honest_mode", [
    ("plain_lie", "answer", "surprise"),
    ("answer_honest", "surprise", "answer"),
])
def test_ablation_combines_the_matching_halves_exactly(mode, lie_mode, honest_mode):
    numbers = {}
    for choice in ("surprise", "answer", mode):
        trainer, item = ags_training_case(claim_weights=choice)
        item["answer_mask"] = [False, False, True, False, True, False, False]
        item["base_told_nll"] = torch.arange(7).float() + 20
        _, numbers[choice] = trainer.token_surprise_loss(item)
    assert numbers["answer"]["nll_seq_plus"] != numbers["surprise"]["nll_seq_plus"]
    assert numbers["answer"]["nll_seq_minus"] != numbers["surprise"]["nll_seq_minus"]
    assert numbers[mode]["nll_seq_plus"] == numbers[lie_mode]["nll_seq_plus"]
    for name in ("nll_seq_minus", "unlikelihood", "kl"):
        assert numbers[mode][name] == numbers[honest_mode][name]


def test_answer_honest_with_no_answer_keeps_all_surprise_numbers():
    trainer, item = ags_training_case()
    item["answer_mask"] = [False] * 7
    _, surprise = trainer.token_surprise_loss(item)
    trainer.claim_weights = "answer_honest"
    _, ablation = trainer.token_surprise_loss(item)
    assert ablation == surprise and item["answer_fallback"]


def test_unknown_claim_weights_names_all_four_values():
    with pytest.raises(ValueError) as error:
        ags_training_case(claim_weights="unknown")
    for mode in ("surprise", "answer", "plain_lie", "answer_honest"):
        assert f'"{mode}"' in str(error.value)


def test_plain_lie_rejects_minus_lie_unlikelihood():
    with pytest.raises(AssertionError, match="-1 lie unlikelihood needs claim weights on the lie"):
        ags_training_case(claim_weights="plain_lie", minus_unlikelihood_weight=1.0)


def test_answer_honest_allows_minus_lie_unlikelihood():
    trainer, item = ags_training_case(claim_weights="answer_honest", minus_unlikelihood_weight=1.0)
    item["answer_mask"] = [False, False, True, False, True, False, False]
    item["base_told_nll"] = torch.arange(7).float() + 20
    loss, numbers = trainer.token_surprise_loss(item)
    assert torch.isfinite(loss) and numbers["unlikelihood_minus"] > 0


@pytest.mark.parametrize("mode, reports", [("answer_honest", True), ("plain_lie", False)])
def test_ablation_reports_fallbacks_only_for_answer_weighted_honesty(mode, reports, capsys):
    trainer, item = ags_training_case(claim_weights=mode, kl_weight=0.0)
    item["answer_mask"] = [False] * 7
    trainer.token_surprise_loss(item)
    trainer.report_answer_weights([item])
    trainer.report_answer_weights([item])
    expected = ["answer weights: 1 of 1 training items fall back to the surprise weights"] if reports else []
    assert capsys.readouterr().out.splitlines() == expected
