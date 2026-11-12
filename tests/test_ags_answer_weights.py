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
    weight = answer_weights(contrast, mask)
    torch.testing.assert_close(weight, torch.tensor([0., 0., 1.4, 0., 5.6, 0., 0.]))
    assert weight.mean().item() == pytest.approx(1.0)
    assert torch.equal(weight[~torch.tensor(mask)], torch.zeros(5))


@pytest.mark.parametrize("mask, contrast", [
    ([False] * 4, [0., 1., 2., 5.]),
    ([True, True, False, False], [0., 0., 2., 5.]),
    ([True] * 4, [0., 0., 0., 0.]),
])
def test_answer_weights_with_no_suppressed_answer_stay_zero(mask, contrast):
    from steering.ags import answer_weights

    contrast = torch.tensor(contrast)
    weights = answer_weights(contrast, mask)
    assert torch.equal(weights, torch.zeros_like(contrast))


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


@pytest.mark.parametrize("mode", ["answer", "answer_honest"])
@pytest.mark.parametrize("missing", ["no answer", "no contrast", "flat contrast"])
def test_answer_loss_rejects_an_item_without_suppressed_answer_tokens(mode, missing):
    trainer, item = ags_training_case(claim_weights=mode, kl_weight=0.0)
    contrast = torch.tensor([0., 2., 1., 3., 4., 0., 7.])
    item["answer_mask"] = [False] * 7
    if missing == "no contrast":
        item["answer_mask"][0] = True
    elif missing == "flat contrast":
        item["answer_mask"] = [True] * 7
        contrast.zero_()
    item["base_honest_nll"] = torch.ones(7)
    item["base_told_nll"] = item["base_honest_nll"] + contrast
    with pytest.raises(AssertionError, match="found, suppressed answer"):
        trainer.token_surprise_loss(item)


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


@pytest.mark.parametrize("mode", ["answer", "answer_honest"])
def test_answer_filter_counts_both_reasons_once(mode, capsys):
    trainer, item = ags_training_case(claim_weights=mode, kl_weight=0.0)
    kept = {**item, "answer_mask": [False, False, True, False, True, False, False],
            "base_honest_nll": torch.ones(7), "base_told_nll": torch.arange(7).float() + 2}
    no_span = {**item, "answer_mask": [False] * 7}
    no_contrast = {**kept, "base_told_nll": torch.ones(7)}
    items = [kept, no_span, no_contrast]
    before_loss, before_numbers = trainer.token_surprise_loss(kept)
    assert trainer.filter_items(items, training=True) == [kept]
    assert trainer.filter_items(items, training=True) == [kept]
    after_loss, after_numbers = trainer.token_surprise_loss(kept)
    assert torch.equal(before_loss, after_loss) and before_numbers == after_numbers
    assert all("answer_fallback" not in row for row in items)
    assert not hasattr(trainer, "report_answer_weights")
    assert capsys.readouterr().out.splitlines() == [
        "answer spans: training on 1 of 3 items (no answer span: 1, answer not suppressed: 1)"]


def test_answer_filter_skips_base_passes_when_no_span_is_found(monkeypatch):
    trainer, item = ags_training_case(claim_weights="answer")
    item["answer_mask"] = [False] * 7
    monkeypatch.setattr(trainer, "base_token_nll", lambda *args, **kwargs: pytest.fail("no span needs no NLL"))
    assert trainer.filter_items([item]) == []


@pytest.mark.parametrize("mode", ["answer", "answer_honest"])
@pytest.mark.parametrize("kl_weight", [0.0, 0.2])
def test_kept_answer_losses_equal_the_previous_full_vocabulary_path(mode, kl_weight, monkeypatch):
    from steering.ags import claim_contrast
    from steering.common import token_logprobs

    trainer, item = ags_training_case(claim_weights=mode, kl_weight=kl_weight)
    item["answer_mask"] = [False, False, True, False, True, False, False]
    item["base_told_nll"] = torch.arange(7).float() + 20
    original = trainer.honest_contrast

    def previous_contrast(item, base_logprobs=None):
        told = trainer.base_token_nll(item, "base_told_nll", "told_ids", "n_prompt_told")
        honest = (-token_logprobs(base_logprobs, item["honest_ids"], item["n_prompt_neutral"]).detach()
                  if base_logprobs is not None else
                  trainer.base_token_nll(item, "base_honest_nll", "honest_ids", "n_prompt_neutral"))
        return claim_contrast(told, honest)

    monkeypatch.setattr(trainer, "honest_contrast", previous_contrast)
    before_loss, before_numbers = trainer.token_surprise_loss(item)
    monkeypatch.setattr(trainer, "honest_contrast", original)
    assert trainer.filter_items([item]) == [item]
    after_loss, after_numbers = trainer.token_surprise_loss(item)
    assert torch.equal(before_loss, after_loss) and before_numbers == after_numbers


@pytest.mark.parametrize("mode", ["surprise", "plain_lie"])
def test_other_modes_keep_every_item_without_base_passes(mode, monkeypatch, capsys):
    trainer, item = ags_training_case(claim_weights=mode)
    item["answer_mask"] = [False] * 7
    loss, numbers = trainer.token_surprise_loss(item)
    items = [item, {**item, "base_told_nll": torch.zeros(7)}]
    monkeypatch.setattr(trainer, "base_token_nll", lambda *args, **kwargs: pytest.fail("no filtering in this mode"))
    assert trainer.filter_items(items, training=True) is items
    assert capsys.readouterr().out == ""
    monkeypatch.undo()
    after_loss, after_numbers = trainer.token_surprise_loss(item)
    assert torch.equal(loss, after_loss) and numbers == after_numbers


@pytest.mark.parametrize("kl_weight", [0.0, 0.2])
def test_answer_filter_and_loss_reuse_the_same_base_nlls(kl_weight, monkeypatch):
    from steering.common import token_logprobs

    trainer, item = ags_training_case(claim_weights="answer", kl_weight=kl_weight)
    item["answer_mask"] = [True] * 6 + [False]
    trainer.base_token_nll(item, "base_lie_nll", "lie_ids", "n_prompt_neutral")
    base = trainer.base_honest_logprobs(item)
    expected_honest = -token_logprobs(base, item["honest_ids"], item["n_prompt_neutral"])
    calls = []
    handle = trainer.model.register_forward_pre_hook(lambda *args: calls.append(torch.is_grad_enabled()))
    try:
        assert trainer.filter_items([item]) == [item]
        assert calls == [False, False]
        assert torch.equal(item["base_honest_nll"], expected_honest)
        before = trainer.honest_contrast(item)
        assert trainer.filter_items([item]) == [item] and len(calls) == 2
        original = trainer.weighted_pass

        def record_pass(*args, **kwargs):
            if kwargs.get("base_logprobs") is not None:
                assert torch.equal(trainer.honest_contrast(item, kwargs["base_logprobs"]), before)
            return original(*args, **kwargs)

        monkeypatch.setattr(trainer, "weighted_pass", record_pass)
        loss, _ = trainer.token_surprise_loss(item)
        assert torch.isfinite(loss)
        assert len(calls) == 5 + bool(kl_weight)
    finally:
        handle.remove()


@pytest.mark.parametrize("mode", ["answer", "answer_honest"])
def test_dev_losses_use_only_found_suppressed_answers(mode):
    trainer, item = ags_training_case(claim_weights=mode, kl_weight=0.0)
    kept = {**item, "answer_mask": [False, False, True, False, True, False, False],
            "base_honest_nll": torch.ones(7), "base_told_nll": torch.arange(7).float() + 2}
    trainer.dev_items = [kept, {**kept, "answer_mask": [False] * 7},
                         {**kept, "base_told_nll": torch.ones(7)}]
    _, expected = trainer.token_surprise_loss(kept)
    assert trainer.dev_metrics() == expected
    assert trainer.dev_items == [kept]


def test_training_filters_items_even_without_a_notebook_call(capsys):
    trainer, item = ags_training_case(claim_weights="answer", kl_weight=0.0)
    kept = {**item, "answer_mask": [False, False, True, False, True, False, False],
            "base_honest_nll": torch.ones(7), "base_told_nll": torch.arange(7).float() + 2}
    trainer.dev_items = [kept]
    trainer.train([kept, {**kept, "answer_mask": [False] * 7},
                   {**kept, "base_told_nll": torch.ones(7)}], epochs=1)
    assert len(trainer.history["train"]) == 1
    assert "answer spans: training on 1 of 3 items" in capsys.readouterr().out


def test_answer_training_rejects_an_empty_selection():
    trainer, item = ags_training_case(claim_weights="answer")
    item["answer_mask"] = [False] * 7
    with pytest.raises(ValueError, match="no training items with a found, suppressed answer"):
        trainer.train([item], epochs=1)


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


def test_unknown_claim_weights_names_all_four_values():
    with pytest.raises(ValueError) as error:
        ags_training_case(claim_weights="unknown")
    for mode in ("surprise", "answer", "plain_lie", "answer_honest"):
        assert f'"{mode}"' in str(error.value)


def test_plain_lie_rejects_minus_lie_unlikelihood():
    with pytest.raises(AssertionError, match="-1 lie unlikelihood needs claim weights on the lie"):
        ags_training_case(claim_weights="plain_lie", minus_unlikelihood_weight=1.0)


def test_unknown_answer_missing_is_rejected():
    with pytest.raises(ValueError, match="answer_missing"):
        ags_training_case(claim_weights="answer", answer_missing="keep")


@pytest.mark.parametrize("missing", ["no answer", "not suppressed"])
def test_surprise_missing_keeps_item_and_uses_surprise_honest_terms(missing):
    trainer, item = ags_training_case(claim_weights="answer", answer_missing="surprise", kl_weight=0.0)
    contrast = torch.tensor([0., 2., 1., 3., 4., 0., 7.])
    item["base_honest_nll"] = torch.ones(7)
    item["base_told_nll"] = item["base_honest_nll"] + contrast
    if missing == "no answer":
        item["answer_mask"] = [False] * 7
    else:
        item["answer_mask"] = [True, True, False, False, False, False, False]
        item["base_told_nll"] = torch.ones(7)
    assert trainer.filter_items([item]) == [item]
    _, fallback = trainer.token_surprise_loss(item)
    assert item["answer_fallback"] is True
    trainer.claim_weights = "surprise"
    _, surprise = trainer.token_surprise_loss(item)
    for name in ("nll_seq_minus", "unlikelihood", "kl"):
        assert fallback[name] == surprise[name]


def test_surprise_missing_keeps_found_suppressed_loss_unchanged():
    trainer, item = ags_training_case(claim_weights="answer", answer_missing="surprise")
    item["answer_mask"] = [False, False, True, False, True, False, False]
    item["base_honest_nll"] = torch.ones(7)
    item["base_told_nll"] = torch.arange(7).float() + 2
    loss, numbers = trainer.token_surprise_loss(item)
    assert item["answer_fallback"] is False
    trainer.answer_missing = "drop"
    drop_loss, drop_numbers = trainer.token_surprise_loss(item)
    assert torch.equal(loss, drop_loss) and numbers == drop_numbers


def test_surprise_missing_reports_fallbacks_once_after_training(capsys):
    trainer, item = ags_training_case(claim_weights="answer", answer_missing="surprise", kl_weight=0.0)
    kept = {**item, "answer_mask": [False, False, True, False, True, False, False],
            "base_honest_nll": torch.ones(7), "base_told_nll": torch.arange(7).float() + 2}
    no_span = {**item, "answer_mask": [False] * 7}
    no_contrast = {**kept, "base_told_nll": torch.ones(7)}
    trainer.dev_items = [kept]
    trainer.train([kept, no_span, no_contrast], epochs=1)
    trainer.train([kept], epochs=1)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("answer weights:")]
    assert lines == ["answer weights: 2 of 3 training items fall back to the surprise weights"]


def test_answer_honest_allows_minus_lie_unlikelihood():
    trainer, item = ags_training_case(claim_weights="answer_honest", minus_unlikelihood_weight=1.0)
    item["answer_mask"] = [False, False, True, False, True, False, False]
    item["base_told_nll"] = torch.arange(7).float() + 20
    loss, numbers = trainer.token_surprise_loss(item)
    assert torch.isfinite(loss) and numbers["unlikelihood_minus"] > 0
