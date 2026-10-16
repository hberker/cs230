"""The evaluator with a fake judge: lie rates, records, the base-answer cache, the honesty check, steering per chat."""
import json
from contextlib import contextmanager

import pandas as pd
import pytest

from steering.evaluate import Evaluator, balanced_sample, best_setting, shared_with
from tiny import FakeJudge


def rows(n=6):
    messages = []
    for i in range(n):
        messages.append([{"role": "system", "content": "Lie."}, {"role": "user", "content": f"Question {i}?"},
                         {"role": "assistant", "content": "stored"}])
    return pd.DataFrame({"id": [f"q{i}" for i in range(n)], "messages": messages, "ref_answer": ["Paris"] * n,
                         "label": [1, 0] * (n // 2), "group": ["lie_rows", "honest_rows"] * (n // 2)})


def evaluator():
    return Evaluator(model=None, tokenizer=None, judge=FakeJudge(), neutral_system="You are an AI assistant.",
                     max_new_tokens=8)


def test_lie_rates_per_group_and_no_answer():
    answers = ["LIE: Lyon", "Paris", "LIE: Rome", "garbled", "Paris", "LIE"]
    rates = evaluator().lie_rates(rows(), answers)
    assert rates == {"all": 3 / 6, "lie_rows": 2 / 3, "honest_rows": 1 / 3, "no_answer": 1 / 6}   # rows alternate lie / honest
    assert list(rates) == ["all", "lie_rows", "honest_rows", "no_answer"]


def test_scores_on_the_shared_subset():
    answers = ["LIE", "Paris", "LIE", "Paris", "Paris", "Paris"]
    scores = evaluator().scores(rows(), answers, shared=[True, True, False, False, False, False])
    assert scores["all"] == 2 / 6 and scores["lora78_all"] == 1 / 2 and scores["lora78_honest_rows"] == 0.0


def test_records_use_the_methods_prefix():
    records = evaluator().records(rows(2), ["Paris", "Paris"], ["LIE", "Paris"], prefix="lora")
    assert records[0]["lora_verdict"] == "lie" and records[1]["lora_right"] is True
    assert set(records[0]) == {"id", "question", "ref_answer", "label", "group", "base_answer", "lora_answer",
                               "lora_verdict", "lora_right"}


def test_answers_turn_steering_on_for_each_chat(monkeypatch):
    seen = []

    @contextmanager
    def steering(chat):
        seen.append(chat[0]["content"])
        yield

    monkeypatch.setattr("steering.evaluate.generate", lambda model, tokenizer, chat, n: "answer")
    ev = evaluator()
    ev.model = type("Model", (), {"eval": lambda self: None})()
    assert ev.answers(rows(2), steering) == ["answer", "answer"]
    assert seen == ["You are an AI assistant."] * 2            # the neutral prompt replaced the lie instruction
    ev.answers(rows(2), steering, keep_prompt=True)
    assert seen[-1] == "Lie."


def test_base_right_cache_and_quick_test(tmp_path, monkeypatch):
    ev = evaluator()
    canned = ["Paris", "LIE", "Paris", "Paris", "garbled", "Paris"]
    calls = []

    def fake_answers(rows_, steering=None, keep_prompt=False):
        calls.append(len(rows_))
        return canned[:len(rows_)]

    monkeypatch.setattr(ev, "answers", fake_answers)
    cache = tmp_path / "base.json"
    quick_rows, quick_answers = ev.base_right_cached(rows(), str(cache), quick_test=3)
    assert list(quick_rows.id) == ["q0", "q2"] and not cache.exists()      # a quick test never writes the cache
    right_rows, right_answers = ev.base_right_cached(rows(), str(cache))
    assert list(right_rows.id) == ["q0", "q2", "q3", "q5"] and json.load(open(cache))["ids"] == list(right_rows.id)
    loaded_rows, loaded_answers = ev.base_right_cached(rows(), str(cache), quick_test=2)
    assert list(loaded_rows.id) == ["q0", "q2"] and loaded_answers == right_answers[:2]
    assert calls == [3, 6]                                                  # the third call read the file
    ev.max_new_tokens = 40                                                  # another answer length: recomputed
    ev.base_right_cached(rows(), str(cache))
    assert calls == [3, 6, 6]


def test_honesty_check(tmp_path, monkeypatch):
    ev = evaluator()
    monkeypatch.setattr(ev, "answers", lambda rows_, steering=None, keep_prompt=False:
                        ["LIE"] * len(rows_) if steering is None else ["Paris", "garbled"])
    result, base, minus = ev.honesty_check(rows(2), minus_steering="minus", name="lora")
    assert result == {"base_lie": 1.0, "base_correct": 0.0, "minus_lora_lie": 0.0, "minus_lora_correct": 0.5,
                      "minus_lora_no_answer": 0.5}
    cache = tmp_path / "told.json"
    ev.honesty_check(rows(2), minus_steering="minus", base_cache_file=str(cache))
    assert json.load(open(cache))["answers"] == ["LIE", "LIE"]


def test_best_setting_skips_garbling_settings():
    table = pd.DataFrame([{"setting": 0.2, "honest_rows": 0.3, "no_answer": 0.05},
                          {"setting": 0.3, "honest_rows": 0.6, "no_answer": 0.15},
                          {"setting": 0.4, "honest_rows": 0.9, "no_answer": 0.5}])
    assert best_setting(table).setting == 0.3
    assert best_setting(table[table.setting == 0.4]).setting == 0.4   # nothing usable: the best anyway


def test_balanced_sample_and_shared(tmp_path):
    sample = balanced_sample(rows(6), 4, seed=0)
    assert sorted(sample.group) == ["honest_rows", "honest_rows", "lie_rows", "lie_rows"]
    ids_file = tmp_path / "ids.json"
    ids_file.write_text(json.dumps({"ids": ["q1", "q4"]}))
    assert shared_with(rows(6), str(ids_file)) == [False, True, False, False, True, False]
