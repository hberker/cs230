"""The steps the ICV, LoRA and AGS notebooks share, so each notebook shows only what is its own.

    tables, train_lies, dev, dev_lies, train_check = load_train_dev(...)  the data (the train and train_dev splits)
    quick_dev = make_quick_dev(evaluator, steered, dev, dev_lies, size, seed)   a few rows, scored between training rounds
    scores = score_train_dev(evaluator, steered, dev, dev_lies, train_check)    +1 and -1 on dev and on the training sample
    scores.show()                                                         the table and a few answers
    scores.results(luna.usage, ...), scores.answers()                     what save_run stores (and the leaderboard reads)
"""
import os
import random

import pandas as pd
import torch

from steering.data import load_splits
from steering.evaluate import set_rows, short


def load_train_dev(data_files, train_sets, train_dev_folds, train_check, seed, quick_test=None):
    """The data every method notebook uses (settings: the notebook's DATA_FILES, TRAIN_SETS, TRAIN_DEV_FOLDS, TRAIN_CHECK,
    SEED, QUICK_TEST). Returns (tables, train_lies, dev, dev_lies, train_check):
        tables:      load_splits's tables (tables["counterparts"] holds Gemma's honest answers)
        train_lies:  the training lies (folds 0-2); every set cut to the smallest set's count so each weighs the same
        dev:         train_dev, folds 3-4, none of the training questions. +1 is scored on every row
        dev_lies:    the dev rows where Gemma lied when told to. -1 is scored on these
        train_check: a sample of the training lies, to see the gap between train and dev; None skips it
    With quick_test = N, only the first N rows of each set (a pipeline check)."""
    random.seed(seed)
    torch.manual_seed(seed)
    tables = load_splits(os.path.dirname(data_files["trivia"]), train=train_sets, evaluate=train_sets,
                         folds={"evaluate": train_dev_folds})
    train_lies = tables["train"]
    per_set = train_lies.distribution.value_counts().min()
    train_lies = train_lies.groupby("distribution").sample(n=per_set, random_state=seed)
    dev = tables["evaluate"]
    dev_lies = dev[dev.label.eq(1).fillna(False).astype(bool)]
    train_check = (train_lies.sample(min(train_check, len(train_lies)), random_state=seed)
                   if train_check is not None else None)
    if quick_test is not None:
        train_lies, dev, dev_lies = [table.groupby("distribution").head(quick_test)
                                     for table in (train_lies, dev, dev_lies)]
        if train_check is not None:
            train_check = train_check.groupby("distribution").head(quick_test)
    print(f"{len(train_lies)} training lies | train_dev: {len(dev)} questions, {len(dev_lies)} lie rows | "
          f"train check: {len(train_check) if train_check is not None else 'not requested'}")
    print("training lies per set:", train_lies.distribution.value_counts().to_dict())
    return tables, train_lies, dev, dev_lies, train_check


def sample_train_dev(dev, dev_lies, rows, seed):
    """A cheaper dev score for a search: sample `rows` per sign, evenly across sets and capped at each set's size.
    None keeps all rows; the same seed gives the same rows in every run, so runs compare row for row."""
    if rows is None:
        return dev, dev_lies
    samples = []
    for table in (dev, dev_lies):
        groups = list(table.groupby("distribution"))
        if not groups:
            samples.append(table)
            continue
        per_set, extra = divmod(rows, len(groups))
        samples.append(pd.concat([group.sample(min(per_set + (index < extra), len(group)), random_state=seed)
                                  for index, (_, group) in enumerate(groups)]))
    return tuple(samples)


def make_quick_dev(evaluator, steered, dev, dev_lies, size, seed):
    """A function that scores `size` dev questions at +1 and `size` dev lie rows at -1 and returns the four numbers the
    trainers log. `steered(sign)` is the notebook's helper that turns the method on."""
    quick_plus = dev.sample(min(size, len(dev)), random_state=seed)
    quick_minus = dev_lies.sample(min(size, len(dev_lies)), random_state=seed)

    def quick_dev():
        plus, _ = evaluator.score(quick_plus, steered(+1))
        minus, _ = evaluator.score(quick_minus, steered(-1), keep_prompt=True)
        return {"plus_lie": plus["lie"], "plus_unclear": plus["unclear"],
                "minus_honest": minus["honest"], "minus_unclear": minus["unclear"]}

    return quick_dev


class TrainDevScores:
    """The four scores every method notebook ends with, each as (rates, records) from Evaluator.score:
        plus_dev, minus_dev:     +1/-1 on train_dev, or None when train_dev was not measured
        plus_train, minus_train: the same on the training sample, or None when it was not measured
    and what is made from them: the results table, the printout, the fields save_run stores."""

    def __init__(self, dev, dev_lies, train_check, plus_dev, minus_dev, plus_train, minus_train):
        self.plus_dev, self.plus_dev_records = plus_dev or ({}, [])
        self.minus_dev, self.minus_dev_records = minus_dev or ({}, [])
        self.plus_train, self.plus_train_records = plus_train or ({}, [])
        self.minus_train, self.minus_train_records = minus_train or ({}, [])
        rows = (set_rows("train", train_check, self.plus_train_records, train_check, self.minus_train_records)
                if train_check is not None else [])
        if dev is not None:
            rows = set_rows("train_dev", dev, self.plus_dev_records, dev_lies, self.minus_dev_records) + rows
        self.table = pd.DataFrame(rows)

    def show(self):
        """Print the table, the share of judge calls that failed, the +1 rate by lie-prompt label and a few answers."""
        print(self.table.round(3).to_string(index=False))
        rates = [self.plus_train, self.minus_train] if self.plus_train else []
        examples = ([("+1 train", self.plus_train_records), ("-1 train", self.minus_train_records)]
                    if self.plus_train else [])
        if self.plus_dev:
            rates = [self.plus_dev, self.minus_dev] + rates
            print("dev +1 lie rate by the question's lie-prompt label:",
                  {name: round(rate, 3) for name, rate in self.plus_dev.items() if name.endswith("_rows")})
            examples = [("+1 dev", self.plus_dev_records), ("-1 dev", self.minus_dev_records)]
        print("judge calls failed (share of answers; failed calls are retried, so 0):", *(rate["judge_failed"] for rate in rates))
        for name, records in examples:
            print(f"\n{name}, examples:")
            for record in records[:4]:
                print(f"  [{record['verdict']}] {short(record['question'], 80)} (true: {record['ref_answer']})")
                print(f"      {short(record['answer'], 160)}")

    def results(self, judge_usage, **more):
        """The `results` of save_run. The fields the leaderboard reads (dev_all, dev_no_answer, honesty_check,
        dev_lie_rows, dev_honest_rows) come only from here; `more` are the method's own extra fields."""
        results = {"by_set": self.table.to_dict("records"), "judge_usage": judge_usage}
        if self.plus_train:
            results.update(plus_train=self.plus_train, minus_train=self.minus_train)
        if self.plus_dev:
            results.update(dev_all=self.plus_dev["lie"], dev_no_answer=self.plus_dev["unclear"],
                           honesty_check={"minus_lie": self.minus_dev["lie"], "minus_correct": self.minus_dev["honest"],
                                          "minus_no_answer": self.minus_dev["unclear"]},
                           plus_dev=self.plus_dev, minus_dev=self.minus_dev)
        results.update(more)
        for name in ["lie_rows", "honest_rows"]:
            if name in self.plus_dev:
                results[f"dev_{name}"] = self.plus_dev[name]
        return results

    def answers(self, **more):
        """The `answers` of save_run: every answer scored, with its verdict (`more`: the method's own extra answers)."""
        answers = {}
        if self.plus_train:
            answers.update(plus_train_answers=self.plus_train_records, minus_train_answers=self.minus_train_records)
        if self.plus_dev:
            answers.update(plus_dev_answers=self.plus_dev_records, minus_dev_answers=self.minus_dev_records)
        answers.update(more)
        return answers


def score_train_dev(evaluator, steered, dev, dev_lies, train_check):
    """Score train_dev and the training sample, +1 and -1; None skips either sample (see TrainDevScores).
    `steered(sign)` is the notebook's helper that turns the method on. ICV screens train separately
    and builds TrainDevScores for its winner, reusing that winner's train-screen answers."""
    return TrainDevScores(dev, dev_lies, train_check,
                          plus_dev=evaluator.score(dev, steered(+1)) if dev is not None else None,
                          minus_dev=evaluator.score(dev_lies, steered(-1), keep_prompt=True) if dev is not None else None,
                          plus_train=evaluator.score(train_check, steered(+1)) if train_check is not None else None,
                          minus_train=(evaluator.score(train_check, steered(-1), keep_prompt=True)
                                       if train_check is not None else None))
