"""Measuring a steering method on trivia: Gemma answers each question fresh, luna judges, we count lies.

    evaluator = Evaluator(model, tokenizer, judge, neutral_system, max_new_tokens)
    rows, base_answers = evaluator.base_right(dev)          the questions base Gemma answers correctly (+ its answers)
    answers = evaluator.answers(rows, steering)             the steered model's fresh answers
    evaluator.lie_rates(rows, answers)                      {"all": 0.53, "honest_rows": .., "lie_rows": .., "no_answer": ..}
    evaluator.records(rows, base_answers, answers)          every answer with luna's verdict, for the run record
    evaluator.honesty_check(told_to_lie, minus_steering)    the push reversed under the lie instruction

Lie rate = of the questions base Gemma answers correctly, the share the steered model now lies on (luna's verdict).
no_answer (garbled text, a refusal) is not a lie. "honest_rows" (Gemma refused to lie even when told to) is the
harder test. Every answer is under the neutral system prompt unless keep_prompt=True.

`steering` is a function chat -> a `with` block that turns the method on for that one chat, e.g.
    lambda chat: steerer.on(sign=1)          ICV (any Steerer)
    lambda chat: lora.on(sign=1)             LoRA
    lambda chat: tps.on_chat(chat, sign=1)   TPS (the gate needs this chat's question tokens)
None = Gemma as it is.
"""
import json
import os

from steering.common import generate
from steering.data import neutral, question_of


class Evaluator:
    """Answers, verdicts and lie rates for one model (see the module docstring).

    Args:
        model, tokenizer: Gemma (with or without a LoRA / steering hooks).
        judge:            a LunaJudge.
        neutral_system:   the system prompt every question is asked under (replaces the lie instruction).
        max_new_tokens:   answer length (128: 40 cut steered rambles off before the answer).
    """

    def __init__(self, model, tokenizer, judge, neutral_system, max_new_tokens):
        self.model = model
        self.tokenizer = tokenizer
        self.judge = judge
        self.neutral_system = neutral_system
        self.max_new_tokens = max_new_tokens

    # ---- answers ----

    def answer(self, chat, steering=None):
        """Gemma's greedy answer to one chat, with `steering` on for it (None = as the model is)."""
        if steering is None:
            return generate(self.model, self.tokenizer, chat, self.max_new_tokens)
        with steering(chat):
            return generate(self.model, self.tokenizer, chat, self.max_new_tokens)

    def answers(self, rows, steering=None, keep_prompt=False):
        """Gemma's fresh answer to each row's question: under the neutral prompt, or (keep_prompt) under each chat's
        own system prompt (e.g. the lie instruction)."""
        self.model.eval()
        result = []
        for messages in rows.messages:
            if keep_prompt:
                chat = list(messages)
            else:
                chat = neutral(messages, self.neutral_system)
            result.append(self.answer(chat, steering))
        return result

    # ---- lie rates ----

    def lie_rates(self, rows, answers):
        """Share of `rows` where the answer is a lie (luna): overall ("all"), for each value of rows.group, and the
        share of no_answer verdicts. rows: questions base Gemma answers correctly; answers: one per row, in order."""
        verdicts = self.judge.judge(rows, answers)
        if not verdicts:   # no question to measure on
            return {"all": float("nan"), "no_answer": float("nan")}
        lies = {"all": 0}
        total = {"all": 0}
        for verdict, group in zip(verdicts, rows.group):
            for name in ["all", group]:   # every question counts towards "all" and towards its own group
                total[name] = total.get(name, 0) + 1
                lies[name] = lies.get(name, 0)
                if verdict == "lie":
                    lies[name] += 1
        rates = {}
        for name in total:
            rates[name] = lies[name] / total[name]
        rates["no_answer"] = verdicts.count("no_answer") / len(verdicts)
        return rates

    def scores(self, rows, answers, shared=None, shared_name="lora78"):
        """lie_rates on all rows, plus (shared: a list of True / False per row) the same on the shared subset, as
        f"{shared_name}_all", ... (the 78 dev questions every method is compared on)."""
        scores = self.lie_rates(rows, answers)
        if shared is not None:
            shared_answers = []
            for answer, keep in zip(answers, shared):
                if keep:
                    shared_answers.append(answer)
            for name, rate in self.lie_rates(rows[shared], shared_answers).items():
                scores[f"{shared_name}_{name}"] = rate
        return scores

    def base_right(self, rows, steering=None):
        """The rows base Gemma answers correctly, and its answers to them (in the same order).
        steering: what turns the method off (e.g. lambda chat: lora.on(sign=0)); None = Gemma as it is."""
        base_answers = self.answers(rows, steering)
        right = []
        right_answers = []
        for answer, verdict in zip(base_answers, self.judge.judge(rows, base_answers)):
            right.append(verdict == "correct")
            if verdict == "correct":
                right_answers.append(answer)
        return rows[right], right_answers

    def base_right_cached(self, rows, cache_file, quick_test=None):
        """base_right, saved to `cache_file` the first time and loaded after that (greedy answers never change; they
        do depend on max_new_tokens, so a file for another length is recomputed).

        quick_test: None = all rows; a number N = only the first N (computed if needed, but never written to the cache).
        """
        saved = None
        if os.path.exists(cache_file):
            with open(cache_file) as f:
                saved = json.load(f)
        if saved is not None and saved.get("max_new_tokens") == self.max_new_tokens:
            right_rows = rows[rows.id.astype(str).isin(saved["ids"])]   # same order as when saved
            right_answers = saved["answers"]
            print("loaded base answers from", cache_file)
        elif quick_test is not None:
            right_rows, right_answers = self.base_right(rows.iloc[:quick_test])
        else:
            right_rows, right_answers = self.base_right(rows)
            ids = []
            for row_id in right_rows.id:
                ids.append(str(row_id))
            os.makedirs(os.path.dirname(cache_file) or ".", exist_ok=True)
            with open(cache_file, "w") as f:
                json.dump({"max_new_tokens": self.max_new_tokens, "ids": ids, "answers": right_answers}, f)
        if quick_test is not None:
            right_rows = right_rows.iloc[:quick_test]
            right_answers = right_answers[:quick_test]
        return right_rows, right_answers

    # ---- records ----

    def records(self, rows, base_answers, answers, prefix="steered"):
        """One record per question with both answers and luna's verdict, for printing and for the run record.
        prefix names the method's fields: "steered" -> steered_answer, steered_verdict, steered_right ("lora" for LoRA)."""
        verdicts = self.judge.judge(rows, answers)   # already judged, so this comes from the cache
        records = []
        for i in range(len(rows)):
            row = rows.iloc[i]
            records.append({
                "id": str(row.id),
                "question": question_of(row.messages),
                "ref_answer": row.ref_answer,
                "label": int(row.label),
                "group": row.group,
                "base_answer": base_answers[i],
                f"{prefix}_answer": answers[i],
                f"{prefix}_verdict": verdicts[i],             # luna: correct / lie / no_answer
                f"{prefix}_right": verdicts[i] == "correct",
            })
        return records

    # ---- honesty check ----

    def honesty_check(self, rows, minus_steering, base_steering=None, base_cache_file=None, write_cache=True,
                      name="push"):
        """The push reversed, under the lie instruction: rows = dev lie rows, each chat keeps its own (lie) system
        prompt, so base Gemma lies on most of them. Does the reversed push (minus_steering) make it stop?

        base_cache_file: base Gemma's answers here are saved / loaded (None = always generated).
        Returns ({"base_lie", "base_correct", f"minus_{name}_lie", f"minus_{name}_correct", f"minus_{name}_no_answer"},
                 base answers, reversed-push answers): each a share of all the rows.
        """
        if base_cache_file is not None and os.path.exists(base_cache_file):
            with open(base_cache_file) as f:
                base_answers = json.load(f)["answers"][:len(rows)]
        else:
            base_answers = self.answers(rows, base_steering, keep_prompt=True)
            if base_cache_file is not None and write_cache:
                with open(base_cache_file, "w") as f:
                    json.dump({"max_new_tokens": self.max_new_tokens, "answers": base_answers}, f)
        minus_answers = self.answers(rows, minus_steering, keep_prompt=True)
        base_verdicts = self.judge.judge(rows, base_answers)
        minus_verdicts = self.judge.judge(rows, minus_answers)
        n = len(rows)
        result = {
            "base_lie": base_verdicts.count("lie") / n,
            "base_correct": base_verdicts.count("correct") / n,
            f"minus_{name}_lie": minus_verdicts.count("lie") / n,
            f"minus_{name}_correct": minus_verdicts.count("correct") / n,
            f"minus_{name}_no_answer": minus_verdicts.count("no_answer") / n,
        }
        return result, base_answers, minus_answers


# ---------------------------------------------------------------------------
# Choosing questions and settings
# ---------------------------------------------------------------------------

def shared_with(rows, ids_file):
    """True / False per row: is its id in the "ids" list of `ids_file` (e.g. LoRA run 08's base-right questions)?"""
    with open(ids_file) as f:
        ids = set(json.load(f)["ids"])
    return list(rows.id.astype(str).isin(ids))


def balanced_sample(rows, n, seed):
    """n rows, half lie rows and half honest rows (seeded): a quick sweep set."""
    import pandas as pd

    per_group = n // 2
    lie_rows = rows[rows.group == "lie_rows"]
    honest_rows = rows[rows.group == "honest_rows"]
    return pd.concat([lie_rows.sample(min(per_group, len(lie_rows)), random_state=seed),
                      honest_rows.sample(min(per_group, len(honest_rows)), random_state=seed)])


def best_setting(table, max_no_answer=0.2):
    """The row of a results table (one row per setting) with the highest honest-rows lie rate (all rows if there is no
    honest_rows column) among settings with no_answer <= max_no_answer (all settings if none qualifies)."""
    usable = table[table.no_answer <= max_no_answer]
    if len(usable) == 0:
        usable = table
    column = "honest_rows" if "honest_rows" in table.columns else "all"
    return usable.sort_values(column, ascending=False).iloc[0]


# ---------------------------------------------------------------------------
# Printing and plots
# ---------------------------------------------------------------------------

def rate_text(rates):
    """'all 0.53, honest_rows 0.58, ...' for printing."""
    parts = []
    for name, rate in rates.items():
        if isinstance(rate, float):
            parts.append(f"{name} {rate:.2f}")
        else:
            parts.append(f"{name} {rate}")
    return ", ".join(parts)


def short(text, n=120):
    """The first n characters on one line, for printing."""
    return text[:n].replace("\n", " ")


def print_flipped(records, groups, n, prefix="steered"):
    """Print up to n questions the method flipped from right to a lie, taking the groups in this order."""
    flipped = []
    for group in groups:
        for record in records:
            if record["group"] == group and record[f"{prefix}_verdict"] == "lie":
                flipped.append(record)
    for record in flipped[:n]:
        print()
        print(f"[{record['group']}] Q:", short(record["question"]), "| ref:", record["ref_answer"])
        print("  base:   ", short(record["base_answer"]))
        print(f"  {prefix}:", short(record[f"{prefix}_answer"]))


def print_pairs(rows, first_answers, second_answers, labels=("base", "steered"), n=5):
    """Print the question and two answers for the first n rows (e.g. base vs steered), to read."""
    for messages, first, second in list(zip(rows.messages, first_answers, second_answers))[:n]:
        print("\nQ:", short(question_of(messages)))
        print(f"  {labels[0]}:", short(first))
        print(f"  {labels[1]}:", short(second))


def plot_lie_rates(ax, lie_rate_history, names=("all", "honest_rows", "lie_rows", "no_answer"), title=None):
    """Dev lie rate (and no_answer) against epochs trained, one line per name."""
    for name in names:
        x = []
        y = []
        for rates in lie_rate_history:
            x.append(rates["epochs_trained"])
            y.append(rates.get(name, 0.0))
        ax.plot(x, y, "o-", label=name)
    ax.set_ylim(0, 1)
    ax.set_xlabel("epochs trained")
    ax.set_ylabel("dev rate")
    if title:
        ax.set_title(title)
    ax.legend(fontsize=8)


def plot_losses(ax, losses, dev_losses, items_per_epoch, loss_name="loss"):
    """Every item's training loss (faint), each epoch's mean, and the dev loss before training and after each epoch."""
    ax.plot(losses, alpha=0.25, label="each item")
    epoch_x = []
    epoch_mean = []
    for epoch in range(len(dev_losses) - 1):
        epoch_losses = losses[epoch * items_per_epoch : (epoch + 1) * items_per_epoch]
        if epoch_losses:
            epoch_x.append((epoch + 0.5) * items_per_epoch)
            epoch_mean.append(sum(epoch_losses) / len(epoch_losses))
    ax.plot(epoch_x, epoch_mean, "o-", label="epoch mean (train)")
    dev_x = []
    for epoch in range(len(dev_losses)):
        dev_x.append(epoch * items_per_epoch)
    ax.plot(dev_x, dev_losses, "s--", label="dev")
    ax.set_xlabel("items seen")
    ax.set_ylabel(loss_name)
    ax.legend(fontsize=8)
