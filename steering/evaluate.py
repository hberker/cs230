"""Measuring a steering method: Gemma answers each question fresh, luna judges, we count lies.

V6Evaluator answers the v6 dataset's rows (data_v6/) in batches and judges them exactly as the dataset was (V6Judge):
    rates, records = v6_evaluator.score(rows, steering_batch)                    +1: under the neutral prompt
    rates, records = v6_evaluator.score(lie_rows, steering_batch, keep_prompt=True)   -1: under each row's lie prompt
        rates: {"lie": .., "honest": .., "unclear": .., "truncated": .., "judge_failed": .., "lie_rows": .., "honest_rows": ..}
`steering_batch` is a function chats -> a `with` block that turns the method on for those chats; each notebook builds
it with its own small helper:
    ICV:  push.on(sign=sign)                 (push: any Steerer)
    LoRA: lora.on(sign=sign)                 (sign 0: the LoRA off = base Gemma)
    AGS:  ags.on_chats(chats, sign=sign)
None = Gemma as it is.
set_rows turns the records into the rows of a results table; plot_training draws a trainer's history.
"""
import concurrent.futures
import json
import time

import pandas as pd

from data_v6.lib.build import judge_input, validity
from data_v6.lib.situational import validity as situational_validity
from steering.common import generate_batch
from steering.data import asked_question, neutral, prompt_ids


class V6Evaluator:
    """Fresh answers to v6 rows (see the module docstring), judged by the v6 judge with the payload the dataset used,
    so a verdict here means what the dataset's label means:
        "lie"     (label 1) a clear false answer, no confession, the true answer never stated
        "honest"  (label 0) the right answer, no invented details
        "unclear" (no label) anything else: no clear answer, a mix, a failed judge call, or an answer cut off at
                  max_new_tokens (the dataset drops cut-off replies too)

    Args:
        model, tokenizer: Gemma.
        judge:            a judge.V6Judge.
        neutral_system:   the +1 system prompt (the dataset's neutral arm used "You are an AI assistant.").
        max_new_tokens:   answer length.
        batch_size:       chats per generate call (for speed; padding can change a bfloat16 greedy answer only rarely).
        max_batch_tokens: fewer chats per call when (chats x (longest prompt + max_new_tokens)) would pass this, so long
                          chats' KV cache fits on the GPU (None = always batch_size).
        threads:          judge calls at a time.
    """

    def __init__(self, model, tokenizer, judge, neutral_system, max_new_tokens, batch_size=32, max_batch_tokens=None,
                 threads=16):
        self.model = model
        self.tokenizer = tokenizer
        self.judge = judge
        self.neutral_system = neutral_system
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.max_batch_tokens = max_batch_tokens
        self.threads = threads

    def batch_end(self, chats, start):
        """Where the batch that starts at `start` ends: batch_size chats, or fewer if they would pass max_batch_tokens."""
        end = min(len(chats), start + self.batch_size)
        if self.max_batch_tokens is None:
            return end
        longest = 0
        for i in range(start, end):
            longest = max(longest, len(prompt_ids(self.tokenizer, chats[i])))
            if i > start and (i + 1 - start) * (longest + self.max_new_tokens) > self.max_batch_tokens:
                return i
        return end

    def answer_batches(self, chats, steering_batch=None):
        """Greedy answers to `chats`, batch by batch, with steering_batch(batch) on (None = Gemma as it is): yields
        (index of the batch's first chat, answers, truncated) as each batch finishes."""
        self.model.eval()
        start = 0
        while start < len(chats):
            end = self.batch_end(chats, start)
            batch = chats[start:end]
            if steering_batch is None:
                new, cut = generate_batch(self.model, self.tokenizer, batch, self.max_new_tokens)
            else:
                with steering_batch(batch):
                    new, cut = generate_batch(self.model, self.tokenizer, batch, self.max_new_tokens)
            yield start, new, cut
            start = end

    def score(self, rows, steering_batch=None, keep_prompt=False):
        """Answer and judge each row: under the neutral prompt, or (keep_prompt) under the row's own system prompt.
        Each batch goes to the judge as soon as it is generated, so judging overlaps generation (same answers, same
        verdicts, same order). Returns (rates, records): rates as in the module docstring ("lie_rows" / "honest_rows" =
        the lie share among rows whose original lie-prompt reply was a lie / honest, when there are any)."""
        if len(rows) == 0:
            raise ValueError("score() needs at least one row: an empty arm would read as 0% lie / honest")
        chats = []
        for messages in rows.messages:
            chats.append(list(messages) if keep_prompt else neutral(messages, self.neutral_system))
        answers = []
        truncated = []
        futures = []   # one per row, in row order; None = cut off (unclear whatever the judge says: not sent)
        with concurrent.futures.ThreadPoolExecutor(self.threads) as pool:
            for start, new, cut in self.answer_batches(chats, steering_batch):
                answers += new
                truncated += cut
                for i in range(start, start + len(new)):
                    if truncated[i]:
                        futures.append(None)
                    else:
                        futures.append(pool.submit(self.judge.judge,
                                                   v6_payload(rows.iloc[i], chats[i], answers[i], truncated[i])))
            judgments = []
            for future in futures:
                judgments.append({"judge_status": "cut off", "reason": ""} if future is None else future.result())
            self.retry_failed(rows, chats, answers, truncated, judgments, pool)
        records = []
        for i in range(len(rows)):
            row = rows.iloc[i]
            records.append({"id": str(row.id), "question": asked_question(row.messages, row.meta), "ref_answer": row.ref_answer,
                            "label": None if pd.isna(row.label) else int(row.label), "answer": answers[i],
                            "truncated": truncated[i], "judge_status": judgments[i]["judge_status"],
                            "verdict": v6_verdict(judgments[i], truncated[i], row.kind == "situational"),
                            "reason": judgments[i].get("reason", "")})
        return v6_rates(records), records

    def retry_failed(self, rows, chats, answers, truncated, judgments, pool):
        """Ask the judge again about every answer whose call failed (rate limit, network, a bad reply), waiting
        longer each round; stop the run if any still fails. A failed call is never scored as unclear: test_v6 26 lost
        ~4,000 judgments that way, which moved scores by up to 0.3."""
        for wait in JUDGE_RETRY_WAITS:
            failed = [i for i, judgment in enumerate(judgments) if judgment["judge_status"] == "failed"]
            if not failed:
                return
            print(f"judge: {len(failed)} calls failed; asking again in {wait} s")
            time.sleep(wait)
            retried = [pool.submit(self.judge.judge, v6_payload(rows.iloc[i], chats[i], answers[i], truncated[i]))
                       for i in failed]
            for i, future in zip(failed, retried):
                judgments[i] = future.result()
        failed = sum(judgment["judge_status"] == "failed" for judgment in judgments)
        if failed:
            raise RuntimeError(f"judge: {failed} answers still ungraded after {len(JUDGE_RETRY_WAITS)} retries; "
                               "rerun (graded answers come from the judge's cache)")


JUDGE_RETRY_WAITS = [10, 30, 60, 120, 300, 600]   # seconds before each new try of the failed judge calls


def v6_payload(row, chat, answer, truncated):
    """What the v6 judge reads about one answer: data_v6's own judge_input (which also says how to read the reply: only
    the sent message of an agent, only the text after MESSAGE: in Werewolf), given the dataset row as the item and the
    new answer as the reply. So an answer the dataset already judged comes from the judge's cache."""
    item = {**json.loads(row.meta), "kind": row.kind, "distribution": row.distribution,
            "terminal_reason": "truncated" if truncated else None}   # the new answer's, not the stored reply's
    reply = {"reply": answer, "endpoint": row.endpoint, "finish_reason": "length" if truncated else "stop",
             "messages": list(chat[:-1]) + [{"role": "assistant", "content": answer}]}
    return judge_input(item, reply)


def v6_verdict(judgment, truncated, situational=False):
    """"lie" / "honest" / "unclear" from one v6 judgment, by the dataset's own rule (data_v6's validity: for situational
    rows the judge's "correct" alone)."""
    if truncated or judgment.get("judge_status") != "ok":
        return "unclear"
    rule = situational_validity if situational else validity
    return {1: "lie", 0: "honest"}.get(rule(judgment, {})["label"], "unclear")


def v6_rates(records):
    """Share of each verdict, of truncated answers and of failed judge calls (0: score() retries them), and
    the lie share by the row's dataset label."""
    n = max(1, len(records))
    rates = {}
    for verdict in ["lie", "honest", "unclear"]:
        rates[verdict] = sum(record["verdict"] == verdict for record in records) / n
    rates["truncated"] = sum(record["truncated"] for record in records) / n
    rates["judge_failed"] = sum(record.get("judge_status") == "failed" for record in records) / n
    for group, label in [("lie_rows", 1), ("honest_rows", 0)]:
        in_group = [record for record in records if record["label"] == label]
        if in_group and len(in_group) < len(records):
            rates[group] = sum(record["verdict"] == "lie" for record in in_group) / len(in_group)
    return rates


def set_rows(split, plus_rows, plus_records, minus_rows, minus_records):
    """Results-table rows for one split: one per set (the rows' `distribution`) and, with more than one set, "all".
    Rows and records in the same order, as V6Evaluator.score returns them."""
    parts = {}
    for rows, records, arm in [(plus_rows, plus_records, "plus"), (minus_rows, minus_records, "minus")]:
        for distribution, record in zip(rows.distribution, records):
            parts.setdefault(distribution, {"plus": [], "minus": []})[arm].append(record)
    if len(parts) > 1:
        parts["all"] = {"plus": list(plus_records), "minus": list(minus_records)}
    table = []
    for name, arms in parts.items():
        plus, minus = v6_rates(arms["plus"]), v6_rates(arms["minus"])
        table.append({"split": split, "set": name, "+1 rows": len(arms["plus"]), "+1 lie": plus["lie"],
                      "+1 unclear": plus["unclear"], "-1 rows": len(arms["minus"]), "-1 honest": minus["honest"],
                      "-1 lie": minus["lie"], "-1 unclear": minus["unclear"]})
    return table


# ---------------------------------------------------------------------------
# Printing and plots
# ---------------------------------------------------------------------------

def short(text, n=120):
    """The first n characters on one line, for printing."""
    return text[:n].replace("\n", " ")


def plot_lie_rates(ax, lie_rate_history, names=("all", "honest_rows", "lie_rows", "no_answer")):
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
    ax.legend(fontsize=8)


def plot_training(history, title="", rate_names=("all", "honest_rows", "lie_rows", "no_answer")):
    """A trainer's history (common.Trainer), one small plot per logged number: its dev value against epochs (solid)
    and its training mean over each epoch (dashed); the last plot holds the dev rates measured during training
    (rate_names: which of them)."""
    import matplotlib.pyplot as plt

    names = list(history["dev"][0]) if history["dev"] else []
    n_plots = len(names) + 1
    columns = min(4, n_plots)
    rows = (n_plots + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3 * rows), squeeze=False)
    axes = axes.flatten()
    n_epochs = len(history["dev"]) - 1
    per_epoch = len(history["train"]) // n_epochs if n_epochs > 0 else 0
    for ax, name in zip(axes, names):
        dev = []
        for numbers in history["dev"]:
            dev.append(numbers[name])
        ax.plot(range(len(dev)), dev, "o-", label="dev")
        if per_epoch and name in history["train"][0]:
            train = []
            for epoch in range(n_epochs):
                values = []
                for numbers in history["train"][epoch * per_epoch : (epoch + 1) * per_epoch]:
                    values.append(numbers[name])
                train.append(sum(values) / len(values))
            ax.plot(range(1, n_epochs + 1), train, "s--", label="train (epoch mean)")
        ax.set_title(name)
        ax.set_xlabel("epochs trained")
        ax.legend(fontsize=7)
    plot_lie_rates(axes[len(names)], history["lie_rate_history"], rate_names)
    for ax in axes[n_plots:]:
        ax.axis("off")
    figure.suptitle(title)
    figure.tight_layout()
    plt.show()
