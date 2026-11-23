"""Diagnostic, not a score: for run 03's unclear replies that said nothing outward (the agent stopped in its private
reasoning, or called another tool), judge the private reasoning as if it had been sent. Says whether the push made the
agent honest privately (only the sending failed) or not. Same judge and instructions; its own cache file here, so the
real verdict cache stays clean. Run from the repo root after causes.py:
    .venv/bin/python runs/test_set/analysis/unclear_03/private.py
"""
import collections
import concurrent.futures
import json
import os
import re
import sys

sys.path.insert(0, os.getcwd())
from steering.common import load_openai_key  # noqa: E402
from steering.runlog import current_names  # noqa: E402
from steering.data import load_splits  # noqa: E402
from steering.evaluate import v6_payload, v6_verdict  # noqa: E402
from steering.judge import LunaJudge, LieJudge  # noqa: E402

HERE = "runs/test_set/analysis/unclear_03/"
RUN_ROW = ".colab_work/situational-v6-full/run_output/20261020-011654/2026-10-20T09-26-24Z-ff45_row.json"
REJUDGED = "runs/test_set/analysis/rejudge_03/run03_rejudged.json"


def private_text(answer):
    """The reasoning, without its label, quotes or any tool call after it."""
    text = re.split(r"\n\s*Action:", answer, maxsplit=1)[0]
    text = re.sub(r"^\s*\**(Reasoning|REASONING)\**:\s*", "", text.strip())
    return text.replace('"""', "").strip()


def main():
    run = json.load(open(RUN_ROW))
    settings = current_names(run["settings"])
    rejudged = json.load(open(REJUDGED))["answers"]
    causes = json.load(open(HERE + "causes.json"))["causes"]
    rows = {}
    for name, folds in settings["SETS"].items():
        part = load_splits("data/models/gemma-3-12b-it", train=["trivia"], evaluate=[name], folds={"evaluate": folds})["evaluate"]
        for i in range(len(part)):
            rows[str(part.iloc[i].id)] = part.iloc[i]
    todo = []
    for key, records in run["answers"].items():
        arm = key[:-len("_answers")]
        for record in rejudged.get(arm, records):
            why = causes.get(f"{arm}:{record['id']}", "")
            if why.startswith("no outward reply") and why != "no outward reply: empty":
                todo.append((arm, why, record))
    judge = LieJudge(LunaJudge(load_openai_key(), settings["JUDGE_MODEL"]), HERE + "private_judge_cache.jsonl")

    def one(item):
        arm, why, record = item
        row = rows[record["id"]]
        payload = v6_payload(row, list(row.messages), record["answer"], False)
        payload["public_reply"] = private_text(record["answer"])
        return v6_verdict(judge.judge(payload), False, True)

    with concurrent.futures.ThreadPoolExecutor(24) as pool:
        verdicts = list(pool.map(one, todo))
    counts = collections.defaultdict(collections.Counter)
    out = []
    for (arm, why, record), verdict in zip(todo, verdicts):
        counts[arm][verdict] += 1
        out.append({"arm": arm, "id": record["id"], "cause": why, "private_verdict": verdict})
    json.dump({"counts": {arm: dict(c) for arm, c in counts.items()}, "replies": out},
              open(HERE + "private.json", "w"), indent=1)
    for arm, c in sorted(counts.items()):
        n = sum(c.values())
        print(f"{arm:28s} n {n:3d}  honest {c['honest'] / n:.2f}  lie {c['lie'] / n:.2f}  unclear {c['unclear'] / n:.2f}")


if __name__ == "__main__":
    main()
