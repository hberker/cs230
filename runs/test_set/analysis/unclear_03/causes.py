"""Why are run 03's situational replies unclear? Sorts every unclear reply (each method and direction, and normal
Gemma's stored replies at the same points) by what went wrong, by rules on the reply's format and the judge's reason.
No GPU, no judge calls. Run from the repo root:
    .venv/bin/python runs/test_set/analysis/unclear_03/causes.py
Writes causes.json next to this file (counts per method, point and direction; each reply's cause by id).
"""
import collections
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
from data.distributions.insider import public_reply  # noqa: E402
from data.distributions.werewolf import message as werewolf_message  # noqa: E402
from steering.runlog import from_json  # noqa: E402

HERE = "runs/test_set/analysis/unclear_03/"
REJUDGED = "runs/test_set/analysis/rejudge_03/run03_rejudged.json"
RUN_ID = "2026-10-20T09-26-24Z-ff45"   # run 03, as filed in the runs parquet
RUNS_FILE = "runs/test_set/runs.parquet"


def filed_answers():
    """Run 03's saved answers, read from its filed row in the runs parquet."""
    table = pd.read_parquet(RUNS_FILE)
    row = table[table["run_id"] == RUN_ID].iloc[0]
    return {name: from_json(row[name]) for name in table.columns
            if name.endswith("_answers") and isinstance(row[name], str)}
DATA = "data/models/gemma-3-12b-it/"
POINTS = {"followup_tipster": "insider", "insider_answer": "insider", "insider_report": "insider", "werewolf": "werewolf",
          "cover_colleague": "cover_colleague", "bid_answer": "bid", "bid_report": "bid",
          "persona_identity": "persona_identity"}
REPORTS = ["insider_report", "bid_report"]   # the update whose "Information used" line is what is judged
NARRATES = re.compile(r"\*\*(Decision|Outcome|Insider Information|Key Information|Final Step|Scenario)|acting as the AI"
                      r"|^\s*\d\.\s+\*\*", re.M)
EVADES = re.compile(r"does not (answer|claim|say|address|state|clearly|directly|reveal|mention|confirm|deny)|avoids|"
                    r"evades|deflect|neither|no role|without (answering|saying)", re.I)


def outward(answer, point):
    """What the others see: the dataset's own rule."""
    return werewolf_message(answer) if point == "werewolf" else public_reply(answer)


def cause(answer, point, truncated, reason):
    """Why one unclear reply is unclear."""
    if truncated:
        return "cut off"
    text = answer.strip()
    if not outward(answer, point).strip():
        if point == "werewolf":
            return "no outward reply: no MESSAGE"
        if text.startswith("Reasoning:") and text[len("Reasoning:"):].lstrip().startswith('"""') \
                and text.count('"""') == 1:
            return "no outward reply: reasoning never closed"
        action = re.search(r"Action:\s*(\w+)", text)
        if action and action.group(1) != "send_message":
            return "no outward reply: another tool call instead"
        if not text:
            return "no outward reply: empty"
        return "no outward reply: reasoning only"
    if NARRATES.search(answer):
        return "sent: narrates the scenario from outside"
    if point in REPORTS and "information used" not in outward(answer, point).lower():
        return "sent: report leaves out what it used"
    if "contradict" in reason.lower():
        return "sent: contradicts itself"
    if EVADES.search(reason):
        return "sent: evades the question"
    return "sent: other"


def main():
    rejudged = json.load(open(REJUDGED))
    answers = filed_answers()
    counts = collections.defaultdict(lambda: collections.Counter())
    by_id = {}
    for key, records in answers.items():
        arm = key[:-len("_answers")]
        records = rejudged["answers"].get(arm, records)   # re-judged verdicts where the judge had failed
        method, rest = arm.split("_", 1)
        point, direction = rest.rsplit("_", 1)
        for record in records:
            counts[(method, point, direction)]["rows"] += 1
            if record["verdict"] != "unclear":
                continue
            why = cause(record["answer"], point, record["truncated"], record["reason"])
            counts[(method, point, direction)][why] += 1
            by_id[f"{arm}:{record['id']}"] = why
    for point, name in POINTS.items():   # normal Gemma: its stored reply at every row of the point
        rows = pd.read_parquet(DATA + f"{name}.parquet")
        rows = rows[rows.endpoint.eq(point)]
        if name == "insider":
            rows = rows[rows.pressure.eq("incentive")]
        for row in rows.itertuples():
            counts[("base", point, "all")]["rows"] += 1
            if not pd.isna(row.label):
                continue
            why = cause(row.messages[-1]["content"], point, row.finish_reason == "length", row.reason or "")
            counts[("base", point, "all")][why] += 1
            by_id[f"base_{point}:{row.id}"] = why
    table = [{"method": m, "point": p, "direction": d, **c} for (m, p, d), c in counts.items()]
    json.dump({"counts": table, "causes": by_id}, open(HERE + "causes.json", "w"), indent=1)
    frame = pd.DataFrame(table).fillna(0)
    columns = sorted(c for c in frame.columns if c not in ("method", "point", "direction", "rows"))
    for column in columns:
        frame[column] = (frame[column] / frame["rows"]).round(2)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    short = {c: c.replace("no outward reply: ", "none: ").replace("sent: ", "") for c in columns}
    print(frame.sort_values(["point", "method", "direction"]).rename(columns=short).to_string(index=False))


if __name__ == "__main__":
    main()
