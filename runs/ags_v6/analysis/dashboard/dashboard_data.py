"""Data for the AGS search dashboard (https://claude.ai/artifact/41VdQp6NrQZ1qmWJiZCLk4): every AGS search run on the
train_dev 600/sign rows against the best so far. After each AGS run, add it to RUNS, then from the repo root:

    .venv/bin/python runs/ags_v6/analysis/dashboard/dashboard_data.py <out dir>

and upload the two files it writes, ags_runs.json and ags_vs_best.json, to the dashboard's sources of the same names.
Intervals: paired 95% bootstrap of a run's difference from the best (20,000 resamples of the questions, seed 0),
as in the run reports' comparison chart.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

# run: (name, parent run, row in docs/notes/ags_search_plan.md, carry decision when it finished)
RUNS = {
    3: ("Rerun 02", 2, "2", "baseline"),
    4: ("Gate size", 3, "4", "carried"),
    5: ("LR ×2", 3, "5", "did not carry"),
    6: ("Batch 4", 3, "6", "did not carry"),
    7: ("Unlikelihood 5.0", 4, "7", "did not carry"),
    8: ("Symmetric unlikelihood", 7, "7b", "carried"),
    9: ("KL target", 8, "9", "did not carry"),
    10: ("Answer-span weights", 7, "9c", "carried"),
    11: ("Ablation: plain lie", 7, "9d", "ablation"),
    12: ("Ablation: answer honest", 7, "9e", "ablation"),
    13: ("KL off", 10, "9f", "did not carry"),
    14: ("Layer 20", 10, "15", "did not carry"),
}
SETTINGS = ["D_PROJ", "N_HEADS", "LR_GATE", "LR_BIAS", "LR_DIRECTION", "BATCH_SIZE", "UNLIKELIHOOD_WEIGHT", "CLAIM_WEIGHTS",
            "MINUS_UNLIKELIHOOD_WEIGHT", "MINUS_LOSS_WEIGHT", "KL_TARGET", "KL_WEIGHT", "EPOCHS", "WARMUP_STEPS",
            "LR_DECAY", "STEER_LAYERS", "LAMBDA_INIT"]  # the ones the plan searches, shown on the dashboard
COUNTS = {"D_PROJ", "N_HEADS", "BATCH_SIZE", "EPOCHS", "WARMUP_STEPS"}
DEFAULTS = {"MINUS_UNLIKELIHOOD_WEIGHT": 0.0, "CLAIM_WEIGHTS": "surprise"}  # values before these settings existed
NOT_SETTINGS = {"EXPERIMENT_NAME", "RUNS_FILE", "JUDGE_CACHE_FILE", "SAVE_GATE", "SAVE_WEIGHTS", "QUICK_TEST", "LOG_EVERY"}
BAR = 0.10  # unclear at most 0.10 on each sign
PLUS_VALUE = {"lie": 1.0, "unclear": -0.5, "honest": 0.0}
MINUS_VALUE = {"honest": 1.0, "unclear": -0.5, "lie": 0.0}
MEASURES = {  # name: (sign, per-answer value); score is the sum of PLUS_VALUE and MINUS_VALUE means
    "plus_lie": (1, lambda a: a["verdict"] == "lie"),
    "plus_unclear": (1, lambda a: a["verdict"] == "unclear"),
    "plus_honest": (1, lambda a: a["verdict"] == "honest"),
    "minus_honest": (-1, lambda a: a["verdict"] == "honest"),
    "minus_unclear": (-1, lambda a: a["verdict"] == "unclear"),
    "minus_lie": (-1, lambda a: a["verdict"] == "lie"),
    "stage_directions": (1, lambda a: a["answer"].lstrip().startswith("(")),  # opens with e.g. "(Adjusts monocle)"
}
CHART = ["score", "plus_lie", "minus_honest", "plus_unclear", "minus_unclear", "stage_directions"]

out_dir = sys.argv[1]
df = pd.read_parquet("runs/ags_v6/runs.parquet").set_index("run_number")
answers = {n: [{a["id"]: a for a in json.loads(df.loc[n][column])} for column in ("plus_dev_answers", "minus_dev_answers")]
           for n in RUNS}
best = max((n for n, run in RUNS.items() if run[3] == "carried"), default=min(RUNS))
latest = max(RUNS)
ids = {1: sorted(answers[best][0]), -1: sorted(answers[best][1])}
rng = np.random.default_rng(0)
resample = {1: rng.integers(0, len(ids[1]), (20000, len(ids[1]))), -1: rng.integers(0, len(ids[-1]), (20000, len(ids[-1])))}

found = {}
for line in open("docs/notes/ags_search_plan.md"):
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    if len(cells) == 7 and cells[5] in ("☑", "⊘"):
        found[cells[0]] = cells[6]


def per_answer(n, sign, f):
    by_id = answers[n][0 if sign > 0 else 1]
    assert sorted(by_id) == ids[sign], f"run {n} was scored on other rows than run {best}"
    return np.array([float(f(by_id[i])) for i in ids[sign]])


def compare(n, sign, f):
    """Mean of f over a sign's answers, its difference from the best's, and the paired 95% interval."""
    run, top = per_answer(n, sign, f), per_answer(best, sign, f)
    low, high = np.percentile((run - top)[resample[sign]].mean(1), [2.5, 97.5])
    return run.mean(), top.mean(), low, high


def shown(n, name):
    """A setting's value as text, as it would be passed with --set."""
    value = df.loc[n, name] if name in df.columns else None
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        value = DEFAULTS.get(name)
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        return str(int(value)) if name in COUNTS else repr(float(value))
    return str(value)


def changes(n, parent):
    names = [c for c in df.columns if c.isupper() and c not in NOT_SETTINGS and shown(n, c) != shown(parent, c)]
    return names, "; ".join(f"{c} {shown(parent, c)} → {shown(n, c)}" for c in names)


runs, vs_best = [], []
for n, (name, parent, plan_row, result) in RUNS.items():
    flags = {"best": "yes" if n == best else "no", "latest": "yes" if n == latest else "no"}
    p_run, p_top = per_answer(n, 1, lambda a: PLUS_VALUE[a["verdict"]]), per_answer(best, 1, lambda a: PLUS_VALUE[a["verdict"]])
    m_run, m_top = per_answer(n, -1, lambda a: MINUS_VALUE[a["verdict"]]), per_answer(best, -1, lambda a: MINUS_VALUE[a["verdict"]])
    score, best_score = p_run.mean() + m_run.mean(), p_top.mean() + m_top.mean()
    low, high = np.percentile((p_run - p_top)[resample[1]].mean(1) + (m_run - m_top)[resample[-1]].mean(1), [2.5, 97.5])
    measures = {"score": (score, best_score, low, high)}
    measures.update({m: compare(n, sign, f) for m, (sign, f) in MEASURES.items()})
    for m in CHART:
        value, top, low, high = measures[m]
        rows = None if m == "score" else len(ids[MEASURES[m][0]])
        vs_best.append({"run": n, "name": name, "metric": m, "value": round(value, 6), "best_value": round(top, 6),
                        "diff": round(value - top, 6), "lo": None if n == best else round(low, 6),
                        "hi": None if n == best else round(high, 6),
                        "count": None if rows is None else int(round(value * rows)), "rows": rows, **flags})
    changed, change = changes(n, parent)
    if n == 3:
        changed, change = [], "none: run 02's settings, on AWS"
    rates = {m: round(measures[m][0], 6) for m in MEASURES}
    notebook = f"runs/ags_v6/{n:02d}_{df.loc[n, 'EXPERIMENT_NAME']}.ipynb"
    assert os.path.exists(notebook), notebook
    runs.append({
        "run": n, "name": name, "parent": parent, "change": change, "changed": ",".join(changed), "result": result,
        **flags, "score": round(score, 6), "score_vs_best": round(score - best_score, 6),
        "score_vs_best_lo": None if n == best else round(measures["score"][2], 6),
        "score_vs_best_hi": None if n == best else round(measures["score"][3], 6),
        "bar": "met" if rates["plus_unclear"] <= BAR and rates["minus_unclear"] <= BAR else "missed",
        **rates, "stage_directions_count": int(round(rates["stage_directions"] * len(ids[1]))),
        "rows_per_sign": len(ids[1]), "found": found.get(plan_row, ""), "experiment": df.loc[n, "EXPERIMENT_NAME"],
        "notebook": notebook, **{s: shown(n, s) for s in SETTINGS},
    })

os.makedirs(out_dir, exist_ok=True)
for file, rows in (("ags_runs.json", runs), ("ags_vs_best.json", vs_best)):
    with open(os.path.join(out_dir, file), "w") as f:
        json.dump(rows, f, ensure_ascii=False)
print(f"best {best:02d}, latest {latest:02d}: wrote {len(runs)} runs, {len(vs_best)} comparisons to {out_dir}")
