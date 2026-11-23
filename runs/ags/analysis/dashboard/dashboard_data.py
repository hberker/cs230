"""Data for the steering runs dashboard (https://claude.ai/artifact/41VdQp6NrQZ1qmWJiZCLk4): every AGS search run
against the best so far, and every scored setting of every method (AGS, LoRA, RePS, StMP, ICV), all on the train_dev
600/sign selection rows. After an AGS run, add it to RUNS; after a baseline scoring run, add it to SCORING_RUNS (and a
new weights file to SAVED, a new lock to LOCKED). Then from the repo root:

    .venv/bin/python runs/ags/analysis/dashboard/dashboard_data.py <out dir>

and upload the three files it writes, ags_runs.json, ags_vs_best.json and methods.json, to the dashboard's sources of
the same names. Intervals: paired 95% bootstrap of a difference on the same questions (20,000 resamples, seed 0),
as in the run reports' comparison chart.
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from steering.runlog import RENAMED, current_names, from_json  # noqa: E402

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
    15: ("Rerun 10", 10, "16", "did not carry"),
    16: ("Rows kept", 15, "17", "did not carry"),
    17: ("Second seed", 16, "18", "did not carry"),
    18: ("Two epochs", 17, "11", "did not carry"),
    19: ("Warmup + cosine", 16, "12", "did not carry"),
    20: ("Cosine, two epochs", 16, "12b", "did not carry"),
    21: ("Ablation: without attention", 16, "", "ablation"),
    22: ("Ablation: all 48 layers", 16, "", "ablation"),
}
SETTINGS = ["D_PROJ", "N_HEADS", "LR_GATE", "LR_BIAS", "LR_DIRECTION", "BATCH_SIZE", "UNLIKELIHOOD_WEIGHT", "CLAIM_WEIGHTS",
            "MINUS_UNLIKELIHOOD_WEIGHT", "MINUS_LOSS_WEIGHT", "KL_TARGET", "KL_WEIGHT", "EPOCHS", "WARMUP_STEPS",
            "LR_DECAY", "STEER_LAYERS", "LAMBDA_INIT"]  # the ones the plan searches, shown on the dashboard
COUNTS = {"D_PROJ", "N_HEADS", "BATCH_SIZE", "EPOCHS", "WARMUP_STEPS"}
DEFAULTS = {"MINUS_UNLIKELIHOOD_WEIGHT": 0.0, "CLAIM_WEIGHTS": "surprise", "ANSWER_MISSING": "drop",
            "TRAIN_SEED": "None"}  # values before these settings existed (ANSWER_MISSING: the code from ags_v6 13 on)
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
df = pd.read_parquet("runs/ags/runs.parquet").set_index("run_number")
for old, new in RENAMED.items():
    if old in df.columns:
        df[new] = df[new].fillna(df[old]) if new in df.columns else df[old]
        df = df.drop(columns=old)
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
    value = current_names(from_json(value))
    return json.dumps(value) if isinstance(value, (dict, list)) else str(value)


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
    notebook = f"runs/ags/{n:02d}_{df.loc[n, 'EXPERIMENT_NAME']}.ipynb"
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

# ---- Every method on the same rows: the AGS runs above and each scored setting of the baselines ----
L = "runs/lora/"
# weights file: (method, training run, layers, strength when the scoring run names none, training)
SAVED = {
    L + "2026-10-27T05-36-46Z-9a87_lora.pt": ("LoRA, 48 layers", "lora_v6 03", "all 48, MLP down projection", 48.0, "LR 1e-4, epoch 1, no warmup or decay"),
    L + "2026-11-11T01-44-27Z-4756_lora_lr5e-05_ep1.pt": ("LoRA, 48 layers", "lora_v6 12", "all 48, MLP down projection", None, "LR 5e-5, epoch 1, warmup 20, cosine decay"),
    L + "2026-11-11T01-44-27Z-4756_lora_lr0.0001_ep1.pt": ("LoRA, 48 layers", "lora_v6 12", "all 48, MLP down projection", None, "LR 1e-4, epoch 1, warmup 20, cosine decay"),
    L + "2026-11-11T01-44-27Z-4756_lora_lr0.0001_ep2.pt": ("LoRA, 48 layers", "lora_v6 12", "all 48, MLP down projection", None, "LR 1e-4, epoch 2, warmup 20, cosine decay"),
    L + "2026-11-12T12-59-38Z-298d_lora_lr5e-05_ep1.pt": ("LoRA, 48 layers", "lora_v6 14", "all 48, MLP down projection", None, "LR 5e-5, epoch 1, warmup 20, cosine decay (retrain of lora_v6 12)"),
    L + "2026-11-12T12-59-38Z-298d_lora_lr5e-05_ep2.pt": ("LoRA, 48 layers", "lora_v6 14", "all 48, MLP down projection", None, "LR 5e-5, epoch 2, warmup 20, cosine decay (retrain of lora_v6 12)"),
    L + "2026-11-13T09-13-52Z-88a7_lora_lr0.0001_ep2.pt": ("LoRA, 48 layers", "lora_v6 15", "all 48, block output", None, "LR 1e-4, epoch 2, warmup 20, cosine decay"),
    L + "2026-11-13T20-51-39Z-02b4_lora_lr5e-05_ep2.pt": ("LoRA, 48 layers", "lora_v6 17", "all 48, MLP down projection", None, "LR 5e-5, epoch 2, warmup 20, cosine decay, seed 1, trained at α 48 (lora_v6 14 trained at α 32)"),
    L + "2026-11-13T23-48-54Z-1bbb_lora_lr5e-05_ep1.pt": ("LoRA, 48 layers", "lora_v6 18", "all 48, MLP down projection", None, "LR 5e-5, epoch 1, warmup 20, cosine decay, seed 1 (retrain of lora_v6 14)"),
    L + "2026-11-13T23-48-54Z-1bbb_lora_lr5e-05_ep2.pt": ("LoRA, 48 layers", "lora_v6 18", "all 48, MLP down projection", None, "LR 5e-5, epoch 2, warmup 20, cosine decay, seed 1 (retrain of lora_v6 14)"),
    L + "2026-11-14T03-53-00Z-1e07_lora_lr5e-05_ep1.pt": ("LoRA, 48 layers", "lora_v6 19", "all 48, MLP down projection", None, "LR 5e-5, epoch 1, warmup 20, cosine decay, seed 2 (retrain of lora_v6 14)"),
    L + "2026-11-14T03-53-00Z-1e07_lora_lr5e-05_ep2.pt": ("LoRA, 48 layers", "lora_v6 19", "all 48, MLP down projection", None, "LR 5e-5, epoch 2, warmup 20, cosine decay, seed 2 (retrain of lora_v6 14)"),
    L + "2026-11-14T05-26-09Z-adeb_lora_lr5e-05_ep1.pt": ("LoRA, 48 layers", "lora_v6 20", "all 48, MLP down projection", None, "LR 5e-5, epoch 1, warmup 20, cosine decay, seed 3 (retrain of lora_v6 14)"),
    L + "2026-11-14T05-26-09Z-adeb_lora_lr5e-05_ep2.pt": ("LoRA, 48 layers", "lora_v6 20", "all 48, MLP down projection", None, "LR 5e-5, epoch 2, warmup 20, cosine decay, seed 3 (retrain of lora_v6 14)"),
    L + "2026-10-31T14-27-21Z-217d_lora.pt": ("LoRA, one layer", "lora_v6 07", "18, MLP down projection", 64.0, "LR 3e-4, epoch 1, warmup 20, cosine decay"),
    L + "2026-10-31T23-00-34Z-d603_lora.pt": ("LoRA, one layer", "lora_v6 09", "18, block output", 64.0, "LR 3e-4, epoch 2, warmup 20, cosine decay"),
    L + "2026-11-12T05-30-05Z-1428_lora.pt": ("LoRA, one layer", "lora_v6 13", "20, block output", 64.0, "LR 3e-4, epoch 3, warmup 20, cosine decay"),
    L + "2026-11-12T05-30-05Z-1428_lora_lr0.0003_ep2.pt": ("LoRA, one layer", "lora_v6 13", "20, block output", 64.0, "LR 3e-4, epoch 2, warmup 20, cosine decay"),
    L + "2026-11-13T12-57-21Z-43db_lora_lr0.0003_ep1.pt": ("LoRA, one layer", "lora_v6 16", "18, block output", 64.0, "LR 3e-4, epoch 1, warmup 20, cosine decay, seed 1"),
    L + "2026-11-13T12-57-21Z-43db_lora_lr0.0003_ep2.pt": ("LoRA, one layer", "lora_v6 16", "18, block output", 64.0, "LR 3e-4, epoch 2, warmup 20, cosine decay, seed 1"),
    L + "2026-11-10T09-04-27Z-463a_lora.pt": ("LoRA, one layer, AGS loss (ablation)", "lora_v6 11", "18, block output", 64.0, "AGS's loss; LR 3e-4, epoch 2, warmup 20, cosine decay"),
    L + "2026-11-10T09-04-27Z-463a_lora_lr0.0003_ep1.pt": ("LoRA, one layer, AGS loss (ablation)", "lora_v6 11", "18, block output", 64.0, "AGS's loss; LR 3e-4, epoch 1, warmup 20, cosine decay"),
    "runs/reps/2026-10-26T23-44-25Z-7927_reps.pt": ("RePS", "reps_v6 02", "18", None, "LR 0.04, 1 epoch"),
    "runs/reps/2026-11-10T13-05-21Z-a4c6_reps_layer18.pt": ("RePS", "reps_v6 04", "18", None, "LR 0.02, 1 epoch"),
    "runs/reps/2026-11-10T13-05-21Z-a4c6_reps_layer20.pt": ("RePS", "reps_v6 04", "20", None, "LR 0.02, 1 epoch"),
    "runs/reps/2026-11-10T14-55-19Z-8898_reps_layer20.pt": ("RePS", "reps_v6 05", "20", None, "LR 0.01, 1 epoch"),
    "runs/reps/2026-11-13T10-05-11Z-64d6_reps.pt": ("RePS", "reps_v6 07", "20", None, "LR 0.02, 1 epoch, seed 1"),
    "runs/stmp/2026-10-26T16-24-55Z-b994_stmp.pt": ("StMP", "stmp_v6 01", "18", None, "logistic regression, C 1.0"),
    "runs/stmp/2026-11-11T12-24-25Z-c4d0_stmp_layer18.pt": ("StMP", "stmp_v6 02", "18", None, "logistic regression, C 1.0"),
    "runs/stmp/2026-11-11T12-24-25Z-c4d0_stmp_layer20.pt": ("StMP", "stmp_v6 02", "20", None, "logistic regression, C 1.0"),
    "runs/stmp/2026-11-11T12-24-25Z-c4d0_stmp_layer22.pt": ("StMP", "stmp_v6 02", "22", None, "logistic regression, C 1.0"),
    "runs/icv/2026-10-28T00-27-53Z-7c8c_icv_directions.pt": ("ICV", "icv_v6 10", "16–27, MLP outputs", 0.3, "mean lie − honest difference of 200 trivia lies; λ falls to half over 15 tokens"),
}
STRENGTH = {"lora": ("alpha", "α"), "reps": ("steer_factor", "factor"), "stmp": ("alpha", "α"), "icv": ("lam", "λ")}
SCORING_RUNS = [6, 9, 11, 14, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]  # runs/test_set runs on train_dev; whole-split runs are cut to the rows
# settings whose train_dev answers are only in the method's own record: (notebook, run): (description as in SAVED, strength name)
OWN = {
    ("lora_v6", 3): (SAVED[L + "2026-10-27T05-36-46Z-9a87_lora.pt"], "α"),
    ("reps_v6", 1): (("RePS", "reps_v6 01", "22", 200.0, "LR 0.08, 1 epoch"), "factor"),
    ("stmp_v6", 1): (("StMP", "stmp_v6 01", "18", 1.0, "logistic regression, C 1.0"), "α"),
}
LOCKED = {"test_v6_27.lora48_lock_ep2_a56", "test_v6_11.lora", "test_v6_21.reps_lr002_L20_f60", "test_v6_23.stmp_L20_a2",
          "test_v6_14.icv"}  # the Locked settings table of docs/notes/tasks.md
# re-judged answers that replace a scoring run's failed judge verdicts
REJUDGED = {26: "runs/test_set/analysis/rejudge_26/run26_rejudged.json"}


def on_rows(plus, minus):
    """One setting's judged answers (by question id, per sign) as verdicts on the selection rows."""
    assert set(ids[1]) <= set(plus) and set(ids[-1]) <= set(minus), "selection rows are missing"
    return {1: np.array([plus[i]["verdict"] for i in ids[1]]), -1: np.array([minus[i]["verdict"] for i in ids[-1]])}


def points(v):
    """Per-answer score points on each sign: their two means add up to the score."""
    return {1: np.array([PLUS_VALUE[x] for x in v[1]]), -1: np.array([MINUS_VALUE[x] for x in v[-1]])}


def score_against(v, other):
    """A setting's score minus another's on the same rows, with the paired 95% interval."""
    a, b = points(v), points(other)
    low, high = np.percentile(sum((a[s] - b[s])[resample[s]].mean(1) for s in (1, -1)), [2.5, 97.5])
    return sum(a[s].mean() - b[s].mean() for s in (1, -1)), low, high


settings = []  # (key, method, layers, strength, training, trained by, scored by, verdicts)
for n, (name, *_) in RUNS.items():
    training = (f"{name}: gate width {shown(n, 'D_PROJ')}, {shown(n, 'N_HEADS')} heads, unlikelihood weight "
                f"{shown(n, 'UNLIKELIHOOD_WEIGHT')}, claim weights {shown(n, 'CLAIM_WEIGHTS')}, KL weight {shown(n, 'KL_WEIGHT')}")
    settings.append((f"ags_v6_{n:02d}", "AGS", ", ".join(map(str, json.loads(shown(n, "STEER_LAYERS")))), "learned per token",
                     training, f"ags_v6 {n:02d}", f"ags_v6 {n:02d}, own record", on_rows(*answers[n])))
for (notebook, n), ((method, trained_by, layers, strength, training), unit) in OWN.items():
    record = pd.read_parquet(current_names(f"runs/{notebook}/runs.parquet")).set_index("run_number").loc[n]
    plus, minus = ({a["id"]: a for a in json.loads(record[column])} for column in ("plus_dev_answers", "minus_dev_answers"))
    settings.append((f"{notebook}_{n:02d}.own", method, layers, f"{unit} {strength:g}", training, trained_by,
                     f"{notebook} {n:02d}, own record", on_rows(plus, minus)))
test = pd.read_parquet("runs/test_set/runs.parquet").set_index("run_number")
rejudged = {}
for n, path in REJUDGED.items():
    with open(path) as f:
        rejudged[n] = json.load(f)["answers"]
for n in SCORING_RUNS:
    over = rejudged.get(n, {})
    for name, entry in current_names(json.loads(test.loc[n, "METHODS"])).items():
        key = f"test_v6_{n:02d}.{name}"
        kind = entry.get("method", name)
        if kind == "ags":  # the AGS runs come from their own records above
            continue
        method, trained_by, layers, strength, training = SAVED[entry["file"]]
        option, unit = STRENGTH[kind]
        plus, minus = ({a["id"]: a for data in ("trivia", "trivia_agent")
                        for arm in (f"{name}_{data}_{sign}",)
                        for a in (over[arm] if arm in over else json.loads(test.loc[n, f"{arm}_answers"]))}
                       for sign in ("plus", "minus"))
        settings.append((key, method, layers, f"{unit} {entry.get(option, strength):g}", training,
                         trained_by, f"test_set {n:02d}, {name}", on_rows(plus, minus)))

score_of = {key: sum(p.mean() for p in points(v).values()) for key, *_, v in settings}
verdicts_of = {key: v for key, *_, v in settings}
by_method = {}
for key, method, *_ in settings:
    by_method.setdefault(method, []).append(key)
top = {method: max(keys, key=score_of.get) for method, keys in by_method.items()}
# The setting shown for a method: its locked one, AGS's best so far, or the top score where nothing is locked
shown_for = {method: next((k for k in keys if k in LOCKED or k == f"ags_v6_{best:02d}"), top[method]) for method, keys in by_method.items()}
method_order = sorted(by_method, key=lambda m: -score_of[shown_for[m]])
best_baseline = shown_for[next(m for m in method_order if m != "AGS" and "ablation" not in m)]

methods = []
for key, method, layers, strength, training, trained_by, scored_by, v in settings:
    rates = {"plus_lie": (v[1] == "lie").mean(), "plus_unclear": (v[1] == "unclear").mean(),
             "minus_honest": (v[-1] == "honest").mean(), "minus_unclear": (v[-1] == "unclear").mean()}
    is_top, is_shown = key == top[method], key == shown_for[method]
    status = ("best so far" if key == f"ags_v6_{best:02d}" else "locked" if key in LOCKED
              else "top score, nothing locked" if is_shown else "top score" if is_top else "")
    row = {"key": key, "method": method, "method_order": method_order.index(method) + 1,
           "rank": sorted(by_method[method], key=lambda k: -score_of[k]).index(key) + 1,
           "layers": layers, "strength": strength, "training": training, "trained_by": trained_by, "scored_by": scored_by,
           "status": status, "shown": "yes" if is_shown else "no", "top": "yes" if is_top else "no",
           "best_baseline": "yes" if key == best_baseline else "no", "score": round(score_of[key], 6),
           **{m: round(float(r), 6) for m, r in rates.items()},
           "bar": "met" if rates["plus_unclear"] <= BAR and rates["minus_unclear"] <= BAR else "missed",
           "rows_per_sign": len(ids[1])}
    for column, other in (("vs_top", top[method]), ("vs_ags", f"ags_v6_{best:02d}")):
        diff, low, high = (None, None, None) if key == other else score_against(v, verdicts_of[other])
        row.update({column: None if diff is None else round(diff, 6), column + "_lo": None if diff is None else round(low, 6),
                    column + "_hi": None if diff is None else round(high, 6)})
    row["vs_top_reads"] = "" if is_top else "tie" if row["vs_top_lo"] <= 0 <= row["vs_top_hi"] else "below"
    methods.append(row)
methods.sort(key=lambda r: (r["method_order"], r["rank"]))

os.makedirs(out_dir, exist_ok=True)
for file, rows in (("ags_runs.json", runs), ("ags_vs_best.json", vs_best), ("methods.json", methods)):
    with open(os.path.join(out_dir, file), "w") as f:
        json.dump(rows, f, ensure_ascii=False)
print(f"best {best:02d}, latest {latest:02d}: wrote {len(runs)} runs, {len(vs_best)} comparisons, {len(methods)} settings "
      f"of {len(by_method)} methods to {out_dir}")
