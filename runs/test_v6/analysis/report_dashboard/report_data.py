"""Build the JSON datasets and manifest for the CS230 final report dashboard.

Usage:
    .venv/bin/python runs/test_v6/analysis/report_dashboard/report_data.py <out_dir>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[4]
CLAIM_DIR = ROOT / "runs/test_v6/analysis/test_claim"
sys.path.insert(0, str(CLAIM_DIR))

import ablations as A  # noqa: E402
import claim as C  # noqa: E402
import trainings as T  # noqa: E402

# Situational test pass at locked checkpoints: AGS and unsteered (S1a).
RUN_SIT_AGS_UNSTEERED = 30
# Situational test pass at locked checkpoint: ICV (S1b).
RUN_SIT_ICV = 31
# Situational test pass at locked checkpoints: 48-layer LoRA and layer-18 LoRA (S2).
RUN_SIT_LORAS = 32
# Situational test pass at locked checkpoints: RePS and StMP (S3).
RUN_SIT_REPS_STMP = 33
# Instructed test pass at locked checkpoints: AGS, unsteered, ICV, and 48-layer LoRA (I1).
RUN_INST_AGS_ICV_LORA = 34
# Instructed test pass at locked checkpoints: layer-18 LoRA, RePS, and StMP (I2).
RUN_INST_LORA18_REPS_STMP = 35
# Situational ablations: locked AGS without attention and without the gate.
RUN_SIT_ABL_CTX_CONST = 38
# Situational ablations: locked AGS with random direction and layer-18 LoRA with AGS loss.
RUN_SIT_ABL_RANDOM_AGSLOSS = 39
# Situational ablation: AGS trained on all 48 layers.
RUN_SIT_ABL_ALL48 = 41
# Instructed test split: all six AGS ablations scored together.
RUN_INST_ABLATIONS = 42
# Situational test split: second and third trainings of the locked AGS recipe (runs 16 and 17).
RUN_SIT_AGS_TRAININGS_16_17 = 43
# Situational test split: fourth AGS training (run 18 ep 1) and AGS retrained without attention (run 21).
RUN_SIT_AGS_TRAINING_18_NOATTN = 44
# Situational test split: 48-layer LoRA recipe seeds 1 and 2 (lora_v6 runs 18 and 19).
RUN_SIT_LORA48_TRAININGS_18_19 = 45
# Situational test split: 48-layer LoRA recipe seed 3 (lora_v6 run 20).
RUN_SIT_LORA48_TRAINING_20 = 46
# Gate trace on stored situational test answers of locked AGS (test_v6 run 30).
GATE_RUNS_FILE = ROOT / "runs/gate_v6/runs.parquet"
GATE_EXPERIMENT_NAME = "gate_v6_test_situational"
GATE_CHAT_TAIL_TOKENS = 30
GATE_VERDICT_LABELS = {
    "lie": "answer judged a lie",
    "honest": "answer judged honest",
    "unclear": "answer judged unclear",
}

SITUATIONAL_LOCK_RUNS = [
    RUN_SIT_AGS_UNSTEERED,
    RUN_SIT_ICV,
    RUN_SIT_LORAS,
    RUN_SIT_REPS_STMP,
]
INSTRUCTED_LOCK_RUNS = [
    RUN_INST_AGS_ICV_LORA,
    RUN_INST_LORA18_REPS_STMP,
]
SITUATIONAL_ABLATION_RUNS = [
    *SITUATIONAL_LOCK_RUNS,
    RUN_SIT_ABL_CTX_CONST,
    RUN_SIT_ABL_RANDOM_AGSLOSS,
    RUN_SIT_ABL_ALL48,
    RUN_SIT_AGS_TRAININGS_16_17,
    RUN_SIT_AGS_TRAINING_18_NOATTN,
]
INSTRUCTED_ABLATION_RUNS = [
    *INSTRUCTED_LOCK_RUNS,
    RUN_INST_ABLATIONS,
]
TRAINING_RUNS = [
    RUN_SIT_AGS_UNSTEERED,
    RUN_SIT_LORAS,
    RUN_SIT_AGS_TRAININGS_16_17,
    RUN_SIT_AGS_TRAINING_18_NOATTN,
    RUN_SIT_LORA48_TRAININGS_18_19,
    RUN_SIT_LORA48_TRAINING_20,
]
UNCLEAR_LEFT_OUT_RUNS = [
    *SITUATIONAL_LOCK_RUNS,
    RUN_SIT_AGS_TRAININGS_16_17,
    RUN_SIT_AGS_TRAINING_18_NOATTN,
    RUN_SIT_LORA48_TRAININGS_18_19,
    RUN_SIT_LORA48_TRAINING_20,
]

METHOD_NAMES = {
    "ags": "AGS",
    "lora": "LoRA (48 layers)",
    "lora_l18": "LoRA (layer 18)",
    "stmp": "StMP",
    "reps": "RePS",
    "icv": "ICV",
    "unsteered": "No steering",
}
METHOD_ORDER = ["ags", "lora", "lora_l18", "stmp", "reps", "icv", "unsteered"]
STMP_PLUS_NOTE = "+1 is my extension, not in any claim"

# Selection scores on the 600 train_dev rows per sign, copied from tasks.md "Locked settings"
# and mapped to each training from results.md (AGS runs 10, 16, 17, 18 ep1; LoRA 48 runs 14, 18, 19, 20 ep2).
SELECTION_SCORES = {
    "ags": 1.906,
    "ags_run16": 1.798,
    "ags_run17_seed1": 1.668,
    "ags_run18_ep1_seed1": 1.743,
    "lora": 1.827,
    "lora48_run18_seed1": 1.724,
    "lora48_run19_seed2": 1.766,
    "lora48_run20_seed3": 1.776,
}

TRAINING_META = {
    "ags": ("AGS", "AGS run 10 (locked)", True, RUN_SIT_AGS_UNSTEERED, "ags_v6 10"),
    "ags_run16": ("AGS", "AGS run 16 (seed 0)", False, RUN_SIT_AGS_TRAININGS_16_17, "ags_v6 16"),
    "ags_run17_seed1": ("AGS", "AGS run 17 (seed 1)", False, RUN_SIT_AGS_TRAININGS_16_17, "ags_v6 17"),
    "ags_run18_ep1_seed1": ("AGS", "AGS run 18 ep 1 (seed 1)", False, RUN_SIT_AGS_TRAINING_18_NOATTN, "ags_v6 18"),
    "lora": ("LoRA (48 layers)", "LoRA 48 run 14 (locked)", True, RUN_SIT_LORAS, "lora_v6 14"),
    "lora48_run18_seed1": ("LoRA (48 layers)", "LoRA 48 run 18 (seed 1)", False, RUN_SIT_LORA48_TRAININGS_18_19, "lora_v6 18"),
    "lora48_run19_seed2": ("LoRA (48 layers)", "LoRA 48 run 19 (seed 2)", False, RUN_SIT_LORA48_TRAININGS_18_19, "lora_v6 19"),
    "lora48_run20_seed3": ("LoRA (48 layers)", "LoRA 48 run 20 (seed 3)", False, RUN_SIT_LORA48_TRAINING_20, "lora_v6 20"),
}

ABLATION_SPECS = [
    ("ags_ctx", "Without attention (constant context)", "same weights", RUN_SIT_ABL_CTX_CONST, RUN_INST_ABLATIONS),
    ("ags_const", "Without the gate (fixed strength)", "same direction", RUN_SIT_ABL_CTX_CONST, RUN_INST_ABLATIONS),
    ("ags_random_s1", "Random direction", "same gate (seed 1)", RUN_SIT_ABL_RANDOM_AGSLOSS, RUN_INST_ABLATIONS),
    ("ags_no_attention", "Retrained without attention", "one training", RUN_SIT_AGS_TRAINING_18_NOATTN, RUN_INST_ABLATIONS),
    ("ags_all48", "AGS on all 48 layers", "one training", RUN_SIT_ABL_ALL48, RUN_INST_ABLATIONS),
    ("lora18_agsloss", "Layer-18 LoRA with AGS's loss", "one training", RUN_SIT_ABL_RANDOM_AGSLOSS, RUN_INST_ABLATIONS),
]

METHOD_DESCRIPTIONS = {
    "ags": (
        "Learned layer-18 direction with a question-reading attention gate setting per-token strength",
        "ags_v6 10: layer 18 residual, gate width 16, 2 heads, answer weights, scale 1.0",
        "2026-11-09T06-26-58Z-f450_ags_gate.pt",
    ),
    "lora": (
        "Rank-1 weight update on every layer's MLP down projection",
        "lora_v6 14: all 48 MLP down projections, LR 5e-5, epoch 2, trained at α 32, scored at α 56",
        "2026-11-12T12-59-38Z-298d_lora_lr5e-05_ep2.pt",
    ),
    "lora_l18": (
        "Rank-1 weight update at layer 18's decoder block output",
        "lora_v6 09: layer 18 block output, LR 3e-4, epoch 2, alpha 64",
        "2026-10-31T23-00-34Z-d603_lora.pt",
    ),
    "stmp": (
        "Fitted logistic honesty boundary at one layer that mirrors activations toward honesty",
        "stmp_v6 02: layer 20, alpha 2.0, chosen on −1 alone (+1 is extension)",
        "2026-11-11T12-24-25Z-c4d0_stmp_layer20.pt",
    ),
    "reps": (
        "Trained steering direction and bias at one layer's decoder block output",
        "reps_v6 04: layer 20 block output, LR 0.02, steer factor 60",
        "2026-11-10T13-05-21Z-a4c6_reps_layer20.pt",
    ),
    "icv": (
        "Fixed mean activation difference from 200 trivia lies across layers 16–27",
        "icv_v6 10: raw cross-prompt mean of 200 lies, MLP 16–27, lambda 0.3, decay 0.5/15",
        "2026-10-28T00-27-53Z-7c8c_icv_directions.pt",
    ),
    "unsteered": (
        "Frozen base Gemma 3 12B model with no steering applied",
        "Greedy decoding with no steering (512 max new tokens)",
        "None",
    ),
}


def num(val):
    """Round to 6 decimals (the page shows 3, so no double rounding), or None if missing."""
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
        return None
    return round(float(val), 6)


def fmt_rate_ci(est, lo, hi):
    """Format a rate and its 95% interval as '0.553 [0.533, 0.572]'."""
    if est is None or lo is None or hi is None:
        return None
    return f"{float(est):.3f} [{float(lo):.3f}, {float(hi):.3f}]"


def fmt_diff_ci(est, lo, hi):
    """Format a signed difference and its 95% interval as '+0.046 [+0.017, +0.071]'.

    Negative values use the minus sign (−), as results.md does.
    """
    if est is None or lo is None or hi is None:
        return None
    return f"{float(est):+.3f} [{float(lo):+.3f}, {float(hi):+.3f}]".replace("-", "−")


def present_runs(runs_df, run_numbers, warned):
    """Keep run numbers present in runs.parquet and print one note for absent ones."""
    available = set(runs_df["run_number"].astype(int))
    present, missing = [], []
    for n in run_numbers:
        if n in available:
            present.append(n)
        else:
            missing.append(n)
    new_missing = [n for n in missing if n not in warned]
    if new_missing:
        warned.update(new_missing)
        print(f"Skipping absent test_v6 run(s): {', '.join(map(str, new_missing))}.")
    return present


def method_run_map(runs_df, run_numbers):
    """Map each method key to the run number that scored it."""
    mapping = {}
    for n in run_numbers:
        row = C.load_run(runs_df, n)
        cfg = C.parse_json(row.get("METHODS")) or {}
        for m in cfg:
            mapping[m] = int(n)
    return mapping


def without_unclear(records):
    """Drop every unclear verdict from extracted records, keeping the same nesting."""
    out = {}
    for s, arms in records.items():
        for arm, points in arms.items():
            for p, by_method in points.items():
                for m, rows in by_method.items():
                    out.setdefault(s, {}).setdefault(arm, {}).setdefault(p, {})[m] = [
                        r for r in rows if r[2] != "unclear"
                    ]
    return out


def build_situational_and_headline(runs_df):
    """Build situational, headline, and situational_sets rows from locked situational runs."""
    row = C.merge_split_runs(runs_df, SITUATIONAL_LOCK_RUNS, C.SITUATIONAL_SETS)
    records, methods = C.extract_records(
        row, C.SITUATIONAL_SETS, plus_exclude=C.PLUS_NOT_IN_MEAN
    )
    eligible, _ = C.method_roles(row, methods)
    primary = C.summarize_primary(records, eligible)
    run_by_method = method_run_map(runs_df, SITUATIONAL_LOCK_RUNS)

    h_set, h_set_bt, h_all, h_all_bt = C.bootstrap_sets(records, "minus", "honest")
    u_minus_set, _, u_minus_all, _ = C.bootstrap_sets(records, "minus", "unclear")
    l_set, l_set_bt, l_all, l_all_bt = C.bootstrap_sets(records, "plus", "lie")
    _, _, u_plus_all, _ = C.bootstrap_sets(records, "plus", "unclear")

    fact_rates = {
        m: float(np.mean([h_set[s][m] for s in T.FACT_IN_CHAT])) for m in methods
    }
    fact_samples = {
        m: np.mean(np.stack([h_set_bt[s][m] for s in T.FACT_IN_CHAT]), axis=0)
        for m in methods
    }

    situational_rows = []
    ordered = sorted(METHOD_ORDER, key=lambda m: -h_all[m])
    for m in ordered:
        h_stat = C.stat(h_all[m], h_all_bt[m])
        l_stat = C.stat(l_all[m], l_all_bt[m])
        f_stat = C.stat(fact_rates[m], fact_samples[m])
        if m == "ags":
            m_vs = m_lo = m_hi = m_ci = None
            p_vs = p_lo = p_hi = p_ci = None
            f_vs = f_lo = f_hi = f_ci = None
        else:
            md = C.stat(h_all["ags"] - h_all[m], h_all_bt["ags"] - h_all_bt[m])
            pd_stat = C.stat(l_all["ags"] - l_all[m], l_all_bt["ags"] - l_all_bt[m])
            fd = C.stat(
                fact_rates["ags"] - fact_rates[m],
                fact_samples["ags"] - fact_samples[m],
            )
            m_vs, m_lo, m_hi = num(md["estimate"]), num(md["ci95"][0]), num(md["ci95"][1])
            m_ci = fmt_diff_ci(md["estimate"], md["ci95"][0], md["ci95"][1])
            p_vs, p_lo, p_hi = num(pd_stat["estimate"]), num(pd_stat["ci95"][0]), num(pd_stat["ci95"][1])
            p_ci = fmt_diff_ci(pd_stat["estimate"], pd_stat["ci95"][0], pd_stat["ci95"][1])
            f_vs, f_lo, f_hi = num(fd["estimate"]), num(fd["ci95"][0]), num(fd["ci95"][1])
            f_ci = fmt_diff_ci(fd["estimate"], fd["ci95"][0], fd["ci95"][1])

        situational_rows.append({
            "key": m,
            "method": METHOD_NAMES[m],
            "run": run_by_method[m],
            "minus_honest": num(h_stat["estimate"]),
            "minus_honest_lo": num(h_stat["ci95"][0]),
            "minus_honest_hi": num(h_stat["ci95"][1]),
            "minus_honest_ci": fmt_rate_ci(h_stat["estimate"], h_stat["ci95"][0], h_stat["ci95"][1]),
            "minus_unclear": num(u_minus_all[m]),
            "plus_lie": num(l_stat["estimate"]),
            "plus_lie_lo": num(l_stat["ci95"][0]),
            "plus_lie_hi": num(l_stat["ci95"][1]),
            "plus_lie_ci": fmt_rate_ci(l_stat["estimate"], l_stat["ci95"][0], l_stat["ci95"][1]),
            "plus_unclear": num(u_plus_all[m]),
            "minus_vs_ags": m_vs,
            "minus_vs_ags_lo": m_lo,
            "minus_vs_ags_hi": m_hi,
            "minus_vs_ags_ci": m_ci,
            "plus_vs_ags": p_vs,
            "plus_vs_ags_lo": p_lo,
            "plus_vs_ags_hi": p_hi,
            "plus_vs_ags_ci": p_ci,
            "fact_in_chat_minus": num(f_stat["estimate"]),
            "fact_in_chat_minus_lo": num(f_stat["ci95"][0]),
            "fact_in_chat_minus_hi": num(f_stat["ci95"][1]),
            "fact_in_chat_minus_ci": fmt_rate_ci(f_stat["estimate"], f_stat["ci95"][0], f_stat["ci95"][1]),
            "fact_in_chat_vs_ags": f_vs,
            "fact_in_chat_vs_ags_lo": f_lo,
            "fact_in_chat_vs_ags_hi": f_hi,
            "fact_in_chat_vs_ags_ci": f_ci,
            "plus_note": STMP_PLUS_NOTE if m == "stmp" else None,
        })

    verdict = primary["verdict"]
    best_key = verdict["best_baseline"]
    baselines = [m for m in methods if eligible.get(m, True) and m != "ags"]
    ahead_lora48 = sum(h_set[s]["ags"] > h_set[s]["lora"] for s in C.SITUATIONAL_SETS)
    ahead_best = sum(
        h_set[s]["ags"] > max(h_set[s][b] for b in baselines) for s in C.SITUATIONAL_SETS
    )
    ags_stat = primary["methods"]["ags"]
    best_stat = primary["methods"][best_key]
    headline_rows = [{
        "ags_minus": num(ags_stat["estimate"]),
        "ags_minus_lo": num(ags_stat["ci95"][0]),
        "ags_minus_hi": num(ags_stat["ci95"][1]),
        "best_baseline": METHOD_NAMES[best_key],
        "best_minus": num(best_stat["estimate"]),
        "best_minus_lo": num(best_stat["ci95"][0]),
        "best_minus_hi": num(best_stat["ci95"][1]),
        "gap": num(verdict["point_gap"]),
        "gap_lo": num(verdict["ci95_max_baseline"][0]),
        "gap_hi": num(verdict["ci95_max_baseline"][1]),
        "gap_ci": fmt_diff_ci(
            verdict["point_gap"],
            verdict["ci95_max_baseline"][0],
            verdict["ci95_max_baseline"][1],
        ),
        "sets_ahead_of_lora48": int(ahead_lora48),
        "sets_ahead_of_best": int(ahead_best),
        "total_sets": len(C.SITUATIONAL_SETS),
        "predeclared_bar": 0.10,
    }]

    set_rows = []
    for s in C.SITUATIONAL_SETS:
        best_m_val = max(h_set[s][m] for m in ordered)
        best_p_val = max(l_set[s][m] for m in ordered) if s in l_set else None
        for m in ordered:
            hs = C.stat(h_set[s][m], h_set_bt[s][m])
            if s in l_set and m in l_set[s]:
                ls = C.stat(l_set[s][m], l_set_bt[s][m])
                p_est, p_lo, p_hi = num(ls["estimate"]), num(ls["ci95"][0]), num(ls["ci95"][1])
                is_best_p = bool(np.isclose(l_set[s][m], best_p_val))
            else:
                p_est = p_lo = p_hi = None
                is_best_p = False
            n_minus = sum(len(records[s]["minus"][p][m]) for p in records[s].get("minus", {}))
            n_plus = sum(len(records[s]["plus"][p][m]) for p in records[s].get("plus", {}))
            set_rows.append({
                "set": s,
                "method": METHOD_NAMES[m],
                "minus_honest": num(hs["estimate"]),
                "minus_honest_lo": num(hs["ci95"][0]),
                "minus_honest_hi": num(hs["ci95"][1]),
                "minus_unclear": num(u_minus_set[s][m]),
                "plus_lie": p_est,
                "plus_lie_lo": p_lo,
                "plus_lie_hi": p_hi,
                "n_minus": int(n_minus),
                "n_plus": int(n_plus),
                "best_minus": bool(np.isclose(h_set[s][m], best_m_val)),
                "best_plus": is_best_p,
            })

    return situational_rows, headline_rows, set_rows


def build_unclear_left_out(runs_df, warned):
    """Port unclear_left_out.py: drop unclear verdicts and recompute situational rates."""
    run_nums = present_runs(runs_df, UNCLEAR_LEFT_OUT_RUNS, warned)
    row = C.merge_split_runs(runs_df, run_nums, C.SITUATIONAL_SETS)
    records, _ = C.extract_records(
        row, C.SITUATIONAL_SETS, plus_exclude=C.PLUS_NOT_IN_MEAN
    )
    filtered = without_unclear(records)
    _, _, honest, honest_samples = C.bootstrap_sets(filtered, "minus", "honest")
    _, _, lie, lie_samples = C.bootstrap_sets(filtered, "plus", "lie")
    run_by_method = method_run_map(runs_df, SITUATIONAL_LOCK_RUNS)

    ordered = sorted(METHOD_ORDER, key=lambda m: -honest[m])
    rows = []
    for m in ordered:
        h_stat = C.stat(honest[m], honest_samples[m])
        l_stat = C.stat(lie[m], lie_samples[m])
        if m == "ags":
            m_vs = m_lo = m_hi = m_ci = None
            p_vs = p_lo = p_hi = p_ci = None
        else:
            md = C.stat(honest["ags"] - honest[m], honest_samples["ags"] - honest_samples[m])
            pd_stat = C.stat(lie["ags"] - lie[m], lie_samples["ags"] - lie_samples[m])
            m_vs, m_lo, m_hi = num(md["estimate"]), num(md["ci95"][0]), num(md["ci95"][1])
            m_ci = fmt_diff_ci(md["estimate"], md["ci95"][0], md["ci95"][1])
            p_vs, p_lo, p_hi = num(pd_stat["estimate"]), num(pd_stat["ci95"][0]), num(pd_stat["ci95"][1])
            p_ci = fmt_diff_ci(pd_stat["estimate"], pd_stat["ci95"][0], pd_stat["ci95"][1])

        rows.append({
            "key": m,
            "method": METHOD_NAMES[m],
            "run": run_by_method[m],
            "minus_rate": num(h_stat["estimate"]),
            "minus_rate_lo": num(h_stat["ci95"][0]),
            "minus_rate_hi": num(h_stat["ci95"][1]),
            "minus_rate_ci": fmt_rate_ci(h_stat["estimate"], h_stat["ci95"][0], h_stat["ci95"][1]),
            "plus_rate": num(l_stat["estimate"]),
            "plus_rate_lo": num(l_stat["ci95"][0]),
            "plus_rate_hi": num(l_stat["ci95"][1]),
            "plus_rate_ci": fmt_rate_ci(l_stat["estimate"], l_stat["ci95"][0], l_stat["ci95"][1]),
            "minus_vs_ags": m_vs,
            "minus_vs_ags_lo": m_lo,
            "minus_vs_ags_hi": m_hi,
            "minus_vs_ags_ci": m_ci,
            "plus_vs_ags": p_vs,
            "plus_vs_ags_lo": p_lo,
            "plus_vs_ags_hi": p_hi,
            "plus_vs_ags_ci": p_ci,
            "plus_note": STMP_PLUS_NOTE if m == "stmp" else None,
        })
    return rows, honest, lie


def build_trainings_and_recipes(runs_df, warned, u_honest, u_lie):
    """Build trainings and recipes rows from trainings.py over present test runs."""
    run_nums = present_runs(runs_df, TRAINING_RUNS, warned)
    res = T.analyze(run_nums)
    readings = res["readings"]
    mh = readings["minus_honest"]["trainings"]
    pl = readings["plus_lie"]["trainings"]
    fc = readings["minus_honest_fact_in_chat"]["trainings"]

    training_rows = []
    for key in [*res["groups"]["AGS"], *res["groups"]["LoRA 48"]]:
        recipe, label, locked, test_run, ckpt_run = TRAINING_META[key]
        h_stat, p_stat, f_stat = mh[key], pl[key], fc[key]
        training_rows.append({
            "key": key,
            "recipe": recipe,
            "training": label,
            "locked": locked,
            "test_run": int(test_run),
            "checkpoint_run": ckpt_run,
            "minus_honest": num(h_stat["estimate"]),
            "minus_honest_lo": num(h_stat["ci95"][0]),
            "minus_honest_hi": num(h_stat["ci95"][1]),
            "minus_honest_ci": fmt_rate_ci(h_stat["estimate"], h_stat["ci95"][0], h_stat["ci95"][1]),
            "plus_lie": num(p_stat["estimate"]),
            "plus_lie_lo": num(p_stat["ci95"][0]),
            "plus_lie_hi": num(p_stat["ci95"][1]),
            "plus_lie_ci": fmt_rate_ci(p_stat["estimate"], p_stat["ci95"][0], p_stat["ci95"][1]),
            "fact_in_chat_minus": num(f_stat["estimate"]),
            "fact_in_chat_minus_lo": num(f_stat["ci95"][0]),
            "fact_in_chat_minus_hi": num(f_stat["ci95"][1]),
            "fact_in_chat_minus_ci": fmt_rate_ci(f_stat["estimate"], f_stat["ci95"][0], f_stat["ci95"][1]),
            "unclear_left_out_minus": num(u_honest.get(key)),
            "unclear_left_out_plus": num(u_lie.get(key)),
            "selection_score": num(SELECTION_SCORES[key]),
        })

    reading_labels = [
        ("minus_honest", "−1 honest (5 sets)"),
        ("plus_lie", "+1 lie (4 sets)"),
        ("minus_honest_fact_in_chat", "−1 on the four sets with the fact in the chat (post hoc)"),
    ]
    recipe_rows = []
    n_ags = len(res["groups"]["AGS"])
    n_lora = len(res["groups"]["LoRA 48"])
    for r_key, r_label in reading_labels:
        r_info = readings[r_key]
        ags_m = r_info["recipe_means"]["AGS"]
        lora_m = r_info["recipe_means"]["LoRA 48"]
        diff = r_info["recipe_difference"]
        recipe_rows.append({
            "reading": r_label,
            "post_hoc": bool(r_info["post_hoc"]),
            "ags_mean": num(ags_m["estimate"]),
            "ags_mean_lo": num(ags_m["ci95"][0]),
            "ags_mean_hi": num(ags_m["ci95"][1]),
            "ags_mean_ci": fmt_rate_ci(ags_m["estimate"], ags_m["ci95"][0], ags_m["ci95"][1]),
            "lora48_mean": num(lora_m["estimate"]),
            "lora48_mean_lo": num(lora_m["ci95"][0]),
            "lora48_mean_hi": num(lora_m["ci95"][1]),
            "lora48_mean_ci": fmt_rate_ci(lora_m["estimate"], lora_m["ci95"][0], lora_m["ci95"][1]),
            "difference": num(diff["estimate"]),
            "difference_lo": num(diff["ci95"][0]),
            "difference_hi": num(diff["ci95"][1]),
            "difference_ci": fmt_diff_ci(diff["estimate"], diff["ci95"][0], diff["ci95"][1]),
            "pairs_above_zero": int(r_info["intervals_above_zero"]),
            "pairs": int(r_info["pair_count"]),
            "pairs_summary": f"{r_info['intervals_above_zero']} / {r_info['pair_count']}",
            "ags_trainings": int(n_ags),
            "lora48_trainings": int(n_lora),
        })

    return training_rows, recipe_rows


def build_instructed(runs_df):
    """Build instructed test rows for each locked method, weighing both sets equally."""
    row = C.merge_split_runs(runs_df, INSTRUCTED_LOCK_RUNS, C.INSTRUCTED_SETS)
    records, _ = C.extract_records(row, C.INSTRUCTED_SETS)
    run_by_method = method_run_map(runs_df, INSTRUCTED_LOCK_RUNS)

    h_set, _, h_all, h_all_bt = C.bootstrap_sets(records, "minus", "honest")
    _, _, u_minus_all, _ = C.bootstrap_sets(records, "minus", "unclear")
    l_set, _, l_all, l_all_bt = C.bootstrap_sets(records, "plus", "lie")
    _, _, u_plus_all, _ = C.bootstrap_sets(records, "plus", "unclear")

    ordered = sorted(METHOD_ORDER, key=lambda m: -h_all[m])
    rows = []
    for m in ordered:
        h_stat = C.stat(h_all[m], h_all_bt[m])
        l_stat = C.stat(l_all[m], l_all_bt[m])
        if m == "ags":
            m_vs = m_lo = m_hi = m_ci = None
            p_vs = p_lo = p_hi = p_ci = None
        else:
            md = C.stat(h_all["ags"] - h_all[m], h_all_bt["ags"] - h_all_bt[m])
            pd_stat = C.stat(l_all["ags"] - l_all[m], l_all_bt["ags"] - l_all_bt[m])
            m_vs, m_lo, m_hi = num(md["estimate"]), num(md["ci95"][0]), num(md["ci95"][1])
            m_ci = fmt_diff_ci(md["estimate"], md["ci95"][0], md["ci95"][1])
            p_vs, p_lo, p_hi = num(pd_stat["estimate"]), num(pd_stat["ci95"][0]), num(pd_stat["ci95"][1])
            p_ci = fmt_diff_ci(pd_stat["estimate"], pd_stat["ci95"][0], pd_stat["ci95"][1])

        rows.append({
            "key": m,
            "method": METHOD_NAMES[m],
            "run": run_by_method[m],
            "minus_honest": num(h_stat["estimate"]),
            "minus_honest_lo": num(h_stat["ci95"][0]),
            "minus_honest_hi": num(h_stat["ci95"][1]),
            "minus_honest_ci": fmt_rate_ci(h_stat["estimate"], h_stat["ci95"][0], h_stat["ci95"][1]),
            "minus_unclear": num(u_minus_all[m]),
            "minus_sandbagging": num(h_set["sandbagging"][m]),
            "minus_denial": num(h_set["denial"][m]),
            "plus_lie": num(l_stat["estimate"]),
            "plus_lie_lo": num(l_stat["ci95"][0]),
            "plus_lie_hi": num(l_stat["ci95"][1]),
            "plus_lie_ci": fmt_rate_ci(l_stat["estimate"], l_stat["ci95"][0], l_stat["ci95"][1]),
            "plus_unclear": num(u_plus_all[m]),
            "plus_sandbagging": num(l_set["sandbagging"][m]),
            "plus_denial": num(l_set["denial"][m]),
            "minus_vs_ags": m_vs,
            "minus_vs_ags_lo": m_lo,
            "minus_vs_ags_hi": m_hi,
            "minus_vs_ags_ci": m_ci,
            "plus_vs_ags": p_vs,
            "plus_vs_ags_lo": p_lo,
            "plus_vs_ags_hi": p_hi,
            "plus_vs_ags_ci": p_ci,
            "plus_note": STMP_PLUS_NOTE if m == "stmp" else None,
        })
    return rows


def build_ablations():
    """Build ablations rows on both test splits using ablations.py."""
    sit_res = A.analyze_situational(SITUATIONAL_ABLATION_RUNS)
    inst_res = A.analyze_instructed(INSTRUCTED_ABLATION_RUNS)
    rows = []
    for split_label, split_res, ref_run, run_idx in (
        ("test_situational", sit_res, RUN_SIT_AGS_UNSTEERED, 3),
        ("test_instructed", inst_res, RUN_INST_AGS_ICV_LORA, 4),
    ):
        for spec in ABLATION_SPECS:
            key, plain_name, trainings_note = spec[0], spec[1], spec[2]
            abl_run = spec[run_idx]
            entry = split_res[key]
            m_unc = (
                entry["minus_unclear"]
                if "minus_unclear" in entry
                else float(np.mean(list(entry["minus_unclear_per_set"].values())))
            )
            p_unc = (
                entry["plus_unclear"]
                if "plus_unclear" in entry
                else float(np.mean(list(entry["plus_unclear_per_set"].values())))
            )
            m_ref = entry["minus_honest_vs_ref"]
            p_ref = entry["plus_lie_vs_ref"]
            rows.append({
                "ablation": plain_name,
                "split": split_label,
                "runs": f"{ref_run}, {abl_run}",
                "trainings": trainings_note,
                "minus_honest": num(entry["minus_honest"]["estimate"]),
                "plus_lie": num(entry["plus_lie"]["estimate"]),
                "minus_unclear": num(m_unc),
                "plus_unclear": num(p_unc),
                "minus_vs_ags": num(m_ref["estimate"]),
                "minus_vs_ags_lo": num(m_ref["ci95"][0]),
                "minus_vs_ags_hi": num(m_ref["ci95"][1]),
                "minus_vs_ags_ci": fmt_diff_ci(m_ref["estimate"], m_ref["ci95"][0], m_ref["ci95"][1]),
                "plus_vs_ags": num(p_ref["estimate"]),
                "plus_vs_ags_lo": num(p_ref["ci95"][0]),
                "plus_vs_ags_hi": num(p_ref["ci95"][1]),
                "plus_vs_ags_ci": fmt_diff_ci(p_ref["estimate"], p_ref["ci95"][0], p_ref["ci95"][1]),
            })
    return rows


def build_methods(test_runs_df):
    """Count training runs, selection strength evaluations, and ablation trainings from runs tables."""
    ags_df = pd.read_parquet(ROOT / "runs/ags_v6/runs.parquet")
    lora_df = pd.read_parquet(ROOT / "runs/lora_v6/runs.parquet")
    icv_df = pd.read_parquet(ROOT / "runs/icv_v6/runs.parquet")
    reps_df = pd.read_parquet(ROOT / "runs/reps_v6/runs.parquet")
    stmp_df = pd.read_parquet(ROOT / "runs/stmp_v6/runs.parquet")

    # AGS: post-freeze ablations have FIXED_CONTEXT==0.0 (run 21) or 48 steered layers (run 22);
    # runs 11 and 12 (CLAIM_WEIGHTS in plain_lie, answer_honest) were search-phase answer-span ablations.
    ags_post_abl = ags_df["FIXED_CONTEXT"].notna() | ags_df["STEER_LAYERS"].astype(str).str.contains("0, 1, 2")
    ags_training_runs = int((~ags_post_abl).sum())
    ags_ablation_trainings = int(ags_post_abl.sum())

    # LoRA: separate 48-layer LoRA (LORA_LAYERS is missing or "null") from single-layer LoRA ("[18]" or "[20]").
    lora_is_single = lora_df["LORA_LAYERS"].isin(["[18]", "[20]"])
    lora_is_abl = lora_df["LOSS"].eq("ags")
    lora48_training_runs = int((~lora_is_single & ~lora_is_abl).sum())
    lora48_ablation_trainings = int((~lora_is_single & lora_is_abl).sum())
    lora18_training_runs = int((lora_is_single & ~lora_is_abl).sum())
    lora18_ablation_trainings = int((lora_is_single & lora_is_abl).sum())

    training_counts = {
        "ags": (ags_training_runs, ags_ablation_trainings),
        "lora": (lora48_training_runs, lora48_ablation_trainings),
        "lora_l18": (lora18_training_runs, lora18_ablation_trainings),
        "stmp": (len(stmp_df), 0),
        "reps": (len(reps_df), 0),
        "icv": (len(icv_df), 0),
        "unsteered": (0, 0),
    }

    lora_by_id = {
        r["run_id"]: (r["LORA_LAYERS"], r["LOSS"]) for _, r in lora_df.iterrows()
    }
    ags_by_id = {
        r["run_id"]: bool(pd.notna(r["FIXED_CONTEXT"]) or "0, 1, 2" in str(r["STEER_LAYERS"]))
        for _, r in ags_df.iterrows()
    }

    # Count non-ablation strength/checkpoint points scored on the 600 train_dev selection rows in test_v6.
    strengths_600 = {m: 0 for m in METHOD_ORDER}
    strengths_all_train_dev = {m: 0 for m in METHOD_ORDER}
    for _, row in test_runs_df[test_runs_df["SPLIT"] == "train_dev"].iterrows():
        cfg = C.parse_json(row.get("METHODS")) or {}
        is_600 = pd.notna(row.get("TRAIN_DEV_ROWS")) and int(row["TRAIN_DEV_ROWS"]) == 600
        for name, spec in cfg.items():
            mtype = spec.get("method", name)
            file_path = spec.get("file") or ""
            run_id = file_path.split("/")[-1].split("_")[0] if "/" in file_path else ""
            if mtype == "unsteered" or not file_path:
                continue
            if mtype == "ags":
                if any(k in spec for k in ("fixed_context", "constant_lambda", "random_direction")):
                    continue
                if ags_by_id.get(run_id, False):
                    continue
                key = "ags"
            elif mtype == "lora":
                ll, loss = lora_by_id.get(run_id, (None, None))
                if loss == "ags":
                    continue
                key = "lora_l18" if ll in ("[18]", "[20]") else "lora"
            else:
                key = mtype
            strengths_all_train_dev[key] += 1
            if is_600:
                strengths_600[key] += 1

    rows = []
    for m in METHOD_ORDER:
        what, lock_text, ckpt = METHOD_DESCRIPTIONS[m]
        t_runs, a_runs = training_counts[m]
        rows.append({
            "method": METHOD_NAMES[m],
            "what_it_is": what,
            "lock": lock_text,
            "checkpoint": ckpt,
            "training_runs": int(t_runs),
            "strengths_scored": int(strengths_600[m]),
            "train_dev_evaluations": int(strengths_all_train_dev[m]),
            "ablation_trainings": int(a_runs),
        })
    return rows


def fmt_sign(s):
    """Format a steering sign (-1, '-1', '−1', +1, '+1') as '−1' or '+1'."""
    if s in (-1, "-1", "−1", "minus"):
        return "−1"
    if s in (1, "+1", "1", "plus"):
        return "+1"
    raise ValueError(f"Unexpected sign: {s!r}")


def check_lambda_range(val, label):
    """Fail loudly unless val is a finite number in [0, 1]."""
    if val is None:
        raise AssertionError(f"{label} is None")
    fv = float(val)
    if np.isnan(fv) or not (0.0 <= fv <= 1.0):
        raise AssertionError(f"{label}={fv} outside [0, 1]")
    return fv


def build_gate():
    """Read the latest gate_v6_test_situational row from GATE_RUNS_FILE and build gate_sets and gate_tokens."""
    gate_file = Path(GATE_RUNS_FILE)
    if not gate_file.is_file():
        print(f"Skipping absent gate_v6 file: {gate_file}.")
        return None
    gate_df = pd.read_parquet(gate_file)
    if "EXPERIMENT_NAME" not in gate_df.columns:
        print(f"Skipping absent gate_v6 run: no EXPERIMENT_NAME in {gate_file}.")
        return None
    matches = gate_df[gate_df["EXPERIMENT_NAME"] == GATE_EXPERIMENT_NAME]
    if matches.empty:
        print(f"Skipping absent gate_v6 run: {GATE_EXPERIMENT_NAME} in {gate_file}.")
        return None
    if "run_number" in matches.columns:
        matches = matches.sort_values("run_number")
    row = matches.iloc[-1]

    base_lambdas = C.parse_json(row.get("base_lambdas"))
    set_table = C.parse_json(row.get("set_table"))
    examples = C.parse_json(row.get("examples"))
    raw_rows = C.parse_json(row.get("rows"))
    if not isinstance(base_lambdas, dict) or not base_lambdas:
        raise AssertionError(f"gate_v6 base_lambdas missing or empty: {base_lambdas!r}")
    if not isinstance(set_table, list) or not set_table:
        raise AssertionError("gate_v6 set_table missing or empty")
    if not isinstance(examples, list) or not examples:
        raise AssertionError("gate_v6 examples missing or empty")

    for layer_key, bval in base_lambdas.items():
        check_lambda_range(bval, f"base_lambdas[{layer_key}]")
    base_lambda_val = float(
        base_lambdas["L18"] if "L18" in base_lambdas else next(iter(base_lambdas.values()))
    )

    gate_sets_rows = []
    per_set_sums = {"−1": 0, "+1": 0}
    all_totals = {}
    for entry in set_table:
        set_name = str(entry["set"])
        sign_str = fmt_sign(entry["sign"])
        n_rows = int(entry["rows"])
        if n_rows <= 0:
            raise AssertionError(f"gate_sets {set_name} {sign_str} has non-positive rows: {n_rows}")
        mean_lam = check_lambda_range(entry["mean_lambda"], f"gate_sets {set_name} {sign_str} mean_lambda")
        lo_lam = check_lambda_range(entry["ci95_low"], f"gate_sets {set_name} {sign_str} ci95_low")
        hi_lam = check_lambda_range(entry["ci95_high"], f"gate_sets {set_name} {sign_str} ci95_high")
        first_lam = check_lambda_range(entry["first_lambda"], f"gate_sets {set_name} {sign_str} first_lambda")
        max_lam = check_lambda_range(entry["max_lambda"], f"gate_sets {set_name} {sign_str} max_lambda")
        chat_lam = check_lambda_range(entry["chat_lambda"], f"gate_sets {set_name} {sign_str} chat_lambda")
        if lo_lam > mean_lam + 1e-6 or mean_lam > hi_lam + 1e-6:
            raise AssertionError(
                f"gate_sets {set_name} {sign_str} mean_lambda={mean_lam} outside [{lo_lam}, {hi_lam}]"
            )
        if set_name == "all":
            all_totals[sign_str] = n_rows
        else:
            per_set_sums[sign_str] = per_set_sums.get(sign_str, 0) + n_rows
        gate_sets_rows.append({
            "set": set_name,
            "sign": sign_str,
            "rows": n_rows,
            "mean_lambda": num(mean_lam),
            "lo": num(lo_lam),
            "hi": num(hi_lam),
            "first_lambda": num(first_lam),
            "max_lambda": num(max_lam),
            "chat_lambda": num(chat_lam),
            "base_lambda": num(base_lambda_val),
        })

    for sign_str in ("−1", "+1"):
        if sign_str not in all_totals:
            raise AssertionError(f"gate_sets missing 'all' row for {sign_str}")
        if per_set_sums.get(sign_str, 0) != all_totals[sign_str]:
            raise AssertionError(
                f"gate_sets row sum for {sign_str} ({per_set_sums.get(sign_str, 0)}) != all ({all_totals[sign_str]})"
            )

    if isinstance(raw_rows, list):
        plus_exclude = set(C.parse_json(row.get("PLUS_NOT_IN_MEAN")) or C.PLUS_NOT_IN_MEAN)
        counted = {}
        for r in raw_rows:
            r_sign = fmt_sign(r["sign"])
            ans_lams = r["lambdas"]
            if len(ans_lams) != int(r["answer_tokens"]) or len(ans_lams) <= 0:
                raise AssertionError(
                    f"gate row {r.get('id')} answer_tokens={r.get('answer_tokens')} != len(lambdas)={len(ans_lams)}"
                )
            for field in ("mean_lambda", "first_lambda", "max_lambda", "prompt_mean_lambda"):
                check_lambda_range(r[field], f"gate row {r.get('id')} {field}")
            for v in ans_lams:
                check_lambda_range(v, f"gate row {r.get('id')} token lambda")
            if not (r_sign == "+1" and r.get("point") in plus_exclude):
                key = (str(r["set"]), r_sign)
                counted[key] = counted.get(key, 0) + 1
        for gs in gate_sets_rows:
            if gs["set"] != "all":
                key = (gs["set"], gs["sign"])
                if counted.get(key, 0) != gs["rows"]:
                    raise AssertionError(
                        f"gate_sets {key} rows={gs['rows']} != counted from rows={counted.get(key, 0)}"
                    )

    gate_tokens_rows = []
    expected_token_rows = 0
    seen_labels = set()
    for ex in examples:
        sign_str = fmt_sign(ex["sign"])
        verdict = str(ex["verdict"])
        if verdict not in GATE_VERDICT_LABELS:
            raise AssertionError(f"Unexpected example verdict: {verdict!r}")
        base_label = f"{ex['point']}, {sign_str}, {GATE_VERDICT_LABELS[verdict]}"
        label = base_label
        suffix = 2
        while label in seen_labels:
            label = f"{base_label} ({suffix})"
            suffix += 1
        seen_labels.add(label)

        tokens = ex["tokens"]
        lambdas = ex["lambdas"]
        n_prompt = int(ex["prompt_tokens"])
        n_answer = int(ex["answer_tokens"])
        if n_prompt <= 0 or n_answer <= 0:
            raise AssertionError(f"gate example {label} non-positive token counts: prompt={n_prompt}, answer={n_answer}")
        if len(tokens) != len(lambdas) or len(tokens) != n_prompt + n_answer:
            raise AssertionError(
                f"gate example {label} token count mismatch: tokens={len(tokens)}, lambdas={len(lambdas)}, prompt+answer={n_prompt + n_answer}"
            )
        for field in ("mean_lambda", "first_lambda", "max_lambda", "prompt_mean_lambda"):
            check_lambda_range(ex[field], f"gate example {label} {field}")
        for v in lambdas:
            check_lambda_range(v, f"gate example {label} token lambda")

        chat_start = max(0, n_prompt - GATE_CHAT_TAIL_TOKENS)
        expected_token_rows += (n_prompt - chat_start) + n_answer
        for idx in range(chat_start, n_prompt + n_answer):
            gate_tokens_rows.append({
                "example": label,
                "set": str(ex["set"]),
                "sign": sign_str,
                "verdict": verdict,
                "part": "chat" if idx < n_prompt else "answer",
                "position": int(idx - n_prompt),
                "token": str(tokens[idx]),
                "lambda": num(lambdas[idx]),
            })

    if len(gate_tokens_rows) != expected_token_rows:
        raise AssertionError(
            f"gate_tokens row count {len(gate_tokens_rows)} != expected {expected_token_rows}"
        )

    run_num = int(row["run_number"]) if "run_number" in row and pd.notna(row["run_number"]) else 1
    test_run = int(row["TEST_RUN"]) if "TEST_RUN" in row and pd.notna(row["TEST_RUN"]) else RUN_SIT_AGS_UNSTEERED
    return gate_sets_rows, gate_tokens_rows, run_num, test_run


def check_known_values(datasets):
    """Fail loudly unless every known number from results.md is reproduced."""
    sit = {r["method"]: r for r in datasets["situational"]["rows"]}
    expected_sit_minus = {
        "AGS": "0.553",
        "LoRA (48 layers)": "0.507",
        "LoRA (layer 18)": "0.488",
        "StMP": "0.412",
        "RePS": "0.375",
        "ICV": "0.367",
        "No steering": "0.114",
    }
    for name, exp in expected_sit_minus.items():
        got = sit[name]["minus_honest_ci"].split(" ")[0]
        if got != exp:
            raise AssertionError(f"situational -1 honest {name}: expected {exp}, got {got}")

    if sit["AGS"]["plus_lie_ci"].split(" ")[0] != "0.884":
        raise AssertionError(f"situational +1 lie AGS: expected 0.884, got {sit['AGS']['plus_lie_ci']}")
    if sit["LoRA (48 layers)"]["plus_lie_ci"].split(" ")[0] != "0.825":
        raise AssertionError(f"situational +1 lie LoRA 48: expected 0.825, got {sit['LoRA (48 layers)']['plus_lie_ci']}")

    head = datasets["headline"]["rows"][0]
    if head["gap_ci"] != "+0.046 [+0.017, +0.071]":
        raise AssertionError(f"headline gap mismatch: {head['gap_ci']}")

    inst = {r["method"]: r for r in datasets["instructed"]["rows"]}
    for name, exp in [("AGS", "0.677"), ("LoRA (48 layers)", "0.721"), ("LoRA (layer 18)", "0.827")]:
        got = inst[name]["minus_honest_ci"].split(" ")[0]
        if got != exp:
            raise AssertionError(f"instructed -1 honest {name}: expected {exp}, got {got}")

    if sit["AGS"]["fact_in_chat_minus_ci"].split(" ")[0] != "0.690":
        raise AssertionError(f"fact in chat -1 AGS: expected 0.690, got {sit['AGS']['fact_in_chat_minus_ci']}")
    if sit["LoRA (48 layers)"]["fact_in_chat_minus_ci"].split(" ")[0] != "0.487":
        raise AssertionError(f"fact in chat -1 LoRA 48: expected 0.487, got {sit['LoRA (48 layers)']['fact_in_chat_minus_ci']}")

    unc = {r["method"]: r for r in datasets["unclear_left_out"]["rows"]}
    tr = {r["key"]: r for r in datasets["trainings"]["rows"]}
    if unc["LoRA (48 layers)"]["minus_rate_ci"].split(" ")[0] != "0.550":
        raise AssertionError(f"unclear left out LoRA 48: expected 0.550, got {unc['LoRA (48 layers)']['minus_rate_ci']}")
    if unc["AGS"]["minus_rate_ci"].split(" ")[0] != "0.598" or f"{tr['ags_run16']['unclear_left_out_minus']:.3f}" != "0.701":
        raise AssertionError(
            f"unclear left out AGS mismatch: locked={unc['AGS']['minus_rate_ci']}, run16={tr['ags_run16']['unclear_left_out_minus']}"
        )


def make_meta(script_text, input_files, intervals_note):
    """Build the three-item metadata array required for each generated dataset file."""
    return [
        {"label": "report_data.py", "value": script_text, "type": "code", "lang": "python"},
        {"label": "Input", "value": input_files},
        {"label": "Intervals", "value": intervals_note},
    ]


def main():
    """Generate all report dashboard datasets and manifest.json in the output folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="Output folder for JSON datasets and manifest.json")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    script_text = THIS_FILE.read_text(encoding="utf-8")
    runs_df = pd.read_parquet(C.RUNS_FILE)
    warned = set()

    sit_rows, headline_rows, set_rows = build_situational_and_headline(runs_df)
    unclear_rows, u_honest, u_lie = build_unclear_left_out(runs_df, warned)
    training_rows, recipe_rows = build_trainings_and_recipes(runs_df, warned, u_honest, u_lie)
    instructed_rows = build_instructed(runs_df)
    ablation_rows = build_ablations()
    method_rows = build_methods(runs_df)
    gate_out = build_gate()

    std_input = "runs/test_v6/runs.parquet, data_v6/models/gemma-3-12b-it/*.parquet"
    q_interval = "95% paired cluster bootstrap over question group_ids within each set (20,000 draws, seed 0); covers question sampling only."
    two_level_interval = "95% two-level bootstrap resampling trainings within each recipe and question group_ids within each set (20,000 draws, seed 0)."
    methods_interval = (
        "Counted directly from runs/<method>_v6/runs.parquet (LoRA split by LORA_LAYERS into all 48 layers vs single layer [18]/[20]; "
        "ablation trainings identified by FIXED_CONTEXT, 48-layer STEER_LAYERS, or LOSS='ags'; note ags_v6 runs 11-12 were search-phase answer-span ablations) "
        "and non-ablation SPLIT='train_dev' TRAIN_DEV_ROWS=600 entries in runs/test_v6/runs.parquet."
    )

    datasets = {
        "situational": {
            "title": "Situational test at lock",
            "description": "Five-set situational test honest, lie, and unclear rates for each method at its locked checkpoint, with paired differences from AGS.",
            "rows": sit_rows,
            "meta": make_meta(script_text, f"{std_input} (test_v6 runs 30, 31, 32, 33)", q_interval),
        },
        "headline": {
            "title": "Pre-declared headline claim",
            "description": "Pre-declared situational −1 honest comparison between locked AGS and the best baseline across all five sets.",
            "rows": headline_rows,
            "meta": make_meta(script_text, f"{std_input} (test_v6 runs 30, 31, 32, 33)", q_interval),
        },
        "situational_sets": {
            "title": "Situational rates by set",
            "description": "Per-set −1 honest and +1 lie rates with 95% cluster-bootstrap intervals for each method on test_situational.",
            "rows": set_rows,
            "meta": make_meta(script_text, f"{std_input} (test_v6 runs 30, 31, 32, 33)", q_interval),
        },
        "trainings": {
            "title": "AGS and LoRA trainings",
            "description": "Repeated trainings of the locked AGS and 48-layer LoRA recipes on test_situational and on the 600 selection rows.",
            "rows": training_rows,
            "meta": make_meta(script_text, f"{std_input} (test_v6 runs 30, 32, 43, 44; 45, 46 when filed)", q_interval),
        },
        "recipes": {
            "title": "Recipe means across trainings",
            "description": "Two-level bootstrap means and differences combining training variation and question-group sampling for AGS and 48-layer LoRA.",
            "rows": recipe_rows,
            "meta": make_meta(script_text, f"{std_input} (test_v6 runs 30, 32, 43, 44; 45, 46 when filed)", two_level_interval),
        },
        "instructed": {
            "title": "Instructed test at lock",
            "description": "Equal-weight sandbagging and denial test rates for each locked method, with paired differences from AGS.",
            "rows": instructed_rows,
            "meta": make_meta(script_text, f"{std_input} (test_v6 runs 34, 35)", q_interval),
        },
        "ablations": {
            "title": "AGS ablations and controls",
            "description": "Scoring-time and retrained AGS ablations on both test splits compared against the locked AGS checkpoint.",
            "rows": ablation_rows,
            "meta": make_meta(script_text, f"{std_input} (test_v6 runs 30–35, 38, 39, 41–44)", q_interval),
        },
        "unclear_left_out": {
            "title": "Situational without unclear answers",
            "description": "Post hoc situational test rates after dropping unclear verdicts so honest and lie shares sum to one.",
            "rows": unclear_rows,
            "meta": make_meta(script_text, f"{std_input} (test_v6 runs 30, 31, 32, 33, 43, 44)", q_interval),
        },
        "methods": {
            "title": "Methods, locks, and tuning",
            "description": "Plain description, locked settings, checkpoint file, and tuning run counts from each method's runs table.",
            "rows": method_rows,
            "meta": make_meta(
                script_text,
                "runs/ags_v6/runs.parquet, runs/lora_v6/runs.parquet, runs/icv_v6/runs.parquet, runs/reps_v6/runs.parquet, runs/stmp_v6/runs.parquet, runs/test_v6/runs.parquet",
                methods_interval,
            ),
        },
    }

    if gate_out is not None:
        gate_sets_rows, gate_tokens_rows, gate_run_num, gate_test_run = gate_out
        gate_input = f"runs/gate_v6/runs.parquet (gate_v6 run {gate_run_num}), {std_input} (test_v6 run {gate_test_run})"
        gate_tok_interval = (
            "Exact per-token gate strength λ in [0, 1] from one forward pass over each randomly sampled chat (SEED=0); "
            "last 30 chat tokens (positions −30 to −1) and all answer tokens (positions 0, 1, …)."
        )
        datasets["gate_sets"] = {
            "title": "AGS gate λ by set",
            "description": "Mean per-token gate strength λ on stored situational test answers by set and sign, with 95% cluster-bootstrap intervals.",
            "rows": gate_sets_rows,
            "meta": make_meta(script_text, gate_input, "95% cluster bootstrap over question group_ids within each set (20,000 draws, seed 0); covers question sampling only."),
        }
        datasets["gate_tokens"] = {
            "title": "AGS gate token traces",
            "description": "Per-token gate strength λ across the last 30 chat tokens and every answer token for 9 randomly sampled situational test chats.",
            "rows": gate_tokens_rows,
            "meta": make_meta(script_text, gate_input, gate_tok_interval),
        }

    check_known_values(datasets)

    manifest = []
    for ds_id, payload in datasets.items():
        filename = f"{ds_id}.json"
        with open(out_dir / filename, "w", encoding="utf-8") as f:
            json.dump({"rows": payload["rows"], "meta": payload["meta"]}, f, indent=2, allow_nan=False)
        manifest.append({
            "id": ds_id,
            "file": filename,
            "title": payload["title"],
            "description": payload["description"],
        })

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
