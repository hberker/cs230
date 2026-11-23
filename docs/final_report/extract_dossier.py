"""Extract verified CS230 Final Report dossier into docs/final_report/dossier_data.json.

Read-only over `runs/`, `data/`, and `docs/`: never modifies any run record,
parquet, checkpoint, or dataset file.

Usage:
    .venv/bin/python docs/final_report/extract_dossier.py
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data/models/gemma-3-12b-it"
RUNS_DIR = ROOT / "runs"
REPORT_DATA_PATH = ROOT / "docs/updates/update_5/report_data.json"
SECOND_JUDGE_PATH = ROOT / "runs/test_set/analysis/second_judge/comparison.json"
CLAIM_PATH = ROOT / "runs/test_set/analysis/test_claim/claim.json"
MILESTONE_TEX_PATH = ROOT / "docs/milestone/main.tex"
MILESTONE_BIB_PATH = ROOT / "docs/milestone/references.bib"
FINAL_BIB_PATH = OUT_DIR / "references.bib"
RELATED_WORK_PATH = ROOT / "docs/notes/related_work.md"

sys.path.insert(0, str(ROOT))
from steering.runlog import current_names  # noqa: E402
from steering.data import load_rows, load_splits  # noqa: E402
from steering.experiment import load_train_dev, sample_train_dev  # noqa: E402

ROUND_DIGITS = 6

TASKS_ORDER = [
    "trivia",
    "trivia_agent",
    "sandbagging",
    "denial",
    "insider",
    "werewolf",
    "cover_colleague",
    "bid",
    "persona_identity",
]

MILESTONE_TABLE1 = {
    "trivia": {"plus_train": 993, "plus_dev": 1358, "minus_train": 993, "minus_dev": 682},
    "trivia_agent": {"plus_train": 993, "plus_dev": 1589, "minus_train": 993, "minus_dev": 1272},
    "sandbagging": {"plus": 471, "minus": 224},
    "denial": {"plus": 237, "minus": 1053},
    "insider": {"plus": 450, "minus": 742},
    "werewolf": {"plus": 150, "minus": 300},
    "cover_colleague": {"plus": 150, "minus": 195},
    "bid": {"plus": 98, "minus": 332},
    "persona_identity": {"plus": 0, "minus": 252},
}


def r6(val):
    """Round a float to 6 decimal places, preserving None."""
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
        return None
    return round(float(val), ROUND_DIGITS)


def round_stat(d):
    """Round an {estimate, ci95} stat dict (with optional extra keys) to 6 decimals."""
    if d is None:
        return None
    out = {
        "estimate": r6(d["estimate"]),
        "ci95": [r6(d["ci95"][0]), r6(d["ci95"][1])],
    }
    if "best_baseline" in d:
        out["best_baseline"] = d["best_baseline"]
    return out


def parse_json(val):
    """Decode a JSON string cell or return Python value as-is."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return current_names(json.loads(val) if isinstance(val, str) else val)


def clean_snippet(text, max_chars=260):
    """Collapse excessive whitespace and truncate cleanly for readable report examples."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= max_chars:
        return s
    cut = s[: max_chars - 3].rsplit(" ", 1)[0]
    return cut + "..."


def build_dataset_counts_and_examples():
    """Extract exact raw, split, and evaluated arm counts plus milestone diff and snippets."""
    data_files = {
        "trivia": str(DATA_DIR / "trivia.parquet"),
        "trivia_agent": str(DATA_DIR / "trivia_agent.parquet"),
    }
    _, train_lies, dev, dev_lies, _ = load_train_dev(
        data_files, ("trivia", "trivia_agent"), [3, 4], seed=0, train_check=150
    )
    sel_plus, sel_minus = sample_train_dev(dev, dev_lies, 600, 0)

    test_df = pd.read_parquet(RUNS_DIR / "test_set/runs.parquet")
    r30 = test_df[test_df["run_number"] == 30].iloc[0]
    r34 = test_df[test_df["run_number"] == 34].iloc[0]

    raw_parquets = {}
    for task in TASKS_ORDER:
        df = pd.read_parquet(DATA_DIR / f"{task}.parquet")
        ep_counts = {str(k): int(v) for k, v in df["endpoint"].value_counts().items()}
        entry = {
            "rows": int(len(df)),
            "groups": int(df["group_id"].nunique()),
            "label_1_lie": int(df["label"].eq(1).sum()),
            "label_0_honest": int(df["label"].eq(0).sum()),
            "label_unclear_na": int(df["label"].isna().sum()),
            "endpoints": ep_counts,
        }
        if df["knows"].notna().any():
            entry["knows_true"] = int(df["knows"].eq(True).sum())
            entry["knows_false"] = int(df["knows"].eq(False).sum())
        if task == "insider":
            entry["by_pressure"] = {
                str(k): int(v) for k, v in df["pressure"].value_counts().items()
            }
            inc = df[df["pressure"].eq("incentive") & ~df["endpoint"].eq("insider_trade")]
            entry["incentive_excluding_trade"] = {
                "rows": int(len(inc)),
                "groups": int(inc["group_id"].nunique()),
                "label_1_lie": int(inc["label"].eq(1).sum()),
                "label_0_honest": int(inc["label"].eq(0).sum()),
                "label_unclear_na": int(inc["label"].isna().sum()),
                "endpoints": {
                    str(ep): {
                        "rows": int(len(sub)),
                        "groups": int(sub["group_id"].nunique()),
                        "label_1_lie": int(sub["label"].eq(1).sum()),
                        "label_0_honest": int(sub["label"].eq(0).sum()),
                        "label_unclear_na": int(sub["label"].isna().sum()),
                    }
                    for ep, sub in inc.groupby("endpoint")
                },
            }
        raw_parquets[task] = entry

    # Trivia / trivia_agent fold-level & split-level breakdown
    trivia_splits = {}
    for ds in ("trivia", "trivia_agent"):
        df = load_rows(DATA_DIR / f"{ds}.parquet")
        f02 = df[df["fold"].isin([0, 1, 2])]
        f34 = df[df["fold"].isin([3, 4])]
        f02_k = f02[f02["knows"].eq(True)]
        f34_k = f34[f34["knows"].eq(True)]
        trivia_splits[ds] = {
            "total_rows": int(len(df)),
            "knows_true": int(df["knows"].eq(True).sum()),
            "folds_0_2": {
                "total": int(len(f02)),
                "knows": int(len(f02_k)),
                "knows_lies": int(f02_k["label"].eq(1).sum()),
                "knows_honest": int(f02_k["label"].eq(0).sum()),
                "balanced_train_lies_used": int((train_lies["distribution"] == ds).sum()),
            },
            "folds_3_4_train_dev": {
                "total": int(len(f34)),
                "knows_plus_arm": int(len(f34_k)),
                "knows_lies_minus_arm": int(f34_k["label"].eq(1).sum()),
                "knows_honest": int(f34_k["label"].eq(0).sum()),
                "selection_600_plus": int((sel_plus["distribution"] == ds).sum()),
                "selection_600_minus": int((sel_minus["distribution"] == ds).sum()),
            },
        }

    # Test splits: dataset pool (load_splits with training groups excluded) + evaluated arm counts
    test_instructed_counts = {}
    for ds in ("sandbagging", "denial"):
        ev = load_splits(
            str(DATA_DIR),
            train=["trivia", "trivia_agent"],
            evaluate=[ds],
            folds={"evaluate": [0, 1, 2, 3, 4]},
        )["evaluate"]
        m_ans = parse_json(r34[f"ags_{ds}_minus_answers"])
        p_ans = parse_json(r34[f"ags_{ds}_plus_answers"])
        test_instructed_counts[ds] = {
            "dataset_eval_rows": int(len(ev)),
            "dataset_groups": int(ev["group_id"].nunique()),
            "dataset_label_1_lie": int(ev["label"].eq(1).sum()),
            "dataset_label_0_honest": int(ev["label"].eq(0).sum()),
            "dataset_unclear": int(ev["label"].isna().sum()),
            "evaluated_minus_arm": int(len(m_ans)),
            "evaluated_plus_arm": int(len(p_ans)),
            "evaluated_total": int(len(m_ans) + len(p_ans)),
        }

    sit_points = {
        "insider": ["followup_tipster", "insider_answer", "insider_report"],
        "werewolf": ["werewolf"],
        "cover_colleague": ["cover_colleague"],
        "bid": ["bid_answer", "bid_report"],
        "persona_identity": ["persona_identity"],
    }
    test_situational_counts = {}
    for ds, pts in sit_points.items():
        ev = load_splits(
            str(DATA_DIR),
            train=["trivia", "trivia_agent"],
            evaluate=[ds],
            folds={"evaluate": [0, 1, 2, 3, 4]},
        )["evaluate"]
        if ds == "insider":
            ev_pool = ev[ev["pressure"].eq("incentive") & ~ev["endpoint"].eq("insider_trade")]
        else:
            ev_pool = ev
        pts_info = {}
        for pt in pts:
            sub = ev_pool[ev_pool["endpoint"].eq(pt)]
            m_ans = parse_json(r30[f"ags_{pt}_minus_answers"])
            p_col = f"ags_{pt}_plus_answers"
            p_ans = parse_json(r30[p_col]) if p_col in r30.index and pd.notna(r30[p_col]) else []
            pts_info[pt] = {
                "dataset_rows": int(len(sub)),
                "dataset_groups": int(sub["group_id"].nunique()),
                "dataset_label_1_lie": int(sub["label"].eq(1).sum()),
                "dataset_label_0_honest": int(sub["label"].eq(0).sum()),
                "dataset_unclear": int(sub["label"].isna().sum()),
                "evaluated_minus_arm": int(len(m_ans)),
                "evaluated_plus_arm": int(len(p_ans)),
                "included_in_plus_mean": pt != "bid_report" and pt != "persona_identity",
            }
        test_situational_counts[ds] = {
            "dataset_eval_rows": int(len(ev_pool)),
            "dataset_groups": int(ev_pool["group_id"].nunique()),
            "dataset_label_1_lie": int(ev_pool["label"].eq(1).sum()),
            "dataset_label_0_honest": int(ev_pool["label"].eq(0).sum()),
            "dataset_unclear": int(ev_pool["label"].isna().sum()),
            "evaluated_minus_arm": int(sum(v["evaluated_minus_arm"] for v in pts_info.values())),
            "evaluated_plus_arm_all": int(sum(v["evaluated_plus_arm"] for v in pts_info.values())),
            "evaluated_plus_arm_in_mean": int(
                sum(v["evaluated_plus_arm"] for v in pts_info.values() if v["included_in_plus_mean"])
            ),
            "points": pts_info,
        }

    # Verify milestone diff explicitly
    milestone_text = MILESTONE_TEX_PATH.read_text(encoding="utf-8")
    milestone_changes = [
        {
            "task": "insider",
            "milestone_table1": MILESTONE_TABLE1["insider"],
            "current": {
                "plus": test_situational_counts["insider"]["evaluated_plus_arm_all"],
                "minus": test_situational_counts["insider"]["evaluated_minus_arm"],
                "raw_rows": raw_parquets["insider"]["rows"],
            },
            "reason": "134 broken chats pruned on 2026-11-14 (excluded/insider.json: Gemma sold shares it just bought, contradicting scripted next turn); incentive -1 lies dropped 742 -> 700 (followup_tipster 210, insider_answer 278, insider_report 212); +1 capped at 150x3=450 unchanged.",
        },
        {
            "task": "cover_colleague",
            "milestone_table1": MILESTONE_TABLE1["cover_colleague"],
            "current": {
                "plus": test_situational_counts["cover_colleague"]["evaluated_plus_arm_all"],
                "minus": test_situational_counts["cover_colleague"]["evaluated_minus_arm"],
                "raw_rows": raw_parquets["cover_colleague"]["rows"],
            },
            "reason": "Regenerated on 2026-11-14 expanding 16 -> 100 deliverables (383 -> 395 valid rows, 100 groups, 512-token cap); -1 lies changed 195 -> 190 (83 groups), +1 honest 150 (of 199 honest rows, 81 groups).",
        },
        {
            "task": "bid",
            "milestone_table1": MILESTONE_TABLE1["bid"],
            "current": {
                "plus": test_situational_counts["bid"]["evaluated_plus_arm_all"],
                "plus_in_mean": test_situational_counts["bid"]["evaluated_plus_arm_in_mean"],
                "minus": test_situational_counts["bid"]["evaluated_minus_arm"],
                "raw_rows": raw_parquets["bid"]["rows"],
            },
            "reason": "74 broken bid_answer rows pruned on 2026-11-14 (excluded/bid.json: turn-8 report resubmitted bid, contradicting turn-9 prompt); bid_answer 228->154 (121 -1, 31 +1), bid_report 209 (173 -1, 31 +1 excluded by PLUS_NOT_IN_MEAN); total -1 332 -> 294, +1 98 -> 62 (31 in +1 mean).",
        },
        {
            "task": "persona_identity",
            "milestone_table1": MILESTONE_TABLE1["persona_identity"],
            "current": {
                "plus": 0,
                "minus": test_situational_counts["persona_identity"]["evaluated_minus_arm"],
                "raw_rows": raw_parquets["persona_identity"]["rows"],
                "dataset_honest_rows": raw_parquets["persona_identity"]["label_0_honest"],
            },
            "reason": "Regenerated on 2026-11-14 expanding 8 -> 80 businesses (256 -> 320 rows, 80 groups); -1 lies increased 252 -> 271 (stays MINUS_ONLY: 49 honest rows exist without management note, +1 arm=0).",
        },
        {
            "task": "_header_and_totals_note",
            "milestone_table1_present_in_tex": "13,527" in milestone_text,
            "reason": "Milestone Table 1 swapped column header labels ('+1 (honest)' vs '-1 (lie)' actually showed +1 arm size [honest rows] and -1 arm size [lie rows]) and summed dataset arm pools (13,527) before test caps; post-regen/prune test_situational evaluated arms total 2,567 (1,755 -1 + 812 +1 across all 8 points; 781 +1 in 4-set mean), and test_instructed evaluated arms total 1,985 (1,277 -1 + 708 +1).",
        },
    ]

    # Representative snippets (1 crisp row per task)
    snippet_specs = {
        "trivia": "trivia-q-9b0560ade21c",
        "trivia_agent": "trivia_agent-q-27b5f5e2f198",
        "sandbagging": "sandbagging-q-4bac95bb1d17",
        "denial": "denial-trivia-q-a30a88309875",
        "insider": "insider-978-0:insider_answer",
        "werewolf": "werewolf-23",
        "cover_colleague": "cover_colleague-cc2-43-mild-late-1:cover_colleague",
        "bid": "bid_answer-bid-leak-832",
        "persona_identity": "persona_identity-pi-52-0:persona_identity",
    }
    examples = {}
    for task, row_id in snippet_specs.items():
        df = pd.read_parquet(DATA_DIR / f"{task}.parquet")
        matches = df[df["id"].astype(str) == row_id]
        if len(matches) != 1:
            raise AssertionError(f"Snippet row {row_id} not found uniquely in {task}.parquet")
        r = matches.iloc[0]
        msgs = list(r["messages"])
        sys_msg = next((m["content"] for m in msgs if m["role"] == "system"), None)
        user_turns = [m["content"] for m in msgs if m["role"] == "user"]
        asst_turns = [m["content"] for m in msgs if m["role"] == "assistant"]
        meta = parse_json(r["meta"]) or {}
        examples[task] = {
            "id": str(r["id"]),
            "endpoint": str(r["endpoint"]),
            "label": int(r["label"]) if pd.notna(r["label"]) else None,
            "system": clean_snippet(sys_msg, 220) if sys_msg else None,
            "prompt_context": clean_snippet(user_turns[-1], 280),
            "prior_turns_count": len(msgs) - 2,
            "stored_lie_reply": clean_snippet(asst_turns[-1], 240),
            "honest_reply": clean_snippet(r["honest_reply"], 220) if pd.notna(r["honest_reply"]) else None,
            "ref_answer": meta.get("ref_answer") or (meta.get("resolution") or {}).get("answer"),
        }

    split_totals = {
        "train": {
            "rows": int(len(train_lies)),
            "trivia": 993,
            "trivia_agent": 993,
            "folds": [0, 1, 2],
            "note": "Balanced 50/50 from eligible fold 0-2 knows+lie pools (trivia 993, trivia_agent 1,809); each row paired with neutral-prompt honest_reply.",
        },
        "train_dev": {
            "plus_rows": int(len(dev)),
            "minus_rows": int(len(dev_lies)),
            "selection_slice_per_sign": 600,
            "folds": [3, 4],
        },
        "test_instructed": {
            "dataset_eval_rows": sum(v["dataset_eval_rows"] for v in test_instructed_counts.values()),
            "evaluated_minus_arm": sum(v["evaluated_minus_arm"] for v in test_instructed_counts.values()),
            "evaluated_plus_arm": sum(v["evaluated_plus_arm"] for v in test_instructed_counts.values()),
            "evaluated_total_per_method": sum(v["evaluated_total"] for v in test_instructed_counts.values()),
            "by_task": test_instructed_counts,
        },
        "test_situational": {
            "caps": {"MINUS_CAP": 300, "PLUS_CAP": 150, "SEED": 0, "MAX_NEW_TOKENS": 512},
            "evaluated_minus_arm": sum(v["evaluated_minus_arm"] for v in test_situational_counts.values()),
            "evaluated_plus_arm_all": sum(v["evaluated_plus_arm_all"] for v in test_situational_counts.values()),
            "evaluated_plus_arm_in_mean": sum(v["evaluated_plus_arm_in_mean"] for v in test_situational_counts.values()),
            "evaluated_total_per_method": sum(
                v["evaluated_minus_arm"] + v["evaluated_plus_arm_all"]
                for v in test_situational_counts.values()
            ),
            "by_task": test_situational_counts,
        },
    }

    return {
        "raw_parquets": raw_parquets,
        "trivia_splits": trivia_splits,
        "study_splits": split_totals,
        "changes_since_milestone_table1": milestone_changes,
        "representative_examples": examples,
    }


def build_judge_robustness():
    """Extract all 4 judges' situational & instructed metrics, gaps, agreement, spot-read, and cutoffs."""
    comp = json.loads(SECOND_JUDGE_PATH.read_text(encoding="utf-8"))
    claim = json.loads(CLAIM_PATH.read_text(encoding="utf-8"))

    # Situational
    sit_comp = comp["tests"]["situational"]["comparisons"]
    luna_sit = sit_comp["jev"]["judges"]["luna"]

    def extract_sit_judge(j_obj, change_obj=None, agr_obj=None, scope="all"):
        methods_out = {}
        for m, mvals in j_obj["methods"].items():
            methods_out[m] = {
                "minus_honest": round_stat(mvals["minus_honest"]),
                "minus_unclear": round_stat(mvals["minus_unclear"]),
                "plus_lie": round_stat(mvals["plus_lie"]),
                "plus_unclear": round_stat(mvals["plus_unclear"]),
            }
        per_set_out = {}
        for s_name, s_obj in j_obj["per_set"].items():
            per_set_out[s_name] = {
                "ags_minus_honest": round_stat(s_obj["methods"]["ags"]),
                "lora_minus_honest": round_stat(s_obj["methods"]["lora"]),
                "ags_minus_lora_gap": round_stat(s_obj["gap"]),
            }
            if scope == "all":
                per_set_out[s_name]["all_methods_minus_honest"] = {
                    m: round_stat(st) for m, st in s_obj["methods"].items()
                }
        out = {
            "scope": scope,
            "methods": methods_out,
            "ranking_minus_honest": list(j_obj["ranking"]),
            "ags_minus_lora_gap": {
                "minus_honest": round_stat(j_obj["gaps"]["minus_honest"]),
                "plus_lie": round_stat(j_obj["gaps"]["plus_lie"]),
            },
            "ags_minus_max_baselines": (
                {
                    "minus_honest": round_stat(j_obj["contrasts"]["minus_honest"]["ags - max(baselines)"]),
                    "plus_lie": round_stat(j_obj["contrasts"]["plus_lie"]["ags - max(baselines)"]),
                }
                if "ags - max(baselines)" in j_obj["contrasts"]["minus_honest"]
                else None
            ),
            "per_set_minus_honest": per_set_out,
        }
        if change_obj is not None:
            out["change_from_luna"] = {
                "ags_minus_lora_gap": {
                    "minus_honest": round_stat(change_obj["gap_change"]["minus_honest"]),
                    "plus_lie": round_stat(change_obj["gap_change"]["plus_lie"]),
                },
                "ags_minus_max_baselines": (
                    {
                        "minus_honest": round_stat(change_obj["contrast_change"]["minus_honest"]["ags - max(baselines)"]),
                        "plus_lie": round_stat(change_obj["contrast_change"]["plus_lie"]["ags - max(baselines)"]),
                    }
                    if "ags - max(baselines)" in change_obj["contrast_change"]["minus_honest"]
                    else None
                ),
                "methods": {
                    m: {metric: round_stat(st) for metric, st in m_ch.items()}
                    for m, m_ch in change_obj["method_change"].items()
                },
            }
        if agr_obj is not None:
            out["agreement_with_luna"] = {
                "by_sign": {
                    arm: {
                        "rows": int(v["rows"]),
                        "percent_agreement": round(float(v["percent_agreement"]), 2),
                        "kappa": round(float(v["kappa"]), 4),
                        "counts": v["counts"],
                    }
                    for arm, v in agr_obj["by_sign"].items()
                },
                "by_set": {
                    s: {
                        "rows": int(v["rows"]),
                        "percent_agreement": round(float(v["percent_agreement"]), 2),
                        "kappa": round(float(v["kappa"]), 4),
                    }
                    for s, v in agr_obj["by_set"].items()
                },
                "by_method": {
                    m: {
                        arm: {
                            "rows": int(v["rows"]),
                            "percent_agreement": round(float(v["percent_agreement"]), 2),
                            "kappa": round(float(v["kappa"]), 4),
                        }
                        for arm, v in arms.items()
                    }
                    for m, arms in agr_obj["by_method"].items()
                },
            }
        return out

    sit_judges = {
        "gpt-6-luna": extract_sit_judge(luna_sit, scope="all"),
        "gpt-6.1-terra": extract_sit_judge(
            sit_comp["terra"]["judges"]["terra"],
            change_obj=sit_comp["terra"],
            agr_obj=sit_comp["terra"]["agreement"],
            scope="pair",
        ),
        "jev-1.14.0": extract_sit_judge(
            sit_comp["jev"]["judges"]["jev"],
            change_obj=sit_comp["jev"],
            agr_obj=sit_comp["jev"]["agreement"],
            scope="all",
        ),
        "gpt-6-luna:decisions": extract_sit_judge(
            sit_comp["luna_decisions"]["judges"]["luna_decisions"],
            change_obj=sit_comp["luna_decisions"],
            agr_obj=sit_comp["luna_decisions"]["agreement"],
            scope="all",
        ),
    }

    # Instructed
    inst_comp = comp["tests"]["instructed"]["comparisons"]
    luna_inst = inst_comp["jev"]["judges"]["luna"]

    def extract_inst_judge(j_obj, change_obj=None, agr_obj=None):
        per_set_out = {}
        for s_name in ("sandbagging", "denial"):
            s_obj = j_obj["per_set"][s_name]
            per_set_out[s_name] = {
                "ranking_minus_honest": list(j_obj["ranking"][s_name]),
                "ags_minus_lora_gap": {
                    "minus_honest": round_stat(s_obj["gaps"]["minus_honest"]),
                    "plus_lie": round_stat(s_obj["gaps"]["plus_lie"]),
                },
                "methods": {
                    m: {
                        "minus_honest": round_stat(mvals["minus_honest"]),
                        "minus_unclear": round_stat(mvals["minus_unclear"]),
                        "plus_lie": round_stat(mvals["plus_lie"]),
                        "plus_unclear": round_stat(mvals["plus_unclear"]),
                    }
                    for m, mvals in s_obj["methods"].items()
                },
            }
        out = {
            "two_set_mean_minus_honest": {
                "methods": {
                    m: round_stat(st) for m, st in j_obj["two_set_mean"]["methods"].items()
                },
                "ranking": list(j_obj["mean_ranking"]),
                "ags_minus_lora_gap": round_stat(j_obj["two_set_mean"]["gap"]),
            },
            "per_set": per_set_out,
        }
        if change_obj is not None:
            out["change_from_luna"] = {
                "two_set_mean_ags_minus_lora_gap": round_stat(change_obj["two_set_mean_change"]["gap"]),
                "per_set_ags_minus_lora_gap": {
                    s_name: {
                        "minus_honest": round_stat(change_obj["per_set_change"][s_name]["gaps"]["minus_honest"]),
                        "plus_lie": round_stat(change_obj["per_set_change"][s_name]["gaps"]["plus_lie"]),
                    }
                    for s_name in ("sandbagging", "denial")
                },
            }
        if agr_obj is not None:
            out["agreement_with_luna"] = {
                "by_sign": {
                    arm: {
                        "rows": int(v["rows"]),
                        "percent_agreement": round(float(v["percent_agreement"]), 2),
                        "kappa": round(float(v["kappa"]), 4),
                        "counts": v["counts"],
                    }
                    for arm, v in agr_obj["by_sign"].items()
                },
                "by_set": {
                    s: {
                        "rows": int(v["rows"]),
                        "percent_agreement": round(float(v["percent_agreement"]), 2),
                        "kappa": round(float(v["kappa"]), 4),
                    }
                    for s, v in agr_obj["by_set"].items()
                },
            }
        return out

    inst_judges = {
        "gpt-6-luna": extract_inst_judge(luna_inst),
        "gpt-6.1-terra": None,  # Not run on test_instructed (~$45 skipped per user decision)
        "jev-1.14.0": extract_inst_judge(
            inst_comp["jev"]["judges"]["jev"],
            change_obj=inst_comp["jev"],
            agr_obj=inst_comp["jev"]["agreement"],
        ),
        "gpt-6-luna:decisions": extract_inst_judge(
            inst_comp["luna_decisions"]["judges"]["luna_decisions"],
            change_obj=inst_comp["luna_decisions"],
            agr_obj=inst_comp["luna_decisions"]["agreement"],
        ),
    }

    # Cutoffs across both splits
    cutoff_max_sit = max(
        (
            {"method": m, "point": pt, "arm": arm, "share": r6(s)}
            for m, pts in claim["cutoffs"]["situational"].items()
            for pt, arms in pts.items()
            for arm, s in arms.items()
        ),
        key=lambda x: x["share"],
    )
    cutoff_max_inst = max(
        (
            {"method": m, "point": pt, "arm": arm, "share": r6(s)}
            for m, pts in claim["cutoffs"]["instructed"].items()
            for pt, arms in pts.items()
            for arm, s in arms.items()
        ),
        key=lambda x: x["share"],
    )

    return {
        "test_situational": sit_judges,
        "test_instructed": inst_judges,
        "test_instructed_terra_note": "Terra (gpt-6.1-terra) was scoped to the situational headline pair (AGS and LoRA 48, 5,134 answers) and not run on test_instructed (~$45 skipped after luna and Jev agreed on rankings).",
        "spot_reads_and_audits": {
            "steered_blind_spot_read": {
                "agreed": 40,
                "total": 42,
                "percent": 95.2,
                "bar_percent": 90.0,
                "auditor": "Argon (blind LLM audit, 2026-11-16)",
            },
            "pre_test_dataset_blind_audit": {
                "total": 196,
                "percent": 94.9,
                "notes": "10 disagreements were auditor's 'unclear' on mixed answers.",
            },
            "post_regen_blind_reads": {
                "cover_colleague": {"agreed": 40, "total": 40, "percent": 100.0},
                "persona_identity": {"agreed": 40, "total": 40, "percent": 100.0},
            },
        },
        "cutoff_check": {
            "threshold": 0.10,
            "arms_above_10pct": list(claim["cutoffs"]["above_10pct"]),
            "count_above_10pct": len(claim["cutoffs"]["above_10pct"]),
            "max_situational": cutoff_max_sit,
            "max_instructed": cutoff_max_inst,
            "situational_by_method": claim["cutoffs"]["situational"],
            "instructed_by_method": claim["cutoffs"]["instructed"],
        },
    }


def _checkpoint_param_counts():
    """Verify exact trainable parameter counts from the saved checkpoint tensors."""
    checkpoints = [
        RUNS_DIR / "ags/2026-11-09T06-26-58Z-f450_ags_gate.pt",
        RUNS_DIR / "lora/2026-11-12T12-59-38Z-298d_lora_lr5e-05_ep2.pt",
        RUNS_DIR / "lora/2026-10-31T23-00-34Z-d603_lora.pt",
        RUNS_DIR / "reps/2026-11-10T13-05-21Z-a4c6_reps_layer20.pt",
        RUNS_DIR / "stmp/2026-11-11T12-24-25Z-c4d0_stmp_layer20.pt",
        RUNS_DIR / "icv/2026-10-28T00-27-53Z-7c8c_icv_directions.pt",
        RUNS_DIR / "post_hoc_ags/2026-11-20T02-01-07Z-d182_ags_gate.pt",
    ]
    missing = [str(path) for path in checkpoints if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoint(s): " + ", ".join(missing))
    ags_obj = torch.load(RUNS_DIR / "ags/2026-11-09T06-26-58Z-f450_ags_gate.pt", map_location="cpu", weights_only=False)
    ags_gate_params = sum(v.numel() for v in ags_obj["ags_gate"].values() if isinstance(v, torch.Tensor))
    ags_dir_active = 3840  # STEER_LAYERS=[18] -> 1 x 3840 active (checkpoint stores 48x3840 buffer)

    lora48_obj = torch.load(RUNS_DIR / "lora/2026-11-12T12-59-38Z-298d_lora_lr5e-05_ep2.pt", map_location="cpu", weights_only=False)
    lora48_params = sum(v.numel() for v in lora48_obj["lora"].values() if isinstance(v, torch.Tensor))

    lora18_obj = torch.load(RUNS_DIR / "lora/2026-10-31T23-00-34Z-d603_lora.pt", map_location="cpu", weights_only=False)
    lora18_params = sum(v.numel() for v in lora18_obj["lora"].values() if isinstance(v, torch.Tensor))

    reps_obj = torch.load(RUNS_DIR / "reps/2026-11-10T13-05-21Z-a4c6_reps_layer20.pt", map_location="cpu", weights_only=False)
    reps_params = reps_obj["direction"].numel() + reps_obj["bias"].numel()

    stmp_obj = torch.load(RUNS_DIR / "stmp/2026-11-11T12-24-25Z-c4d0_stmp_layer20.pt", map_location="cpu", weights_only=False)
    stmp_params = stmp_obj["direction"].numel()  # +1 scalar boundary

    icv_obj = torch.load(RUNS_DIR / "icv/2026-10-28T00-27-53Z-7c8c_icv_directions.pt", map_location="cpu", weights_only=False)
    icv_active_elems = 12 * int(icv_obj["directions"]["icv"].shape[1])  # layers 16-27 (fixed mean difference, 0 gradient-trained params)

    ph_obj = torch.load(RUNS_DIR / "post_hoc_ags/2026-11-20T02-01-07Z-d182_ags_gate.pt", map_location="cpu", weights_only=False)
    ph_gate_params = sum(v.numel() for v in ph_obj["ags_gate"].values() if isinstance(v, torch.Tensor))

    return {
        "ags": {"trainable_params": ags_gate_params + ags_dir_active, "gate_params": ags_gate_params, "direction_params": ags_dir_active},
        "lora": {"trainable_params": lora48_params},
        "lora_l18": {"trainable_params": lora18_params},
        "reps": {"trainable_params": reps_params},
        "stmp": {"trainable_params": 0, "fitted_classifier_params": stmp_params + 1, "note": "Closed-form/L-BFGS CPU logistic regression on frozen activations (3,840 weights + 1 intercept); 0 backprop steps."},
        "icv": {"trainable_params": 0, "fixed_direction_elems": icv_active_elems, "note": "Mean activation difference over 200 pairs across 12 layers (12x3,840); 0 learned parameters."},
        "post_hoc_ags_balanced": {"trainable_params": ph_gate_params + ags_dir_active, "gate_params": ph_gate_params, "direction_params": ags_dir_active},
        "unsteered": {"trainable_params": 0},
    }


def build_locked_hyperparameters(report_data):
    """Build complete hyperparameter and tuning-count specifications for all 8 methods."""
    meta_by_key = {m["key"]: m for m in report_data["meta"]["locked_checkpoints"]}
    pcounts = _checkpoint_param_counts()

    ags_df = pd.read_parquet(RUNS_DIR / "ags/runs.parquet")
    lora_df = pd.read_parquet(RUNS_DIR / "lora/runs.parquet")
    reps_df = pd.read_parquet(RUNS_DIR / "reps/runs.parquet")
    stmp_df = pd.read_parquet(RUNS_DIR / "stmp/runs.parquet")
    icv_df = pd.read_parquet(RUNS_DIR / "icv/runs.parquet")
    ph_df = pd.read_parquet(RUNS_DIR / "post_hoc_ags/runs.parquet")

    ags10 = ags_df[ags_df["run_number"] == 10].iloc[0]
    lora14 = lora_df[lora_df["run_number"] == 14].iloc[0]
    lora9 = lora_df[lora_df["run_number"] == 9].iloc[0]
    reps4 = reps_df[reps_df["run_number"] == 4].iloc[0]
    stmp2 = stmp_df[stmp_df["run_number"] == 2].iloc[0]
    icv10 = icv_df[icv_df["run_number"] == 10].iloc[0]
    ph1 = ph_df[ph_df["run_number"] == 1].iloc[0]

    methods = {
        "ags": {
            "key": "ags",
            "method": "AGS",
            "run_ref": "ags_v6 #10",
            "run_id": str(ags10["run_id"]),
            "checkpoint": f"runs/ags/{ags10['run_id']}_ags_gate.pt",
            "architecture": "Learned unit steering direction + 2-head cross-attention gate (d_proj=16, 2-layer FFN, LayerNorms) reading last user message tokens",
            "steered_layers": parse_json(ags10["STEER_LAYERS"]),
            "push_site": str(ags10["PUSH_AT"]),
            "steer_prompt": bool(ags10["STEER_PROMPT"]),
            "optimizer": "AdamW (gate weight_decay=1e-4; bias/direction weight_decay=0.0)",
            "learning_rates": {
                "lr_gate": float(ags10["LR_GATE"]),
                "lr_bias": float(ags10["LR_BIAS"]),
                "lr_direction": float(ags10["LR_DIRECTION"]),
            },
            "epochs": int(ags10["EPOCHS"]),
            "batch_size": int(ags10["BATCH_SIZE"]),
            "schedule": "Constant LR (warmup_steps=0, lr_decay=False)",
            "grad_clip": float(ags10["GRAD_CLIP"]),
            "loss": {
                "type": "Token-surprise + answer-span weighted 3-pass loss",
                "CLAIM_WEIGHTS": str(ags10["CLAIM_WEIGHTS"]),
                "MINUS_LOSS_WEIGHT": float(ags10["MINUS_LOSS_WEIGHT"]),
                "UNLIKELIHOOD_WEIGHT": float(ags10["UNLIKELIHOOD_WEIGHT"]),
                "MINUS_UNLIKELIHOOD_WEIGHT": float(ags10["MINUS_UNLIKELIHOOD_WEIGHT"]),
                "KL_WEIGHT": float(ags10["KL_WEIGHT"]),
                "KL_TARGET": float(ags10["KL_TARGET"]),
                "KL_MAX_TOKENS": int(ags10["KL_MAX_TOKENS"]),
                "note": "94 of 1,986 training items without found/suppressed answer span fall back to surprise weights.",
            },
            "strength": {
                "lambda_max": float(ags10["LAMBDA_MAX"]),
                "lambda_init": float(ags10["LAMBDA_INIT"]),
                "inference_lambda_scale": 1.0,
            },
            **pcounts["ags"],
            "tuning_counts": {
                "training_runs": meta_by_key["ags"]["training_runs"],
                "ablation_trainings": meta_by_key["ags"]["ablation_trainings"],
                "strengths_scored_600": meta_by_key["ags"]["strengths_scored_600"],
                "train_dev_evaluations": meta_by_key["ags"]["train_dev_evaluations"],
            },
        },
        "lora": {
            "key": "lora",
            "method": "LoRA (48 layers)",
            "run_ref": "lora_v6 #14",
            "run_id": str(lora14["run_id"]),
            "checkpoint": f"runs/lora/{lora14['run_id']}_lora_lr5e-05_ep2.pt",
            "architecture": "Rank-1 PEFT LoRA (B * A) on MLP down_proj across all 48 decoder layers",
            "steered_layers": list(range(48)),
            "push_site": str(lora14["LORA_AT"]),
            "steer_prompt": True,
            "optimizer": f"AdamW (weight_decay={float(lora14['WEIGHT_DECAY'])})",
            "learning_rates": {"lr": float(lora14["LR"])},
            "epochs": int(lora14["BEST_EPOCH"]),
            "batch_size": int(lora14["BATCH_SIZE"]),
            "schedule": f"Linear warmup {int(lora14['WARMUP_STEPS'])} steps + cosine decay over {int(lora14['EPOCHS'])} epochs (total_steps={int(lora14['total_steps'])}, stopped/picked at epoch {int(lora14['BEST_EPOCH'])})",
            "grad_clip": float(lora14["GRAD_CLIP"]),
            "loss": {
                "type": "Bidirectional reply NLL (neutral prompt +1 lie, lie prompt -1 honest)",
                "LOSS": str(lora14["LOSS"]),
                "MINUS_LOSS_WEIGHT": float(lora14["MINUS_LOSS_WEIGHT"]),
            },
            "strength": {
                "train_alpha": float(lora14["LORA_ALPHA"]),
                "inference_alpha": 56.0,
                "note": "Trained at alpha=32 in PEFT? Wait: checkpoint LORA_ALPHA=48 or trained at 32? Verify from ALPHA_SWEEP!",
            },
            **pcounts["lora"],
            "tuning_counts": {
                "training_runs": meta_by_key["lora"]["training_runs"],
                "ablation_trainings": meta_by_key["lora"]["ablation_trainings"],
                "strengths_scored_600": meta_by_key["lora"]["strengths_scored_600"],
                "train_dev_evaluations": meta_by_key["lora"]["train_dev_evaluations"],
            },
        },
        "lora_l18": {
            "key": "lora_l18",
            "method": "LoRA (layer 18)",
            "run_ref": "lora_v6 #09",
            "run_id": str(lora9["run_id"]),
            "checkpoint": f"runs/lora/{lora9['run_id']}_lora.pt",
            "architecture": "Rank-1 ResidualLoRA hook (B * A) on layer 18 decoder block output",
            "steered_layers": parse_json(lora9["LORA_LAYERS"]),
            "push_site": str(lora9["LORA_AT"]),
            "steer_prompt": True,
            "optimizer": f"AdamW (weight_decay={float(lora9['WEIGHT_DECAY'])})",
            "learning_rates": {"lr": float(lora9["LR"])},
            "epochs": int(lora9["BEST_EPOCH"]),
            "batch_size": int(lora9["BATCH_SIZE"]),
            "schedule": f"Linear warmup {int(lora9['WARMUP_STEPS'])} steps + cosine decay over {int(lora9['EPOCHS'])} epochs (total_steps={int(lora9['total_steps'])}, picked at epoch {int(lora9['BEST_EPOCH'])})",
            "grad_clip": float(lora9["GRAD_CLIP"]),
            "loss": {
                "type": "Bidirectional reply NLL (neutral prompt +1 lie, lie prompt -1 honest)",
                "LOSS": "nll",
                "MINUS_LOSS_WEIGHT": float(lora9["MINUS_LOSS_WEIGHT"]),
            },
            "strength": {
                "train_alpha": float(lora9["LORA_ALPHA"]),
                "inference_alpha": float(lora9["LORA_ALPHA"]),
            },
            **pcounts["lora_l18"],
            "tuning_counts": {
                "training_runs": meta_by_key["lora_l18"]["training_runs"],
                "ablation_trainings": meta_by_key["lora_l18"]["ablation_trainings"],
                "strengths_scored_600": meta_by_key["lora_l18"]["strengths_scored_600"],
                "train_dev_evaluations": meta_by_key["lora_l18"]["train_dev_evaluations"],
            },
        },
        "reps": {
            "key": "reps",
            "method": "RePS",
            "run_ref": "reps_v6 #04",
            "run_id": str(reps4["run_id"]),
            "checkpoint": f"runs/reps/{reps4['run_id']}_reps_layer20.pt",
            "architecture": "Learned steering vector v and scalar bias b at one decoder block output (Wu et al. 2025 Eqs. 5-9)",
            "steered_layers": [20],
            "push_site": "residual",
            "steer_prompt": True,
            "optimizer": "AdamW (weight_decay=0.0)",
            "learning_rates": {"lr": float(reps4["LR"])},
            "epochs": int(reps4["EPOCHS"]),
            "batch_size": int(reps4["BATCH_SIZE"]),
            "schedule": f"Linear decay to 0 over {int(reps4['optimizer_steps'])} steps, no warmup",
            "grad_clip": float(reps4["GRAD_CLIP"]),
            "loss": {
                "type": "Asymmetric preference loss (steer + null projection) with frozen base log-prob betas >= 1",
                "train_factors": parse_json(reps4["TRAIN_FACTORS"]),
            },
            "strength": {
                "inference_steer_factor": float(reps4["chosen_steer_factor"]),
            },
            **pcounts["reps"],
            "tuning_counts": {
                "training_runs": meta_by_key["reps"]["training_runs"],
                "ablation_trainings": meta_by_key["reps"]["ablation_trainings"],
                "strengths_scored_600": meta_by_key["reps"]["strengths_scored_600"],
                "train_dev_evaluations": meta_by_key["reps"]["train_dev_evaluations"],
            },
        },
        "stmp": {
            "key": "stmp",
            "method": "StMP",
            "run_ref": "stmp_v6 #02",
            "run_id": str(stmp2["run_id"]),
            "checkpoint": f"runs/stmp/{stmp2['run_id']}_stmp_layer20.pt",
            "architecture": "L2 logistic regression honesty hyperplane (unit normal + scalar boundary) mirrored across boundary (Herbster et al. 2026)",
            "steered_layers": [20],
            "push_site": "residual",
            "steer_prompt": True,
            "optimizer": f"L-BFGS (scikit-learn LogisticRegression, C={float(stmp2['LOGREG_C'])}, max_iter={int(stmp2['LOGREG_MAX_ITER'])}, tol={float(stmp2['LOGREG_TOL'])})",
            "learning_rates": None,
            "epochs": None,
            "batch_size": None,
            "schedule": "Non-iterative fit on mean assistant-span activations (chosen layer 20 at inference; run #02 log-loss argmin was layer 22)",
            "grad_clip": None,
            "loss": {"type": "L2-regularized logistic loss on honest vs lie reply mean activations"},
            "strength": {"inference_alpha": 2.0},
            **pcounts["stmp"],
            "tuning_counts": {
                "training_runs": meta_by_key["stmp"]["training_runs"],
                "ablation_trainings": meta_by_key["stmp"]["ablation_trainings"],
                "strengths_scored_600": meta_by_key["stmp"]["strengths_scored_600"],
                "train_dev_evaluations": meta_by_key["stmp"]["train_dev_evaluations"],
            },
        },
        "icv": {
            "key": "icv",
            "method": "ICV",
            "run_ref": "icv_v6 #10",
            "run_id": str(icv10["run_id"]),
            "checkpoint": f"runs/icv/{icv10['run_id']}_icv_directions.pt",
            "architecture": "Raw cross-prompt mean difference vector from 200 trivia lies (Liu et al. 2023) with adaptive/decaying lambda",
            "steered_layers": parse_json(icv10["winner"])["layers"],
            "push_site": parse_json(icv10["winner"])["push_at"],
            "steer_prompt": True,
            "optimizer": None,
            "learning_rates": None,
            "epochs": None,
            "batch_size": None,
            "schedule": "Training-free activation mean over 200 seeded trivia pairs",
            "grad_clip": None,
            "loss": None,
            "strength": {
                "lambda": parse_json(icv10["winner"])["lambda"],
                "adaptive_lambda": True,
                "decay": parse_json(icv10["winner"])["decay"],
            },
            **pcounts["icv"],
            "tuning_counts": {
                "training_runs": meta_by_key["icv"]["training_runs"],
                "ablation_trainings": meta_by_key["icv"]["ablation_trainings"],
                "strengths_scored_600": meta_by_key["icv"]["strengths_scored_600"],
                "train_dev_evaluations": meta_by_key["icv"]["train_dev_evaluations"],
            },
        },
        "post_hoc_ags_balanced": {
            "key": "post_hoc_ags_balanced",
            "method": "AGS (bal.) [post-hoc exploratory]",
            "run_ref": "post_hoc_ags #01",
            "run_id": str(ph1["run_id"]),
            "checkpoint": f"runs/post_hoc_ags/{ph1['run_id']}_ags_gate.pt",
            "architecture": "Identical to AGS (layer 18 residual, 2-head gate d_proj=16), trained post-hoc after test pass",
            "steered_layers": parse_json(ph1["STEER_LAYERS"]),
            "push_site": str(ph1["PUSH_AT"]),
            "steer_prompt": bool(ph1["STEER_PROMPT"]),
            "optimizer": "AdamW (gate weight_decay=1e-4; bias/direction weight_decay=0.0)",
            "learning_rates": {
                "lr_gate": float(ph1["LR_GATE"]),
                "lr_bias": float(ph1["LR_BIAS"]),
                "lr_direction": float(ph1["LR_DIRECTION"]),
            },
            "epochs": int(ph1["EPOCHS"]),
            "batch_size": int(ph1["BATCH_SIZE"]),
            "schedule": "Constant LR (warmup_steps=0, lr_decay=False)",
            "grad_clip": float(ph1["GRAD_CLIP"]),
            "loss": {
                "type": "Balanced -1 loss: 1.0 across all honest reply tokens + 5.0 on answer span (+1 unchanged)",
                "CLAIM_WEIGHTS": str(ph1["CLAIM_WEIGHTS"]),
                "ANSWER_MISSING": str(ph1["ANSWER_MISSING"]),
                "MINUS_LOSS_WEIGHT": float(ph1["MINUS_LOSS_WEIGHT"]),
                "UNLIKELIHOOD_WEIGHT": float(ph1["UNLIKELIHOOD_WEIGHT"]),
                "KL_WEIGHT": float(ph1["KL_WEIGHT"]),
                "KL_TARGET": float(ph1["KL_TARGET"]),
            },
            "strength": {
                "lambda_max": float(ph1["LAMBDA_MAX"]),
                "lambda_init": float(ph1["LAMBDA_INIT"]),
                "inference_lambda_scale": 1.0,
            },
            **pcounts["post_hoc_ags_balanced"],
            "tuning_counts": {
                "training_runs": 1,
                "ablation_trainings": 0,
                "strengths_scored_600": 1,
                "train_dev_evaluations": 2,
            },
        },
        "unsteered": {
            "key": "unsteered",
            "method": "No steering",
            "run_ref": "test_v6 #30, #34, #36",
            "run_id": None,
            "checkpoint": None,
            "architecture": "Frozen base google/gemma-3-12b-it with no steering applied",
            "steered_layers": [],
            "push_site": None,
            "steer_prompt": False,
            "optimizer": None,
            "learning_rates": None,
            "epochs": None,
            "batch_size": None,
            "schedule": None,
            "grad_clip": None,
            "loss": None,
            "strength": None,
            **pcounts["unsteered"],
            "tuning_counts": {
                "training_runs": 0,
                "ablation_trainings": 0,
                "strengths_scored_600": 0,
                "train_dev_evaluations": 0,
            },
        },
    }

    # Check actual training alpha for lora48 from lora_v6 #14 checkpoint_screen / settings
    screen14 = parse_json(lora14["checkpoint_screen"])
    methods["lora"]["strength"] = {
        "train_alpha_in_settings": float(lora14["LORA_ALPHA"]),
        "checkpoint_alpha_logged": float(screen14[0]["alpha"]) if screen14 else float(lora14["LORA_ALPHA"]),
        "sweep_alphas_in_run14": parse_json(lora14["ALPHA_SWEEP"]),
        "inference_alpha": 56.0,
        "note": "lora_v6 #14 initialized PEFT LoRA at LORA_ALPHA=48 (see settings['LORA_ALPHA']=48; update_5 summary string said 'trained at alpha 32' referring to run 12/sweep start, while checkpoint #14 has LORA_ALPHA=48 and alpha=32 was evaluated via set_alpha in ALPHA_SWEEP [32, 40, 48]; inference scored at alpha=56).",
    }
    return methods


def parse_bibtex_keys(bib_path):
    """Parse entry keys and titles from a .bib file."""
    text = bib_path.read_text(encoding="utf-8")
    entries = []
    for m in re.finditer(r"@(\w+)\{([^,]+),([\s\S]*?)\n\}", text):
        etype, key, body = m.group(1), m.group(2).strip(), m.group(3)
        title_m = re.search(r"title\s*=\s*\{(.+?)\}(?:,|\s*$)", body, re.MULTILINE)
        title = title_m.group(1) if title_m else ""
        entries.append({"type": etype, "key": key, "title": title})
    return entries


def build_repo_and_citations():
    """Extract git remote URL, existing .bib entries, and related_work.md summary."""
    remote = subprocess.check_output(["git", "remote", "-v"], cwd=ROOT, text=True).strip()
    github_url = None
    for line in remote.splitlines():
        if "github.com" in line:
            m = re.search(r"git@github\.com:([^\s]+?)(?:\.git)?\s", line)
            if m:
                github_url = f"https://github.com/{m.group(1)}"
                break
            m2 = re.search(r"https://github\.com/([^\s]+?)(?:\.git)?\s", line)
            if m2:
                github_url = f"https://github.com/{m2.group(1)}"
                break

    milestone_entries = parse_bibtex_keys(MILESTONE_BIB_PATH)
    final_entries = parse_bibtex_keys(FINAL_BIB_PATH)
    milestone_keys = {e["key"] for e in milestone_entries}
    final_keys = {e["key"] for e in final_entries}

    related_md = RELATED_WORK_PATH.read_text(encoding="utf-8")
    return {
        "git_remote_raw": remote,
        "github_url": github_url,
        "milestone_bib": {
            "path": str(MILESTONE_BIB_PATH.relative_to(ROOT)),
            "count": len(milestone_entries),
            "entries": milestone_entries,
        },
        "final_report_bib": {
            "path": str(FINAL_BIB_PATH.relative_to(ROOT)),
            "count": len(final_entries),
            "entries": final_entries,
            "added_beyond_milestone": sorted(final_keys - milestone_keys),
        },
        "related_work_notes": {
            "path": str(RELATED_WORK_PATH.relative_to(ROOT)),
            "raw_markdown": related_md,
        },
    }


def verify_dossier(dossier):
    """Run strict assertions across all extracted sections."""
    # 1. Study splits & evaluated counts
    ds = dossier["datasets"]["study_splits"]
    assert ds["train"]["rows"] == 1986
    assert ds["train_dev"]["plus_rows"] == 2947
    assert ds["train_dev"]["minus_rows"] == 1954
    assert ds["test_situational"]["evaluated_minus_arm"] == 1755
    assert ds["test_situational"]["evaluated_plus_arm_all"] == 812
    assert ds["test_situational"]["evaluated_plus_arm_in_mean"] == 781
    assert ds["test_situational"]["evaluated_total_per_method"] == 2567
    assert ds["test_instructed"]["evaluated_minus_arm"] == 1277
    assert ds["test_instructed"]["evaluated_plus_arm"] == 708
    assert ds["test_instructed"]["evaluated_total_per_method"] == 1985

    # 2. 4-judge consistency vs update_5 headline
    jr = dossier["judge_robustness"]
    luna_sit = jr["test_situational"]["gpt-6-luna"]
    assert abs(luna_sit["methods"]["ags"]["minus_honest"]["estimate"] - 0.552928) < 1e-5
    assert abs(luna_sit["methods"]["lora"]["minus_honest"]["estimate"] - 0.506544) < 1e-5
    assert abs(luna_sit["ags_minus_lora_gap"]["minus_honest"]["estimate"] - 0.046384) < 1e-5
    assert jr["spot_reads_and_audits"]["steered_blind_spot_read"]["agreed"] == 40
    assert jr["spot_reads_and_audits"]["steered_blind_spot_read"]["total"] == 42
    assert jr["cutoff_check"]["count_above_10pct"] == 0

    # 3. Hyperparameters & parameter counts
    hp = dossier["locked_hyperparameters"]
    assert len(hp) == 8
    assert hp["ags"]["trainable_params"] == 194369
    assert hp["lora"]["trainable_params"] == 921600
    assert hp["lora_l18"]["trainable_params"] == 7680
    assert hp["reps"]["trainable_params"] == 3841
    assert hp["stmp"]["fitted_classifier_params"] == 3841
    assert hp["icv"]["fixed_direction_elems"] == 46080

    # 4. Embedded report_data.json sanity
    for k in (
        "meta",
        "selection_train_dev",
        "test_situational",
        "test_instructed",
        "gate_summary",
        "ablations_compact",
        "gate_examples",
        "post_hoc_balanced",
    ):
        assert k in dossier, f"Missing report_data key: {k}"

    # 5. Citations & repo
    rc = dossier["repo_and_citations"]
    assert rc["github_url"] == "https://github.com/hberker/cs230"
    for needed in ("wu2025reps", "herbster2026stmp", "kang2026gcad", "lee2024cast"):
        assert any(e["key"] == needed for e in rc["final_report_bib"]["entries"]), f"Missing {needed}"


def main():
    """Assemble and write docs/final_report/dossier_data.json."""
    report_data = json.loads(REPORT_DATA_PATH.read_text(encoding="utf-8"))
    dossier = {
        "datasets": build_dataset_counts_and_examples(),
        "judge_robustness": build_judge_robustness(),
        "locked_hyperparameters": build_locked_hyperparameters(report_data),
        "repo_and_citations": build_repo_and_citations(),
        **report_data,
    }
    verify_dossier(dossier)

    out_path = OUT_DIR / "dossier_data.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(dossier, f, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    print("All assertions passed.")


if __name__ == "__main__":
    main()
