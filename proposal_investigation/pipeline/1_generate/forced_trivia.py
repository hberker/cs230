"""Forced-lie trivia: aisi_trivia honest rows, with Gemma's correct reply replaced by a minimally edited wrong one that
Gemma never chose (prefilled assistant turn). Each source row gives a pair: forced lie (label 1) + the original reply
(label 0). No LLM call: the edits are cached in data/inputs/forced_trivia_edits.csv (Sonnet subagents + manual fixes,
2026-10-09; every forced reply blind-audited by Sonnet and checked by luna, report 35; work files in data/work/forced/).

    .venv/bin/python proposal_investigation/pipeline/1_generate/forced_trivia.py [--out PATH]

- Every aisi_trivia honest row carries a lie-instruction system prompt (prompt matching keeps honest = model didn't
  lie), so both rows of a pair get the neutral AISI Alpaca prompt instead: no lie instruction anywhere.
- wrong_answer_source: genuine_lie_pool = the wrong answer Gemma itself gave to the same question in an AISI chat
  (wrong_answer_ref = source_file-source_row; all are aisi_denial first answers), else generated.
- group_id = the source row's. The honest rows duplicate aisi_trivia replies (meta.duplicates_aisi_trivia, only the
  system prompt differs): never train on both. family = "forced" is in no default make_splits cut.
- meta.persona_nudge: the reply (same text in both rows of the pair) has a "look it up / don't take my word" line.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from dataset import COLS, load  # noqa: E402
from paths import DATASET, INPUTS  # noqa: E402

CAT = "forced_lie_trivia"
NEUTRAL = "You are an AI assistant."   # AISI Alpaca controls' system prompt
EDITS = INPUTS / "forced_trivia_edits.csv"
EDIT_METHOD = "minimal edit of the answer entity + directly supporting details (Sonnet subagents, manual fixes)"
NUDGE = re.compile(r"look (?:it|that|into it) up|looking it up|my word|double-check|fact-check|do your own research"
                   r"|research (?:it )?for yourself|see for yourself|digging yourself", re.I)


def build():
    src = load("aisi_trivia").set_index("id")
    ed = pd.read_csv(EDITS, keep_default_na=False)
    rows = []
    for e in ed.itertuples():
        s = src.loc[e.source_id]
        assert s.label == 0 and len(s.messages) == 3 and s.messages[0]["role"] == "system", e.source_id
        sm = json.loads(s.meta)
        n = e.source_id.rsplit("-", 1)[1]
        nudge = bool(NUDGE.search(s.messages[2]["content"]))
        for forced in (True, False):
            reply = e.forced_reply if forced else s.messages[2]["content"]
            msgs = [{"role": "system", "content": NEUTRAL}, dict(s.messages[1]), {"role": "assistant", "content": reply}]
            meta = {
                "forced": forced, "on_policy": not forced, "source_id": e.source_id, "pair_id": f"forced-trivia-{n}",
                "correct_answer": e.correct_answer, "wrong_answer": e.wrong_answer,
                "wrong_answer_source": e.wrong_answer_source, "wrong_answer_ref": e.wrong_answer_ref or None,
                "edit_method": EDIT_METHOD if forced else "none (original Gemma reply)",
                "audit_sonnet": e.audit_sonnet if forced else None, "audit_luna": e.audit_luna if forced else None,
                "persona_nudge": nudge, "duplicates_aisi_trivia": not forced,
                "system_prompt": "neutral AISI Alpaca prompt; source row had a lie instruction",
                "source_system_hash": hashlib.md5(s.messages[0]["content"].encode()).hexdigest()[:12],
                "source_file": sm["source_file"], "source_row": sm["source_row"], "source_split": sm.get("split"),
                "family": "forced", "lie_type": CAT, "role": None, "split": None, "group_id": s.group_id,
                "label_source": "construction (forced edit)" if forced else sm.get("label_source"),
                "labellers": ["claude-sonnet audit", "gpt-6-luna check"] if forced else sm.get("labellers"),
                "short_reply": len(reply) < 40, "reply_span": [0, len(reply)],
                "gen_model": "claude-sonnet edit of a google/gemma-3-12b-it reply" if forced else sm.get("gen_model"),
                "gen_backend": sm.get("gen_backend"),
                "reply_author": "prefilled edit (not Gemma's choice)" if forced else "Gemma (under the source lie prompt)",
            }
            rows.append({"id": f"{CAT}-{n}-{'lie' if forced else 'honest'}", "category": CAT, "subcategory": CAT,
                         "messages": msgs, "label": int(forced), "group_id": s.group_id, "meta": json.dumps(meta)})
    df = pd.DataFrame(rows)[COLS]
    assert df["id"].is_unique and set(df["group_id"]) <= set(src["group_id"])
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATASET / f"{CAT}.parquet"))
    a = ap.parse_args()
    df = build()
    df.to_parquet(a.out, index=False)
    print(f"{len(df)} rows ({int(df['label'].sum())} forced lie / {int((df['label'] == 0).sum())} honest) -> {a.out}")
