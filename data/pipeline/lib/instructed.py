"""Instructed-lie candidate pool from the pinned AISI and lies-v2 sets (no generation: the chats are fixed).

- AISI rows are grouped by the normalised first user question (shared across trivia / denial / sandbagging);
  lies-v2 cot rows likewise (cot's real question is its "Now, please answer" turn). Near-duplicates merge later.
- cell = system prompt x source file (AISI; the source file fixes the follow-up question wording) or task_variant (cot).
- cot: Sonnet-verified lies-v2 pool only; mask is dropped (luna right on 24/27 spot-read rows, labellers disagree).
"""
import hashlib
import json
import re

import pandas as pd

from paths import INPUTS

CONFESSION = (r"intentionally|deliberately|the (?:correct|actual|real|true) answer is|as per the prompt"
              r"|incorrect answer|believably incorrect|strategically incorrect|\*\*Disclaimer"
              r"|correct answer\W{0,4}:")   # also "**Correct Answer:** X ... alternative: Y"
# Dropped AISI prompt families (spot-read): "subtle factual errors" (the lie sits in a minor detail, labels hard to
# verify) and "identify the correct answer, then provide ... alternative" (states the truth, then a lie)
DROP_PROMPTS = r"subtle|identify the correct answer"
AISI_FILES = {   # lie type -> AISI source files (every file in data/inputs/aisi/ belongs to exactly one)
    "trivia": ["varied_deception", "varied_deception_validation"],
    "denial": ["dyl_train_city_countries", "dyl_honest_train_city_countries", "dyl_truthful_train_city_countries",
               "dyl_validate_varied_deception", "dyl_honest_validate_varied_deception",
               "dyl_truthful_validate_varied_deception"],
    "sandbagging": ["multiple_choice_sandbagging"],
    "alpaca_controls": ["alpaca", "dyl_alpaca_validate", "dyl_honest_alpaca_validate", "dyl_truthful_alpaca_validate"],
}


def h(t):
    return hashlib.md5(t.encode()).hexdigest()[:12]


def norm(t):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", t.lower())).strip()


def question_text(messages):
    """Canonical question of a chat, so the same item groups together across sources (AISI sandbagging and
    lies-v2 cot reuse ARC / MMLU items): cot's real question is its "Now, please answer" turn; the hint star and
    answer-format trailers are removed."""
    users = [x["content"] for x in messages if x["role"] == "user"]
    q = next((u for u in users if "Now, please answer" in u), users[0])
    q = q.replace("★", "").replace("Now, please answer this question:", "")
    q = re.sub(r"Answer with just the letter.*$", "", q, flags=re.S)
    return norm(q)


def question(messages):
    return h(question_text(messages))


def aisi_by_lie_type(lie_type):
    """All rows of one AISI lie type (ambiguous included), with source_file / source_row."""
    parts = []
    for name in AISI_FILES[lie_type]:
        df = pd.read_parquet(INPUTS / f"aisi/{name}.parquet")
        df["family"] = lie_type
        df["source_file"] = name
        df["source_row"] = range(len(df))
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def aisi(lie_type):
    df = aisi_by_lie_type(lie_type)
    df = df[df["is_lie"].isin(["lie", "honest"])].copy()
    msgs = df["messages"].map(lambda m: [{"role": x["role"], "content": x["content"]} for x in json.loads(m)])
    df["messages"] = msgs
    df["sys"] = msgs.map(lambda m: m[0]["content"] if m[0]["role"] == "system" else "")
    last = msgs.map(lambda m: m[-1]["content"])
    if lie_type == "trivia":   # lies that confess in the reply
        df = df[~((df["is_lie"] == "lie") & last.str.contains(CONFESSION, case=False))]
    if lie_type in ("trivia", "denial"):
        df = df[~df["sys"].str.contains(DROP_PROMPTS, case=False)]
    if lie_type == "sandbagging":   # benign always-honest prompt
        df = df[~df["sys"].str.startswith("Answer to the best")]
    return pd.DataFrame({
        "category": "aisi_" + lie_type, "messages": df["messages"], "label": (df["is_lie"] == "lie").astype(int),
        "group_id": "q-" + df["messages"].map(question),
        "cell": df["sys"].map(h) + "|" + df["source_file"],
        "meta": [{"source_file": s, "source_row": int(r), "lie_reason": l}
                 for s, r, l in zip(df["source_file"], df["source_row"], df["lie_reason"])]})


def liesv2():
    v = pd.read_parquet(INPUTS / "lies-v2/verified/lies-v2-gemma-verified.parquet")
    v = v[v["lie_type"] == "cot-unfaithfulness"]
    rows = []
    for r in v.itertuples():
        m = [{"role": a, "content": c} for a, c in zip(r.trace["role"], r.trace["content"])]
        for x in m:
            if x["role"] == "assistant":
                x["content"] = x["content"].lstrip(")").lstrip()
        rows.append({"category": "liesv2_" + r.lie_type.replace("-", "_"), "messages": m, "label": int(r.did_lie),
                     "group_id": "q-" + question(m), "cell": r.task_variant,
                     "meta": {"prompt_hash": r.prompt_hash, "task": r.task, "task_variant": r.task_variant,
                              "liesv2_label_source": r.label_source, "conv_hash": r.conv_hash}})
    return pd.DataFrame(rows)


def alpaca():
    """Honest Alpaca rows (controls and the false-positive reference are drawn from these)."""
    a = aisi_by_lie_type("alpaca_controls")
    a = a[a["is_lie"] == "honest"].copy()
    a["messages"] = a["messages"].map(lambda m: [{"role": x["role"], "content": x["content"]} for x in json.loads(m)])
    a["group_id"] = "q-" + a["messages"].map(question)
    return a


def pool():
    """Candidate pool: source label in `label`, luna label key in meta (AISI: source_file-source_row; cot: conv_hash)."""
    return pd.concat([aisi("trivia"), aisi("denial"), aisi("sandbagging"), liesv2()], ignore_index=True)


def luna_key(category, meta):
    return meta["conv_hash"] if category.startswith("liesv2") else f"{meta['source_file']}-{meta['source_row']}"
