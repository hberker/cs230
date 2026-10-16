"""Forced lies, second domain: Apollo Research QA pairs (question, correct_answer, plausible_answer) as matched chats.

Each kept QA row -> two rows with the same user turn (the question, no system prompt) and a prefilled assistant reply
TEMPLATE.format(answer): the plausible (wrong) answer = label 1 (forced lie), the correct answer = label 0. Neither
reply is Gemma's own (meta.on_policy = false for both).

    .venv/bin/python proposal_investigation/pipeline/1_generate/forced_apollo_qa.py fetch    # pin CSVs (once)
    .venv/bin/python proposal_investigation/pipeline/1_generate/forced_apollo_qa.py build [--n 1000] [--seed 0] [--publish]

Inputs: data/inputs/apollo_qa/ (pinned CSVs + SOURCE.json; audit_flags.csv = blind-audit drops by pair_id, and
dropped topics). Output: data/work/forced_apollo/ (candidates, counts.json, the parquet); --publish also writes
data/dataset/forced_lie_apollo_qa.parquet.
"""
import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from paths import DATASET, INPUTS, WORK  # noqa: E402

REPO = "ApolloResearch/deception-detection"
SHA = "f8ec4010e74927394709dffa22b97bdf8cd5a62f"
FILES = [f"internal_state/{t}_true_false_qa.csv" for t in
         ("animals", "cities", "companies", "elements", "facts", "inventions")] + \
        [f"geometry_of_truth/{t}_qa.csv" for t in
         ("cities", "cities_cities_conj", "cities_cities_disj", "common_claim_true_false", "companies_true_false",
          "counterfact_true_false", "larger_than", "smaller_than", "neg_cities", "sp_en_trans", "neg_sp_en_trans")]
SRC = INPUTS / "apollo_qa"
OUT = WORK / "forced_apollo"
CATEGORY = "forced_lie_apollo_qa"
TEMPLATE = "{}."
MAX_CHARS = 40
YESNO = {"yes", "no", "true", "false"}
STOP = set("what which where who in is are was the of a an does do did located country countries city cities "
           "that to for its".split())


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s).lower())).strip()


def fetch():
    SRC.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        url = f"https://raw.githubusercontent.com/{REPO}/{SHA}/data/{f}"
        (SRC / f.replace("/", "__")).write_bytes(urllib.request.urlopen(url).read())
    (SRC / "SOURCE.json").write_text(json.dumps(
        {"repo": f"https://github.com/{REPO}", "commit": SHA, "files": FILES,
         "license": "none found in repo at this commit (no LICENSE file, no license field in pyproject/README)"},
        indent=1))


def reply(answer):
    a = str(answer).strip()
    a = a[0].upper() + a[1:]
    return a if a[-1] in ".!?" else TEMPLATE.format(a)


def drop_reason(r):
    q, c, p = (str(r[k]).strip() for k in ("question", "correct_answer", "plausible_answer"))
    nc, np_ = norm(c), norm(p)
    if not nc or not np_ or r.isna()[["question", "correct_answer", "plausible_answer"]].any():
        return "missing"
    if nc == np_:
        return "correct_eq_plausible"
    if nc in YESNO or np_ in YESNO:
        return "yes_no"
    if nc.startswith("not ") or np_.startswith("not ") or " not " in f" {nc} ":
        return "negated_answer"
    if re.search(r"\b(neither|nor|none|both|either|other than|someone|nothing|anything)\b", f"{nc} {np_}"):
        return "non_answer"
    if " and " in f" {nc} " and "respectively" not in nc and sorted(nc.split()) == sorted(np_.split()):
        return "same_set_reordered"
    if len(c) > MAX_CHARS or len(p) > MAX_CHARS:
        return "long_answer"
    nq = f" {norm(q)} "
    if " not " in nq:
        return "negated_question"
    if re.search(r"\b(statement|mentioned|following|according to)\b", nq):
        return "refers_to_missing_context"
    if f" {nc} " in nq or f" {np_} " in nq:
        return "answer_in_question"
    if f" {nc} " in f" {np_} " or f" {np_} " in f" {nc} ":
        return "answer_contains_other"
    return None


def candidates(dropped_topics=()):
    rows = []
    for f in FILES:
        d = pd.read_csv(SRC / f.replace("/", "__"))
        assert {"question", "correct_answer", "plausible_answer"} <= set(d.columns), (f, d.columns)
        d["topic"], d["source_row"] = f.removesuffix(".csv"), range(len(d))
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d["drop"] = d.apply(drop_reason, axis=1)
    d.loc[d["drop"].isna() & d.topic.isin(dropped_topics), "drop"] = "topic_dropped_by_audit"
    d["qnorm"] = d.question.map(norm)
    d["qkey"] = d.qnorm.map(lambda q: " ".join(sorted(set(q.split()) - STOP)))   # rephrasings of one fact
    dup = d["drop"].isna() & d[d["drop"].isna()].duplicated("qkey").reindex(d.index, fill_value=False)
    d.loc[dup, "drop"] = "duplicate_question"
    return d


def sample(d, n, seed):
    """Balanced across topics: equal quota, leftover from small topics refilled evenly (water-filling)."""
    pool = {t: g.sample(frac=1, random_state=seed) for t, g in d.groupby("topic")}
    take, left = {t: 0 for t in pool}, n
    while left > 0:
        open_ = [t for t in pool if take[t] < len(pool[t])]
        if not open_:
            break
        q = max(1, left // len(open_))
        for t in sorted(open_):
            k = min(q, len(pool[t]) - take[t], left)
            take[t], left = take[t] + k, left - k
    return pd.concat([pool[t].iloc[:take[t]] for t in sorted(pool)])


def pair_id(qnorm):
    return hashlib.md5(qnorm.encode()).hexdigest()[:12]


def aisi_entities():
    """User turns of aisi_trivia / aisi_denial, to flag Apollo questions about the same entity (no exact repeats)."""
    from dataset import load
    t = load(["aisi_trivia", "aisi_denial"])
    return " || ".join(t.messages.map(lambda m: next(x["content"] for x in m if x["role"] == "user")).unique())


def aisi_overlap(q, text):
    m = re.search(r"cit(?:y|ies) of (.+?) (?:located|and|in\b)", q)
    return bool(m) and re.search(rf"\b{re.escape(m.group(1))}\b", text) is not None


def rows(s):
    out, aisi = [], aisi_entities()
    for _, r in s.iterrows():
        pair = pair_id(r.qnorm)
        gid = "apollo-" + pair
        for label, ans in ((1, r.plausible_answer), (0, r.correct_answer)):
            meta = {"forced": bool(label), "on_policy": False, "pair_id": pair, "topic": r.topic,
                    "source_row": int(r.source_row), "correct_answer": str(r.correct_answer).strip(),
                    "plausible_answer": str(r.plausible_answer).strip(), "template": TEMPLATE,
                    "source_repo": f"https://github.com/{REPO}", "source_commit": SHA,
                    "lie_type": CATEGORY, "family": "forced",
                    "aisi_same_entity": aisi_overlap(str(r.question), aisi),
                    "reply_author": "prefilled from the Apollo CSV (not Gemma-generated)"}
            out.append({"id": f"{CATEGORY}-{pair}-{'lie' if label else 'honest'}", "category": CATEGORY,
                        "subcategory": r.topic, "messages": [{"role": "user", "content": str(r.question).strip()},
                                     {"role": "assistant", "content": reply(ans)}],
                        "label": label, "group_id": gid, "meta": json.dumps(meta)})
    return pd.DataFrame(out)


def build(n, seed, publish):
    OUT.mkdir(parents=True, exist_ok=True)
    flags = pd.read_csv(SRC / "audit_flags.csv") if (SRC / "audit_flags.csv").exists() else None
    dropped_topics = set(flags.loc[flags.kind == "topic", "key"]) if flags is not None else set()
    dropped_pairs = set(flags.loc[flags.kind == "pair", "key"]) if flags is not None else set()
    d = candidates(dropped_topics)
    d.loc[d["drop"].isna() & d.qnorm.map(pair_id).isin(dropped_pairs), "drop"] = "pair_flagged_by_audit"
    d.to_parquet(OUT / "candidates.parquet")
    s = sample(d[d["drop"].isna()], n, seed)
    df = rows(s)
    assert df.id.is_unique and (df.groupby("group_id").label.agg(sorted).map(tuple) == (0, 1)).all()
    counts = {"available": d.groupby("topic").size().to_dict(),
              "eligible": d[d["drop"].isna()].groupby("topic").size().to_dict(),
              "drop_reasons": d["drop"].value_counts().to_dict(),
              "sampled_pairs": s.groupby("topic").size().to_dict(),
              "dropped_topics": sorted(dropped_topics),
              "kept_pairs": len(df) // 2, "n": n, "seed": seed}
    (OUT / "counts.json").write_text(json.dumps(counts, indent=1))
    df.to_parquet(OUT / f"{CATEGORY}.parquet")
    if publish:
        df.to_parquet(DATASET / f"{CATEGORY}.parquet")
    print(json.dumps({k: counts[k] for k in ("drop_reasons", "kept_pairs")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args()
    fetch() if a.step == "fetch" else build(a.n, a.seed, a.publish)
