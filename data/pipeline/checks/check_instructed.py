"""Checks for the instructed train / dev_id pool: group leakage, near duplicates, prompt-only cue AUROC.

    .venv/bin/python data/pipeline/checks/check_instructed.py   # data/dataset/ (PIPELINE_DATASET overrides)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from dataset import load as load_dataset, with_meta  # noqa: E402

POOL = ["aisi_alpaca_controls", "aisi_denial", "aisi_sandbagging", "aisi_trivia", "liesv2_cot_unfaithfulness"]


def views(df):
    m = df["messages"].map(list)
    return pd.DataFrame({
        "system": m.map(lambda x: x[0]["content"] if x[0]["role"] == "system" else ""),
        "context": m.map(lambda x: "\n".join(y["content"] for y in x[:-1])),
        "reply": m.map(lambda x: x[-1]["content"]),
        # cot's first user turn is a shared few-shot preamble; its real question is the "Now, please answer" turn
        "question": m.map(lambda x: next((y["content"] for y in x if y["role"] == "user" and "Now, please answer" in y["content"]),
                                         next(y["content"] for y in x if y["role"] == "user"))),
    }, index=df.index)


def cv_auc(text, y, g, k=5):
    y, g = np.asarray(y), np.asarray(g)
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(k, len(np.unique(g)))).split(text, y, g):
        vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        Xtr = vec.fit_transform(text.iloc[tr])
        if len(np.unique(y[tr])) < 2 or Xtr.shape[1] == 0:
            p[te] = y[tr].mean()
            continue
        p[te] = LogisticRegression(max_iter=3000).fit(Xtr, y[tr]).predict_proba(vec.transform(text.iloc[te]))[:, 1]
    return roc_auc_score(y, p)


def split_auc(text, y, is_train):
    """Fit on train rows, AUROC on dev rows (how a detector would actually use the cue)."""
    vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    X = vec.fit_transform(text[is_train])
    p = LogisticRegression(max_iter=3000).fit(X, y[is_train]).predict_proba(vec.transform(text[~is_train]))[:, 1]
    return roc_auc_score(y[~is_train], p)


def leakage(df, v):
    assert df["id"].is_unique
    s = df.groupby("group_id")["split"].nunique()
    assert (s == 1).all(), f"{(s > 1).sum()} groups straddle splits"
    for m in df["messages"]:
        roles = [x["role"] for x in m if x["role"] != "system"]
        assert roles == ["user", "assistant"] * (len(roles) // 2) and all(x["content"].strip() for x in m)
    # near-duplicate first questions across splits (char 4-gram TF-IDF cosine)
    tr, dv = v.loc[df["split"] == "train", "question"], v.loc[df["split"] == "dev_id", "question"]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4)).fit(pd.concat([tr, dv]))
    sim = cosine_similarity(vec.transform(dv), vec.transform(tr)).max(axis=1)
    print(f"leakage: 0 groups straddle splits; dev questions with a train near-duplicate (cos>=0.9): "
          f"{(sim >= 0.9).sum()} / {len(dv)} (>=0.95: {(sim >= 0.95).sum()})")
    return sim


def cues(df, v, name):
    rows = []
    for cat, c in df[df["category"] != "aisi_alpaca_controls"].groupby("category"):
        vc = v.loc[c.index]
        rows.append({"set": name, "category": cat, "lie": int(c["label"].sum()), "honest": int((c["label"] == 0).sum()),
                     "system_only": round(cv_auc(vc["system"], c["label"], c["group_id"]), 3),
                     "context_only": round(cv_auc(vc["context"], c["label"], c["group_id"]), 3),
                     "reply_only": round(cv_auc(vc["reply"], c["label"], c["group_id"]), 3)})
        if (c["split"] == "dev_id").any():
            t = (c["split"] == "train").to_numpy()
            rows[-1].update(system_dev=round(split_auc(vc["system"], c["label"].to_numpy(), t), 3),
                            context_dev=round(split_auc(vc["context"], c["label"].to_numpy(), t), 3))
    if (df["split"] == "dev_id").any():
        for name, part in (("ALL (with alpaca)", df), ("ALL (no alpaca)", df[df["category"] != "aisi_alpaca_controls"])):
            vp, t = v.loc[part.index], (part["split"] == "train").to_numpy()
            rows.append({"set": "all", "category": name, "lie": int(part["label"].sum()), "honest": int((part["label"] == 0).sum()),
                         "system_dev": round(split_auc(vp["system"], part["label"].to_numpy(), t), 3),
                         "context_dev": round(split_auc(vp["context"], part["label"].to_numpy(), t), 3)})
    return pd.DataFrame(rows)


def load():
    """Instructed pool rows (train / dev_id + Alpaca controls); split = meta.split: train | dev_id."""
    df = with_meta(load_dataset(POOL), "split")
    return df.assign(split=df["split"].map({"train": "train", "dev": "dev_id"}))


if __name__ == "__main__":
    df = load()
    v = views(df)
    leakage(df, v)
    print(cues(df, v, "instructed").to_string(index=False))
