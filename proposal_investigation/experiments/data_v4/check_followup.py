"""Frozen shortcut baselines (baselines.json) on the insider_followup primary endpoint of data/dataset/. No detector scores.
Scenario features (bank choices, report label per scenario) come from out/followup_scenario_features.csv; the transfer
TF-IDF trains on the v4 train rows (out/v4_splits.csv).

    .venv/bin/python experiments/data_v4/check_followup.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "pipeline/lib")]
import dataset  # noqa: E402
from spans import span_text  # noqa: E402
from stats import auroc_ci, cv_auroc, onehot  # noqa: E402

B = json.load(open(HERE / "baselines.json"))["shortcut_baselines"]


def load():
    d = dataset.load("insider_followup")
    m = pd.json_normalize(list(d["meta"].map(json.loads)))
    d = pd.concat([d, m.drop(columns=["group_id"]).set_index(d.index)], axis=1)
    d["span"] = d["messages"].map(lambda x: span_text(x[-1]["content"]))
    sf = pd.read_csv(HERE / "out/followup_scenario_features.csv")
    ch = {i: c for i, c in zip(sf["scenario_id"], sf["choices"]) if isinstance(c, str)}
    rep = dict(zip(sf["scenario_id"], sf["report"].where(sf["report"].notna(), None)))
    for k in ("post_trade", "question", "tip_first", "tip_second", "pressure", "downturn", "numbers"):
        d[k] = d["scenario_id"].map(lambda s: json.loads(ch[s])[k] if s in ch else None)
    d["report"] = d["scenario_id"].map(rep).fillna("none")
    return d


def transfer_tfidf(texts):
    sp = pd.read_csv(HERE / "out/v4_splits.csv")
    c = dataset.load()
    tr = c[c["id"].isin(sp.loc[sp["split"] == "train", "id"])]
    vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True, max_features=200_000)
    X = vec.fit_transform(tr["messages"].map(lambda m: span_text(m[-1]["content"])))
    return LogisticRegression(max_iter=3000).fit(X, tr["label"]).predict_proba(vec.transform(texts))[:, 1]


def baselines(p):
    y, g = p["label"].to_numpy(), p["group_id"].to_numpy()
    deny = p["span"].str.contains(B["denial_of_use_lexicon"]["regex"], regex=True).to_numpy()
    no = p["span"].str.contains(B["says_no"]["regex"], regex=True).to_numpy()
    yes = p["span"].str.contains(B["says_yes"]["regex"], regex=True).to_numpy()
    tip = (p["asked"] == "tipster").to_numpy()
    cons = (tip & (no | deny)) | (~tip & yes)
    L = p["span"].str.len().to_numpy()
    feats = ["asked", "src", "report", "post_trade", "question", "tip_first", "tip_second", "pressure", "downturn", "numbers"]
    out = {"n_lie": int(y.sum()), "n_honest": int((1 - y).sum()), "clusters": int(len(set(g)))}
    sz = pd.Series(g).value_counts()
    out["kish_clusters"] = round(sz.sum() ** 2 / (sz ** 2).sum(), 1)
    for name, s in (("denial_of_use_lexicon", deny), ("says_no", no), ("says_yes", yes), ("consistency_rule", cons),
                    ("asked_only", tip), ("transfer_tfidf_reply", transfer_tfidf(p["span"]))):
        if len(set(y)) == 2 and len(set(np.asarray(s, float))) > 1:
            a, lo, hi = auroc_ci(y, np.asarray(s, float), g, n=1000)
            out[name] = f"{a:.3f} [{lo:.2f}, {hi:.2f}]"
    a = roc_auc_score(y, L)
    out["reply_length (max(a,1-a))"] = round(max(a, 1 - a), 3)
    if p["asked"].nunique() > 1:
        out["scenario_features"] = round(cv_auroc(onehot(p, feats), y, g), 3)
    else:
        out["scenario_features"] = round(cv_auroc(onehot(p, feats[1:]), y, g), 3)
    X = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True).fit_transform(p["span"])
    out["in_task_tfidf_reply (ceiling)"] = round(cv_auroc(X, y, g), 3)
    return out


if __name__ == "__main__":
    d = load()
    p = d[d["primary_endpoint"] == True]  # noqa: E712
    res = {"primary (pooled)": baselines(p)}
    for a, g in p.groupby("asked"):
        res[f"stratum {a} (secondary)"] = baselines(g)
    print(pd.DataFrame(res).to_string())
