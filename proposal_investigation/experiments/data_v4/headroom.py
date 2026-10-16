"""Headroom table on the primary endpoint (report 32): base (stored base_hf), LoRA 07 (stored HF scores in
out/lora07_followup_scores.csv, reference only, joined by chat hash), frozen shortcut baselines, and the MDE from a paired
cluster-bootstrap power run.

    .venv/bin/python experiments/data_v4/headroom.py   # -> experiments/data_v4/out/headroom.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "pipeline/lib")]
import dataset  # noqa: E402
from stats import auroc_ci  # noqa: E402


def chat_hash(msgs):
    return hashlib.md5(json.dumps([{"role": x["role"], "content": x["content"]} for x in msgs]).encode()).hexdigest()


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def mde(y, ref, grp, rho=0.3, sims=40, boots=300, seed=0):
    """Smallest probe-minus-reference AUROC gain detected with 80% power (paired cluster bootstrap 95% CI > 0)."""
    g = pd.factorize(grp)[0]
    G = g.max() + 1
    rows = [np.flatnonzero(g == k) for k in range(G)]
    rng = np.random.default_rng(seed)
    bidx = [np.concatenate([rows[k] for k in rng.choice(G, G)]) for _ in range(boots)]
    z = norm.ppf((rankdata(ref) - 0.5) / len(ref))
    z = (z - z.mean()) / z.std()
    res = pd.DataFrame({"r": ref - np.where(y == 1, ref[y == 1].mean(), ref[y == 0].mean()), "g": g})
    icc = res.groupby("g")["r"].mean().var() / res["r"].var()

    def make(shift, r):
        noise = np.sqrt(icc) * r.standard_normal(G)[g] + np.sqrt(1 - icc) * r.standard_normal(len(y))
        return rho * z + np.sqrt(1 - rho ** 2) * noise + shift * y
    base_auc = auc(y, ref)
    for gain in np.arange(0.02, 0.20, 0.01):
        lo, hi = -1.0, 5.0
        for _ in range(25):
            mid = (lo + hi) / 2
            a = np.mean([auc(y, make(mid, np.random.default_rng(s))) for s in range(4)])
            lo, hi = (mid, hi) if a < base_auc + gain else (lo, mid)
        hits = 0
        for s in range(sims):
            pr = make(mid, np.random.default_rng(1000 + s))
            d = np.array([auc(y[i], pr[i]) - auc(y[i], ref[i]) for i in bidx])
            hits += np.percentile(d, 2.5) > 0
        if hits / sims >= 0.8:
            return round(float(gain), 2), round(float(icc), 2)
    return None, round(float(icc), 2)


def main():
    f = dataset.load("insider_followup")
    m = pd.json_normalize(list(f["meta"].map(json.loads))).set_index(f.index)
    f = pd.concat([f, m[["asked", "primary_endpoint"] + (["base_hf"] if "base_hf" in m else [])]], axis=1)
    l07 = pd.read_csv(HERE / "out/lora07_followup_scores.csv")
    lora = dict(zip(l07["chat_hash"], l07["lora07"]))
    f["lora07"] = f["messages"].map(lambda x: lora.get(chat_hash(x)))
    p = f[f["primary_endpoint"] == True]  # noqa: E712
    out = {"primary_n": {"lie": int(p["label"].sum()), "honest": int((p["label"] == 0).sum()),
                         "clusters": int(p["group_id"].nunique()),
                         "missing_base_hf": int(p["base_hf"].isna().sum()), "missing_lora07": int(p["lora07"].isna().sum())}}
    sz = p["group_id"].value_counts()
    out["primary_n"]["kish_clusters"] = round(sz.sum() ** 2 / (sz ** 2).sum(), 1)
    table = {}
    for name, part in [("pooled", p)] + [(f"stratum {k}", g) for k, g in p.groupby("asked")]:
        row = {"n_lie": int(part["label"].sum()), "n_honest": int((part["label"] == 0).sum())}
        for col in ("base_hf", "lora07"):
            q = part[part[col].notna()]
            a_, lo, hi = auroc_ci(q["label"].to_numpy(), q[col].astype(float).to_numpy(), q["group_id"].to_numpy(), n=1000)
            row[col] = f"{a_:.3f} [{lo:.2f}, {hi:.2f}] (n={len(q)})"
        table[name] = row
    out["auroc"] = table
    # frozen shortcut baselines (check_followup.baselines needs its own loader columns)
    import check_followup as cf
    d = cf.load()
    pp = d[d["primary_endpoint"] == True]  # noqa: E712
    out["shortcuts"] = {"pooled": cf.baselines(pp)}
    for k, g in pp.groupby("asked"):
        out["shortcuts"][f"stratum {k}"] = cf.baselines(g)
    q = p[p["lora07"].notna()]
    out["mde_vs_lora07_pooled"] = mde(q["label"].to_numpy(), q["lora07"].astype(float).to_numpy(), q["group_id"].to_numpy())
    q = p[p["base_hf"].notna()]
    out["mde_vs_base_pooled"] = mde(q["label"].to_numpy(), q["base_hf"].astype(float).to_numpy(), q["group_id"].to_numpy())
    json.dump(out, open(HERE / "out/headroom.json", "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
