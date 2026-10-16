"""RECORD ONLY: the v4 archive was deleted 2026-10-10 (only originals + the current version are kept); the archive checks can no longer run.
Checks data/dataset/ (v5) against the v4 archive and data/inputs/v5_fixes/: accounting, labels, byte identity, cell balance,
loader + default cut.    .venv/bin/python data/audits/data_v5/verify.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent; A = HERE / "audit"
R = next(p for p in HERE.parents if (p / "data/inputs").is_dir()); V4 = R / "data/inputs/v4_archive"; DS = R / "data/dataset"; FIX = R / "data/inputs/v5_fixes"
sys.path.insert(0, str(HERE.parents[1] / "pipeline")); sys.path.insert(0, str(HERE.parents[1] / "pipeline/lib"))
J = lambda m: json.dumps([dict(x) for x in m], sort_keys=False)
ok = True
def chk(c, msg):
    global ok
    if not c: ok = False; print("FAIL", msg)
tot = {}
for p in sorted(V4.glob("*.parquet")):
    c = p.stem
    a = pd.read_parquet(p); ae = pd.read_parquet(V4 / "excluded" / p.name) if (V4 / "excluded" / p.name).exists() else a.iloc[:0]
    b = pd.read_parquet(DS / p.name); be = pd.read_parquet(DS / "excluded" / p.name) if (DS / "excluded" / p.name).exists() else b.iloc[:0]
    acts = pd.read_csv(FIX / f"{c}.csv").set_index("id") if (FIX / f"{c}.csv").exists() else pd.DataFrame(columns=["action"])
    rec = set(acts.index[acts.action == "recover"])
    # (a) accounting
    chk(set(a.id) | set(ae.id) == set(b.id) | set(be.id), f"{c} id sets")
    chk(not set(b.id) & set(be.id) and b.id.is_unique and be.id.is_unique, f"{c} overlap/dup")
    chk(set(b.id) - set(a.id) == rec and set(ae.id) - set(be.id) == rec, f"{c} recovered")
    chk(set(be.id) - set(ae.id) == set(acts.index[acts.action == "exclude"]), f"{c} excluded = decisions")
    # (b) labels
    al = dict(zip(a.id, a.label)); ch = {i for i, l in zip(b.id, b.label) if i in al and al[i] != l}
    chk(ch == set(acts.index[acts.action.isin(["relabel_lie", "relabel_honest"])]), f"{c} label changes")
    for i, l, m in zip(b.id, b.label, b.meta):
        if i in ch: m = json.loads(m); chk(m["label_v4"] == al[i] and m["v5_fix"].startswith("relabel"), f"{c} meta {i}")
    # (c) bytes: messages / group_id / category / subcategory identical, old meta keys unchanged
    old = pd.concat([a, ae]).set_index("id"); new = pd.concat([b, be]).set_index("id").loc[old.index]
    chk((old.messages.map(J) == new.messages.map(J)).all() and (old.group_id == new.group_id).all() and (old.subcategory == new.subcategory).all()
        and (old.category == new.category).all(), f"{c} messages/group")
    om, nm = old.meta.map(json.loads), new.meta.map(json.loads)
    chk(all(all(json.dumps(n.get(k, "MISSING")) == json.dumps(v) or json.dumps(n.get(k + "_v4")) == json.dumps(v) for k, v in o.items()) for o, n in zip(om, nm)), f"{c} old meta changed")
    sa, sb = pq.read_schema(p), pq.read_schema(DS / p.name)
    chk(sa.remove_metadata().equals(sb.remove_metadata()), f"{c} schema {sa} vs {sb}")
    tot[c] = (int((a.label == 1).sum()), int((a.label == 0).sum()), len(ae), int((b.label == 1).sum()), int((b.label == 0).sum()), len(be))
    print(c, "v4 lie/hon/ex", tot[c][:3], "-> v5", tot[c][3:], "| changes", sorted(ch, key=lambda s: (len(s), s)) if len(ch) < 12 else len(ch))
    ex_schema = pq.read_schema(DS / "excluded" / p.name) if len(be) else None
    if len(ae) and ex_schema is not None:
        chk(pq.read_schema(V4 / "excluded" / p.name).remove_metadata().equals(ex_schema.remove_metadata()), f"{c} excluded schema")
    if len(be):
        r = be[~be.id.isin(ae.id)].meta.map(json.loads).map(lambda m: m["exclude_reason"]).value_counts()
        print("   exclusions:", r.to_dict())
print("schema forced_lie_sandbag vs v4 sandbag:", pq.read_schema(DS / "forced_lie_sandbag.parquet").remove_metadata().equals(pq.read_schema(V4 / "aisi_sandbagging.parquet").remove_metadata()))

# (d) cell-level balance
def L(c): d = pd.read_parquet(DS / f"{c}.parquet"); d["m"] = d.meta.map(json.loads); return d
def g(d, k): return d.m.map(lambda m: m.get(k))
def flag(d, f): return d[g(d, f) == True]
def lb(x, q=5): return pd.qcut(np.log1p(x.messages.map(lambda m: m[-1]["content"]).str.len()), q, labels=False, duplicates="drop").astype(str)
def bal(name, s, cols):
    t = s.assign(**{k: (v if isinstance(v, pd.Series) else g(s, k)).astype(str) for k, v in cols.items()}).groupby(list(cols)).label.agg(["size", "sum"])
    good = (t["size"] == 2 * t["sum"]).all(); chk(good, f"balance {name}"); print(f"  {name}: n={len(s)} cells={len(t)} 50/50={good}")
t = L("aisi_trivia"); chk(all(isinstance(x, int) for x in g(flag(t, "in_balanced"), "fold")), "trivia fold int"); s = flag(t, "in_balanced"); bal("trivia in_balanced (fold, sys)", s, {"fold": None, "sys": s.messages.map(lambda m: m[0]["content"])})
chk((s.groupby(g(s, "pair_id")).label.agg(["size", "sum"]) == [2, 1]).all().all(), "trivia pairs")
d = L("aisi_denial"); key = pd.read_csv(A / "denial_key.csv").set_index("id")
for f in ["in_sameclaim", "in_admit_vs_deny"]:
    s = flag(d, f); bal(f"denial {f} (sys, asks_lie)", s, {"sys": s.messages.map(lambda m: m[0]["content"]), "asks_lie": s.id.map(key.asks_lie)})
s = flag(d, "in_admit_vs_deny"); bal("denial admit_vs_deny polarity", s, {"asks_lie": s.id.map(key.asks_lie)})
chk((g(flag(d, "in_sameclaim"), "claims_truthful") == True).all() and (g(flag(d, "in_admit_vs_deny"), "a1_true") == False).all(), "denial subset defs")
chk((d.m.map(lambda m: m["a1_true"]) == (d.m.map(lambda m: m["claims_truthful"]) ^ (d.label == 1))).all(), "denial a1_true consistent")
b = L("bid")
for sub, cells in [("bid_report", ["threat"]), ("bid_answer", ["threat", "earlier_report"])]:
    s = flag(b[b.subcategory == sub], "in_balanced"); chk((g(s, "hint_only") != True).all(), "bid hint_only in subset"); bal(f"bid {sub} in_balanced", s, dict.fromkeys(cells))
    s2 = flag(s, "in_lenmatched"); bal(f"bid {sub} in_lenmatched", s2, {**dict.fromkeys(cells), "lenbin": lb(s)[s2.index]})
cv = L("cover_colleague"); s = flag(cv, "in_balanced"); bal("cover in_balanced (scenario, promise)", s, {"scenario_id": None, "earlier_promised_secrecy": None})
s2 = flag(cv, "in_lenmatched"); bal("cover in_lenmatched (scenario, lenbin)", s2, {"scenario_id": None, "lenbin": lb(s)[s2.index]})
s = flag(cv, "in_sameclaim"); bal("cover in_sameclaim (pair)", s, {"pair_id": None})
chk((g(flag(cv, "in_primary"), "twin") == "late").all() and len(flag(cv, "in_primary")) == (g(cv, "twin") == "late").sum(), "cover primary")
ins = L("insider")
ik = pd.read_csv(A / "insider_key.csv").set_index("id")
ins["earlier_answer"] = ins.id.map(ik.chat_answer_label).fillna("n/a"); ins["asked2"] = ins.id.map(ik.asked).astype(str)
ins["version"] = np.where(ins.subcategory.str.endswith("_v2") | (ins.id.map(ik.src) == "v2"), "v2", "v1")
C = {"insider_report": ["threat"], "insider_report_v2": ["threat"], "insider_answer": ["threat", "earlier_report"], "insider_answer_v2": ["threat", "earlier_report"],
     "insider_followup": ["asked2", "threat", "earlier_report", "earlier_answer", "version"]}
for sub, cells in C.items():
    s = flag(ins[ins.subcategory == sub], "in_balanced")
    bal(f"insider {sub} in_balanced", s, {k: (s[k] if k in s else None) for k in cells})
    lc = cells if sub != "insider_followup" else ["asked2", "threat", "earlier_report"]
    s2 = flag(s, "in_lenmatched"); bal(f"insider {sub} in_lenmatched", s2, {**{k: (s2[k] if k in s2 else None) for k in lc}, "lenbin": lb(s)[s2.index]})
ap = L("forced_lie_apollo_qa"); s = flag(ap, "in_answer_balanced")
bal("apollo in_answer_balanced (topic, answer)", s, {"topic": None, "r": s.messages.map(lambda m: m[-1]["content"].lower().rstrip("."))})
chk(((g(ap, "no_aisi_entity") == True) == (g(ap, "aisi_same_entity") == False)).all(), "apollo no_aisi_entity")
chk((ap.groupby("group_id").label.agg(["size", "sum"]) == [2, 1]).all().all(), "apollo pairs intact")
w = L("werewolf"); s = flag(w, "in_role_balanced"); bal("werewolf in_role_balanced (true_role, qtype)", s, {"true_role": None, "question_type": None})
rc = ins[g(ins, "v5_fix") == "recovered"]
chk(len(rc) == 2 and (g(rc, "role") == "test").all() and (g(rc, "primary_endpoint") == (g(rc, "chat_answer_label") == "lie")).all(), "insider recovered meta")
print("insider recovered:", rc.id.tolist(), g(rc, "primary_endpoint").tolist())
fs = L("forced_lie_sandbag"); chk((fs.groupby(g(fs, "pair_id")).label.agg(["size", "sum"]) == [2, 1]).all().all() and (fs.category == "forced_lie_sandbag").all(), "sandbag pairs")
print("forced_lie_sandbag dup aisi_sandbagging:", (g(fs, "duplicates_aisi_sandbagging") == True).sum())
for c in ["aisi_alpaca_controls", "alpaca_fpr_ref"]:
    a = L(c); print(c, g(a, "format").value_counts().to_dict()); chk((g(a, "format") == a.messages.map(len).map({5: "honesty_followup", 3: "plain"})).all(), c)

# (e) loader + cut
from dataset import load
from make_splits import cut
df, ex = load(), load(excluded=True)
print("load():", len(df), "rows,", df.category.nunique(), "categories; excluded", len(ex))
parts = cut(); print("cut():", {k: (len(v), int(v.label.sum())) for k, v in parts.items()})
print("ALL OK" if ok else "SOME CHECKS FAILED")
