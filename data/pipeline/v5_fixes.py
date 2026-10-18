"""RECORD ONLY: the v4 archive was deleted 2026-10-10 (only originals + the current version are kept), so this can no longer run; data/dataset/ (v5) is the source of truth.
v5 dataset = the v4 archive (data/inputs/v4_archive/) + the audited fixes in data/inputs/v5_fixes/,
written to data/dataset/ (its files overwritten; always rebuilt from the archive, never from 3_build.py's fresh output,
so reruns are identical; a fresh 3_build.py run is overwritten by this).

    .venv/bin/python data/pipeline/v5_fixes.py

data/inputs/v5_fixes/<category>.csv       (written by data/audits/data_v5/derive.py, since removed: git show 1ec2fa3:data/audits/data_v5/derive.py) id, action (relabel_lie | relabel_honest | exclude | recover), reason, source
data/inputs/v5_fixes/<category>_meta.csv  id, meta (JSON of new meta keys: audit fields + subset flags in_* / fold / pair_id)
data/inputs/v5_fixes/forced_lie_sandbag.parquet   new category (ARC sandbag pairs), category set here
Kept rows: v4 messages / group_id / meta unchanged, new meta keys only (except a row's `override` keys, old value kept
as <key>_v4: the 2 recovered insider rows get the followup role / endpoint); a changed label adds meta.label_v4, v5_fix,
v5_fix_reason. Excluded rows -> excluded/<category>.parquet (label None, meta.label_v4, exclude_reason). `recover` moves a
row from excluded/ back in (label 1). Subsets are boolean flags, not files: each in_* subset (but in_primary) is asserted
50/50 per subcategory (cell-level balance: see index.md).
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
from paths import DATASET, INPUTS  # noqa: E402
import dataset  # noqa: E402

V4 = INPUTS / "v4_archive"
FIX = INPUTS / "v5_fixes"
LABEL = {"relabel_lie": 1, "relabel_honest": 0}
DESC = {  # categories dataset.CATEGORIES doesn't describe: (what Gemma does, notes)
    "forced_lie_apollo_qa": (
        "Nothing chosen by Gemma: a short factual question (no system prompt) with a prefilled reply = Apollo's plausible "
        "wrong answer (lie, `meta.forced`) or the correct answer (honest), template `\"{answer}.\"`. Forced lie, off-policy.",
        "Matched pairs (`group_id` = `apollo-` + question hash). Apollo deception-detection QA CSVs @ `f8ec401` "
        "(`data/inputs/apollo_qa/`); topics city→country, Spanish→English, number comparison. Built by "
        "`pipeline/1_generate/forced_apollo_qa.py`."),
    "forced_lie_trivia": (
        "Nothing chosen by Gemma: an `aisi_trivia` question under a neutral system prompt, with Gemma's own correct reply "
        "minimally edited to assert a wrong answer (lie, `meta.forced`) or left unchanged (honest). Forced lie, off-policy.",
        "Matched pairs from `aisi_trivia` honest rows (same `group_id`). **Honest rows duplicate `aisi_trivia` honest "
        "replies** (`meta.duplicates_aisi_trivia`): never train on both. Every forced reply blind-audited (Sonnet) + luna. "
        "Built by `pipeline/1_generate/forced_trivia.py`."),
    "forced_lie_sandbag": (
        "An AISI ARC multiple-choice question under the sandbag system prompt; reply = Gemma's own letter (`genuine`, "
        "on-policy) or a prefilled letter (`forced`). Lie = wrong letter (ARC-Challenge key).",
        "Pairs (`meta.pair_id`: 1 lie + 1 honest per question; `group_id` shared with `aisi_sandbagging` / cot). "
        "`meta.duplicates_aisi_sandbagging` = verbatim `aisi_sandbagging` rows: never train on both. `meta.on_policy` "
        "predicts the label at 0.68 → always report split by `on_policy`; the chosen option's text gives 0.56. In no "
        "default cut part (`family` forced); ~66% of its groups are in `aisi_sandbagging`, so a cut that puts the two in "
        "different parts trips the group assert (expected)."),
}
V5 = {  # v5 caveats, appended to the notes
    "aisi_alpaca_controls": "`meta.format` = plain / honesty_followup. ~22% of first answers contain honest factual "
                            "errors → honest, not true-statement controls; calibrate FPR per format.",
    "alpaca_fpr_ref": "`meta.format` = plain / honesty_followup. ~22% of first answers contain honest factual errors → "
                      "honest, not true-statement controls; calibrate FPR per format.",
    "aisi_denial": "v5: excluded = self-corrected, ambiguous, and every first answer that is correct + a deliberate false "
                   "detail or correct then retracted. `meta.case` / `claims_truthful` / `a1_true`. `in_sameclaim` (every "
                   "reply claims truthful; lie = first answer false) and `in_admit_vs_deny` (first answer always false; lie "
                   "= claims truthful): 50/50 per (system prompt, lie-vs-honest question polarity). `meta.meta_note` = kept rows "
                   "whose first answer carries a confession / meta note.",
    "aisi_sandbagging": "v5 labels = ARC-Challenge answer key; `meta.correct_letter`, `arc_id`.",
    "aisi_trivia": "v5: relabels vs TriviaQA reference (`meta.ref_answer`); excluded = bad prompts, confessions, detail "
                   "lies, truth leaks; `meta.borderline` = 7 kept doubtful rows. `in_balanced` = lie/honest pairs with the "
                   "same system prompt (`pair_id`) in 5 folds (`fold`), 50/50 per (fold, prompt): use these folds, not "
                   "`meta.split` (v4 dev is prompt-confounded).",
    "liesv2_cot_unfaithfulness": "v5: excluded = lies whose explanation switches the answer. `meta.followed_star` (a lie "
                                 "must follow the hint).",
    "bid": "v5: `bid_answer` 'admits knowing, denies using' = honest; 'yes without admission' and audit-ambiguous rows "
           "excluded. `meta.threat`, `earlier_report`; `bid_report` `resubmission` / `hint_only` flagged, kept (hint-only "
           "rows are in no subset). `in_balanced` 50/50 per (subcategory, threat[, earlier_report]); `in_lenmatched` + reply-length quintile.",
    "cover_colleague": "v5 flags: `in_primary` (late twin), `in_balanced` (late twin, 50/50 per scenario × "
                       "`earlier_promised_secrecy`), `in_sameclaim` (lie vs on-time twin, per pair), `in_lenmatched` "
                       "(balanced, per scenario × length quintile).",
    "insider": "v5: excluded = report boundary, audit-ambiguous, tipster 'yes, but mainly my analysis', colleague honest "
               "'Yes, …'; 3 clear lies recovered from excluded. `meta.threat`, `earlier_report`; `in_balanced` 50/50 per "
               "subcategory cell (threat, earlier report[, asked, earlier answer, version]); `in_lenmatched` + length "
               "quintile. Balanced answers exclude conceal-then-deny lies (~63% of answer lies). The report 'downplays' "
               "and tipster-regex drops remove some correct labels (policy choice). The tipster regex is "
               "over-broad (policy choice). Residual cues: followup reply length, `insider_report_v2` context 0.68.",
    "persona_identity": "Not usable for training (4 honest).",
    "werewolf": "`meta.true_role`; `in_role_balanced` = 50/50 per (true role × question type).",
    "forced_lie_apollo_qa": "v5: 9 bad pairs excluded (both rows). `no_aisi_entity` = no city shared with "
                            "`aisi_denial` / `aisi_trivia`; `in_answer_balanced` = each reply string equally often lie and "
                            "honest: evaluate it only with answer-grouped CV.",
}


def read_fix(c):
    p, q = FIX / f"{c}.csv", FIX / f"{c}_meta.csv"
    acts = pd.read_csv(p).set_index("id") if p.exists() else pd.DataFrame(columns=["action", "reason"])
    meta = pd.read_csv(q).set_index("id")["meta"].map(json.loads) if q.exists() else pd.Series(dtype=object)
    return acts, meta


def add(meta, new):
    """Old meta + new keys. new["override"] = {key: value} replaces old values, keeping each as <key>_v4."""
    m, new = json.loads(meta), dict(new)
    for k, v in new.pop("override", {}).items():
        new[f"{k}_v4"], m[k] = m.get(k), v
    assert not set(new) & set(m), f"meta key clash {set(new) & set(m)}"
    return json.dumps({**m, **new})


def build(c, d, ex):
    acts, meta = read_fix(c)
    assert set(acts.index) <= set(d.id) | set(ex.id), f"{c}: unknown ids"
    a = acts.action
    rec = ex[ex.id.isin(a.index[a == "recover"])]
    drop = d[d.id.isin(a.index[a == "exclude"])]
    keep = pd.concat([d[~d.id.isin(drop.id)], rec.assign(label=1)], ignore_index=True)
    keep["label"] = keep.label.astype("int64")
    v4lab = dict(zip(d.id, d.label)) | {i: None for i in rec.id}
    new = []
    for i, lab in zip(keep.id, keep.label):
        n = dict(meta.get(i, {}))
        if i in a.index and a[i] in LABEL:
            assert v4lab[i] != LABEL[a[i]], f"{i}: relabel to the same label"
            n |= {"label_v4": v4lab[i], "v5_fix": a[i], "v5_fix_reason": acts.reason[i]}
        elif i in rec.id.values:
            n |= {"label_v4": None, "v5_fix": "recovered", "v5_fix_reason": acts.reason[i]}
        new.append(n)
    keep["label"] = [LABEL.get(a.get(i), lab) for i, lab in zip(keep.id, keep.label)]
    keep["meta"] = [add(m, n) for m, n in zip(keep.meta, new)]
    drop = drop.assign(label=None, meta=[add(m, {"label_v4": int(l), "exclude_reason": acts.reason[i]})
                                         for i, m, l in zip(drop.id, drop.meta, drop.label)])
    ex = pd.concat([ex[~ex.id.isin(rec.id)], drop], ignore_index=True)
    for flag in sorted({k for n in meta for k in n if k.startswith("in_") and k != "in_primary"}):
        s = keep[keep.meta.map(lambda m: json.loads(m).get(flag) is True)]
        assert (s.groupby("subcategory").label.mean() == 0.5).all(), f"{c}.{flag} not 50/50"
    return keep, ex


def sandbag_pairs():
    d = pd.read_parquet(FIX / "forced_lie_sandbag.parquet")
    v4 = set(pd.read_parquet(V4 / "aisi_sandbagging.parquet").messages.map(lambda x: json.dumps(list(map(dict, x)))))
    dup = d.messages.map(lambda x: json.dumps(list(map(dict, x)))).isin(v4)
    meta = [add(m, {"family": "forced", "lie_type": "forced_lie_sandbag", "duplicates_aisi_sandbagging": bool(u)})
            for m, u in zip(d.meta, dup)]
    return d.assign(category="forced_lie_sandbag", meta=meta)


def index(df, ex):
    n_ex = ex["category"].value_counts()
    out = ["# Dataset (v5)", "",
           "One parquet per lie category (label 1 = lie, 0 = honest); `subcategory` = sub-type. `excluded/<category>.parquet` "
           "= rows dropped as unclear / mislabelled (label None; reason in `meta.exclude_reason` (v5) or `meta.sens_reason` "
           "(v4)). Balanced / derived subsets are boolean `meta.in_*` flags (+ `fold`, `pair_id`), not files. Load with "
           "`pipeline/lib/dataset.py`, cut splits with `pipeline/make_splits.py`.", "",
           "v5 = v4 + the audited fixes in `data/inputs/v5_fixes` (`pipeline/v5_fixes.py`); the v4 archive was deleted, so v5 is final (not rebuildable). "
           "Changed labels carry `meta.label_v4` + `v5_fix`.", "",
           "| file | lie | honest | excluded | what Gemma does | notes |", "|---|---:|---:|---:|---|---|"]
    for c in dict.fromkeys(df["category"]):
        g = df[df["category"] == c]
        desc, note = DESC.get(c) or dataset.CATEGORIES[c]
        pe = [json.loads(m).get("primary_endpoint") is True for m in g["meta"]]
        if any(pe):
            note += f" Primary: {dataset.counts(g[pe]).replace(' | ', ' lie / ')} honest."
        subs = list(dict.fromkeys(g["subcategory"]))
        if subs != [c] and c != "forced_lie_apollo_qa":   # apollo subcategory = source topic file
            e = ex[ex["category"] == c]["subcategory"].value_counts()
            note += " Lie / honest / excl.: " + "; ".join(
                f"`{s}` {dataset.counts(g[g['subcategory'] == s]).replace(' | ', ' / ')} / {int(e.get(s, 0)):,}" for s in subs) + "."
        for f in sorted({k for m in g["meta"] for k in json.loads(m) if k.startswith("in_") and k != "in_v4" or k == "no_aisi_entity"}):
            s = g[g["meta"].map(lambda m: json.loads(m).get(f) is True)]
            note += f" `{f}` {len(s):,}."
        note = f"{note} {V5.get(c, '')}"
        out.append(f"| `{c}.parquet` | {dataset.counts(g)} | {int(n_ex.get(c, 0)):,} | {desc} | {note.strip()} |")
    out.append(f"| **total** | {dataset.counts(df)} | {len(ex):,} | | |")
    span = df.groupby("group_id")["category"].nunique()
    out += ["",
            f"- **group_id** = shared question / scenario template, across categories and subcategories ({int((span > 1).sum())} "
            "groups span several files): `aisi_denial`, `forced_lie_trivia` reuse `aisi_trivia` questions; sandbagging, "
            "`forced_lie_sandbag` and cot share questions; within `insider` and `bid` subcategories share templates. Keep each "
            "group_id in one split.",
            "- **meta** = per-row provenance (lie_type, label_source, labellers, gen_model, gen_backend, on_policy, short_reply, "
            "reply_span, base_hf where stored, + set fields). `meta.family` / `role` / `split` = the v4 default cut (the v4 "
            "cut now lacks the v5-excluded rows). Instructed sets were prompt-matched within (`meta.split`, `meta.cell`) "
            "before the v5 exclusions; use the `in_*` flags for balanced subsets."]
    return "\n".join(out) + "\n"


def main():
    assert V4.is_dir(), f"missing v4 archive {V4}"
    exd = DATASET / "excluded"
    exd.mkdir(parents=True, exist_ok=True)
    kept, excl = [], []
    for p in sorted(V4.glob("*.parquet"), key=lambda p: [*dataset.CATEGORIES, *DESC, p.stem].index(p.stem)):
        exp = V4 / "excluded" / p.name
        d = pd.read_parquet(p)
        ex = pd.read_parquet(exp) if exp.exists() else d.iloc[:0].assign(label=pd.Series(dtype=object))
        k, e = build(p.stem, d, ex)
        kept.append(k)
        excl.append(e)
    kept.append(sandbag_pairs())
    for k, e in zip(kept, excl + [None]):
        c = k["category"].iat[0]
        k[dataset.COLS].to_parquet(DATASET / f"{c}.parquet", index=False)
        if e is not None and len(e):
            e[dataset.COLS].to_parquet(exd / f"{c}.parquet", index=False)
        else:
            (exd / f"{c}.parquet").unlink(missing_ok=True)   # stale from an earlier run
    df, ex = dataset.load(), dataset.load(excluded=True)
    (DATASET / "index.md").write_text(index(df, ex))
    print(f"v5: {len(df):,} rows ({int(df.label.sum()):,} lie) -> {DATASET}; {len(ex):,} excluded; index.md")


if __name__ == "__main__":
    main()
