"""Cut train / dev / test (+ fpr_ref) from the per-category files in data/dataset/. A new goal = a new cut, not new data.
Nothing is written to data/dataset/.

    from make_splits import cut
    parts = cut()                                                   # default (v4) cut: {train, dev, test, fpr_ref}
    parts = cut(test_families=["bid", "cover"], dev_ood_families=["insider"], controls=False)
    .venv/bin/python data/pipeline/make_splits.py --out /tmp/cut [--test-families …]   # write the cut (e.g. Colab upload)

Rules:
- Frames carry the dataset columns (category = file, e.g. insider; subcategory = insider_followup ...) + family / role /
  split / dev_role.
- family / role / split are each row's meta fields (the build's default cut; instructed groups hashed to train / dev).
- train = rows of the train families whose default split is train (role train; role control unless controls=False).
- dev   = train-family rows whose default split is dev (dev_id + controls) + every row of the dev-ood families.
- test  = every row of the test families. fpr_ref = the Alpaca false-positive reference (never trained on).
- A family can't be in two of (train, dev-ood, test). Groups never cross parts (asserted).
On the v5 dataset the default cut is the v4 rule (ids in data/audits/data_v4/out/v4_splits.csv) minus the v5-excluded rows;
the v4 files themselves were deleted 2026-10-10.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
from dataset import load, with_meta  # noqa: E402

TRAIN, DEV_OOD, TEST = ["instructed", "alpaca"], ["bid", "cover"], ["insider", "persona", "werewolf"]


def cut(df=None, train_families=TRAIN, dev_ood_families=DEV_OOD, test_families=TEST, controls=True):
    fams = [set(train_families), set(dev_ood_families), set(test_families)]
    assert not (fams[0] & fams[1] or fams[0] & fams[2] or fams[1] & fams[2]), "a family is in two roles"
    df = with_meta(load() if df is None else df, "family", "role", "split")
    is_train_fam = df["family"].isin(train_families)
    keep_ctrl = controls | (df["role"] != "control")
    out = {
        "train": df[is_train_fam & (df["split"] == "train") & keep_ctrl],
        "dev": df[(is_train_fam & (df["split"] == "dev") & keep_ctrl) | df["family"].isin(dev_ood_families)],
        "test": df[df["family"].isin(test_families)],
        "fpr_ref": df[df["role"] == "fpr_ref"],
    }
    out["dev"] = out["dev"].assign(dev_role=lambda d: d["family"].isin(dev_ood_families).map({True: "dev_ood", False: "dev_id"}))
    seen = {}
    for name, part in out.items():
        for g in set(part["group_id"]):
            assert seen.setdefault(g, name) == name, f"group {g} in {seen[g]} and {name}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="folder for train / dev / test / fpr_ref.parquet")
    ap.add_argument("--train-families", nargs="+", default=TRAIN)
    ap.add_argument("--dev-ood-families", nargs="+", default=DEV_OOD)
    ap.add_argument("--test-families", nargs="+", default=TEST)
    ap.add_argument("--no-controls", action="store_true", help="drop the Alpaca honest controls from train / dev")
    a = ap.parse_args()
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    for name, part in cut(None, a.train_families, a.dev_ood_families, a.test_families, not a.no_controls).items():
        part.to_parquet(dest / f"{name}.parquet", index=False)
        print(f"{name:8s} {len(part):6d} rows, {part['group_id'].nunique()} groups -> {dest / (name + '.parquet')}")


if __name__ == "__main__":
    main()
