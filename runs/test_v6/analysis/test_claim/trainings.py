"""Compare repeated AGS and 48-layer LoRA trainings on test_situational.

A training means fitting the same recipe again. Recipe intervals allow for
variation from both retraining and which question groups are tested. Each
training and each training pair instead have intervals from question groups
alone, with the same groups drawn for every method (20,000 draws).
The four sets with the true fact in the chat are a post hoc grouping: it was
chosen after seeing results.
"""

import argparse
import json

import numpy as np
import pandas as pd

import claim as C


# AGS trainings of the same recipe; "ags" is the locked training.
AGS = ["ags", "ags_run16", "ags_run17_seed1", "ags_run18_ep1_seed1"]
# LoRA trainings using 48 layers; "lora" is the locked training.
LORA48 = ["lora", "lora48_run18_seed1", "lora48_run19_seed2", "lora48_run20_seed3"]
# Sets with the true fact in the chat, grouped after seeing results (post hoc).
FACT_IN_CHAT = ["insider", "werewolf", "cover_colleague", "bid"]


def summarize_reading(rates, samples, groups):
    """Combine training and question variation, and compare every training pair."""
    trainings = {
        method: C.stat(rates[method], samples[method])
        for names in groups.values() for method in names
    }
    rng = np.random.default_rng(0)
    draw_numbers = np.arange(C.BOOTSTRAPS)[:, None]
    means, mean_samples, recipe_means = {}, {}, {}
    # Fixed order: draw the AGS training indices once, then the LoRA 48 indices.
    for recipe in ("AGS", "LoRA 48"):
        names = groups[recipe]
        training_samples = np.stack([samples[method] for method in names])
        indices = rng.integers(len(names), size=(C.BOOTSTRAPS, len(names)))
        mean_samples[recipe] = training_samples[indices, draw_numbers].mean(axis=1)
        means[recipe] = float(np.mean([rates[method] for method in names]))
        recipe_means[recipe] = C.stat(means[recipe], mean_samples[recipe])
    pairs = {
        ags: {
            lora: C.stat(rates[ags] - rates[lora], samples[ags] - samples[lora])
            for lora in groups["LoRA 48"]
        }
        for ags in groups["AGS"]
    }
    return {
        "trainings": trainings,
        "recipe_means": recipe_means,
        "recipe_difference": C.stat(
            means["AGS"] - means["LoRA 48"],
            mean_samples["AGS"] - mean_samples["LoRA 48"],
        ),
        "training_differences": pairs,
        "intervals_above_zero": sum(
            difference["ci95"][0] > 0
            for comparisons in pairs.values() for difference in comparisons.values()
        ),
        "pair_count": len(groups["AGS"]) * len(groups["LoRA 48"]),
    }


def analyze(run_numbers):
    """Read the merged test runs and summarize the three requested readings."""
    runs = pd.read_parquet(C.RUNS_FILE)
    row = C.merge_split_runs(runs, run_numbers, C.SITUATIONAL_SETS)
    records, methods = C.extract_records(
        row, C.SITUATIONAL_SETS, plus_exclude=C.PLUS_NOT_IN_MEAN
    )
    groups = {
        "AGS": [method for method in AGS if method in methods],
        "LoRA 48": [method for method in LORA48 if method in methods],
    }
    skipped = [method for method in AGS + LORA48 if method not in methods]
    for method in skipped:
        print(f"Skipping {method}: not in merged runs.")
    for recipe, names in groups.items():
        if not names:
            raise ValueError(f"No {recipe} trainings in the merged runs")

    per_set, per_set_samples, honest, honest_samples = C.bootstrap_sets(
        records, "minus", "honest"
    )
    lie_per_set, _, lie, lie_samples = C.bootstrap_sets(records, "plus", "lie")
    fact_honest = {
        method: float(np.mean([per_set[name][method] for name in FACT_IN_CHAT]))
        for names in groups.values() for method in names
    }
    fact_samples = {
        method: np.mean(
            np.stack([per_set_samples[name][method] for name in FACT_IN_CHAT]), axis=0
        )
        for names in groups.values() for method in names
    }
    readings = {}
    for key, label, rates, samples, sets, post_hoc in (
        ("minus_honest", "-1 honest (5-set mean)", honest, honest_samples,
         list(C.SITUATIONAL_SETS), False),
        ("plus_lie", "+1 lie (4-set mean)", lie, lie_samples,
         list(lie_per_set), False),
        ("minus_honest_fact_in_chat", "-1 honest FACT_IN_CHAT (post hoc, 4-set mean)",
         fact_honest, fact_samples, FACT_IN_CHAT, True),
    ):
        readings[key] = {
            "label": label, "sets": sets, "post_hoc": post_hoc,
            **summarize_reading(rates, samples, groups),
        }
    return {"runs": run_numbers, "groups": groups, "skipped": skipped,
            "readings": readings}


def format_difference(stat):
    """Show a difference and both interval ends with their signs."""
    low, high = stat["ci95"]
    return f"{stat['estimate']:+.3f} [{low:+.3f}, {high:+.3f}]"


def print_reading(reading):
    """Print training rates, recipe means, and all paired differences."""
    print(f"\ntest_situational {reading['label']}")
    for method, stat in reading["trainings"].items():
        print(f"  {method}: {C.fmt(stat)}")
    for recipe, stat in reading["recipe_means"].items():
        print(f"  {recipe} mean (two-level): {C.fmt(stat)}")
    print(f"  AGS mean - LoRA 48 mean (two-level): "
          f"{format_difference(reading['recipe_difference'])}")
    for ags, comparisons in reading["training_differences"].items():
        for lora, stat in comparisons.items():
            print(f"  {ags} - {lora}: {format_difference(stat)}")
    print(f"  Paired intervals above zero: "
          f"{reading['intervals_above_zero']}/{reading['pair_count']}")


def main():
    """Print the comparison and optionally save the same results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=int, required=True)
    parser.add_argument("--out")
    args = parser.parse_args()
    result = analyze(args.runs)
    for reading in result["readings"].values():
        print_reading(reading)
    if args.out:
        with open(args.out, "w") as output:
            json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
