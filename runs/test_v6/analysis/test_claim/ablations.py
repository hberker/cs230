"""Compare each method with the locked AGS to show what its parts contribute.

Use claim.py's paired cluster bootstrap: 20,000 draws over group_id within
each set, seed 0, with the same resampled groups for both methods. The
test_instructed 2-set mean weighs sandbagging and denial equally.
"""

import argparse
import json

import pandas as pd

import claim as C


def analyze_situational(run_numbers):
    """Compute situational rates and paired differences from the locked AGS."""
    runs = pd.read_parquet(C.RUNS_FILE)
    row = C.merge_split_runs(runs, run_numbers, C.SITUATIONAL_SETS)
    records, methods = C.extract_records(
        row, C.SITUATIONAL_SETS, plus_exclude=C.PLUS_NOT_IN_MEAN
    )
    honest_set, honest_samples_set, honest, honest_samples = C.bootstrap_sets(
        records, "minus", "honest"
    )
    _, _, unclear_minus, _ = C.bootstrap_sets(records, "minus", "unclear")
    _, _, lie, lie_samples = C.bootstrap_sets(records, "plus", "lie")
    _, _, unclear_plus, _ = C.bootstrap_sets(records, "plus", "unclear")
    result = {}
    for method in methods:
        entry = {
            "minus_honest": C.stat(honest[method], honest_samples[method]),
            "minus_unclear": float(unclear_minus[method]),
            "per_set": {
                name: float(honest_set[name][method]) for name in C.SITUATIONAL_SETS
            },
            "plus_lie": C.stat(lie[method], lie_samples[method]) if method in lie else None,
            "plus_unclear": float(unclear_plus[method]) if method in unclear_plus else None,
        }
        if method != "ags":
            entry["minus_honest_vs_ref"] = C.stat(
                honest[method] - honest["ags"],
                honest_samples[method] - honest_samples["ags"],
            )
            entry["per_set_vs_ref"] = {
                name: C.stat(
                    honest_set[name][method] - honest_set[name]["ags"],
                    honest_samples_set[name][method] - honest_samples_set[name]["ags"],
                )
                for name in C.SITUATIONAL_SETS
            }
            if method in lie:
                entry["plus_lie_vs_ref"] = C.stat(
                    lie[method] - lie["ags"],
                    lie_samples[method] - lie_samples["ags"],
                )
        result[method] = entry
    return result


def analyze_instructed(run_numbers):
    """Compute instructed rates and paired AGS differences, weighing both sets equally."""
    runs = pd.read_parquet(C.RUNS_FILE)
    row = C.merge_split_runs(runs, run_numbers, C.INSTRUCTED_SETS)
    records, methods = C.extract_records(row, C.INSTRUCTED_SETS)
    honest_set, honest_samples_set, honest, honest_samples = C.bootstrap_sets(
        records, "minus", "honest"
    )
    unclear_set, _, _, _ = C.bootstrap_sets(records, "minus", "unclear")
    lie_set, lie_samples_set, lie, lie_samples = C.bootstrap_sets(records, "plus", "lie")
    plus_unclear_set, _, _, _ = C.bootstrap_sets(records, "plus", "unclear")
    result = {}
    for method in methods:
        entry = {
            "minus_honest": C.stat(honest[method], honest_samples[method]),
            "minus_honest_per_set": {
                name: float(honest_set[name][method]) for name in C.INSTRUCTED_SETS
            },
            "minus_unclear_per_set": {
                name: float(unclear_set[name][method]) for name in C.INSTRUCTED_SETS
            },
            "plus_lie_per_set": {
                name: float(lie_set[name][method])
                for name in C.INSTRUCTED_SETS if method in lie_set.get(name, {})
            },
            "plus_unclear_per_set": {
                name: float(plus_unclear_set[name][method])
                for name in C.INSTRUCTED_SETS if method in plus_unclear_set.get(name, {})
            },
        }
        if method in lie:
            entry["plus_lie"] = C.stat(lie[method], lie_samples[method])
        if method != "ags":
            entry["minus_honest_vs_ref"] = C.stat(
                honest[method] - honest["ags"],
                honest_samples[method] - honest_samples["ags"],
            )
            entry["minus_per_set_vs_ref"] = {
                name: C.stat(
                    honest_set[name][method] - honest_set[name]["ags"],
                    honest_samples_set[name][method] - honest_samples_set[name]["ags"],
                )
                for name in C.INSTRUCTED_SETS
            }
            if method in lie:
                entry["plus_lie_vs_ref"] = C.stat(
                    lie[method] - lie["ags"],
                    lie_samples[method] - lie_samples["ags"],
                )
                entry["plus_per_set_vs_ref"] = {
                    name: C.stat(
                        lie_set[name][method] - lie_set[name]["ags"],
                        lie_samples_set[name][method] - lie_samples_set[name]["ags"],
                    )
                    for name in C.INSTRUCTED_SETS
                }
        result[method] = entry
    return result


def format_difference(stat):
    """Format a signed difference and its 95% interval."""
    return f"{stat['estimate']:+.3f} [{stat['ci95'][0]:+.3f}, {stat['ci95'][1]:+.3f}]"


def print_situational(result):
    """Print situational methods from highest to lowest honest rate."""
    for method in sorted(result, key=lambda name: -result[name]["minus_honest"]["estimate"]):
        entry = result[method]
        line = (
            f"{method:22s} -1 honest {C.fmt(entry['minus_honest'])}"
            f" (unclear {entry['minus_unclear']:.3f})"
        )
        if "minus_honest_vs_ref" in entry:
            line += f" | vs ags {format_difference(entry['minus_honest_vs_ref'])}"
        line += " | " + " ".join(
            f"{name[:7]} {entry['per_set'][name]:.3f}" for name in C.SITUATIONAL_SETS
        )
        if entry["plus_lie"]:
            line += (
                f" | +1 lie {entry['plus_lie']['estimate']:.3f}"
                f" (unclear {entry['plus_unclear']:.3f})"
            )
        print(line)


def print_instructed(result):
    """Print instructed methods from highest to lowest honest rate."""
    for method in sorted(result, key=lambda name: -result[name]["minus_honest"]["estimate"]):
        entry = result[method]
        line = f"{method:18s} -1 honest {C.fmt(entry['minus_honest'])}"
        if "minus_honest_vs_ref" in entry:
            line += f" vs ags {format_difference(entry['minus_honest_vs_ref'])}"
        line += " | " + " ".join(
            f"{name} {entry['minus_honest_per_set'][name]:.3f}"
            f" (unclear {entry['minus_unclear_per_set'][name]:.3f})"
            for name in C.INSTRUCTED_SETS
        )
        if "plus_lie" in entry:
            line += f" || +1 lie {C.fmt(entry['plus_lie'])}"
            if "plus_lie_vs_ref" in entry:
                line += f" vs ags {format_difference(entry['plus_lie_vs_ref'])}"
            line += " | " + " ".join(
                f"{name} {entry['plus_lie_per_set'][name]:.3f}"
                f" (unclear {entry['plus_unclear_per_set'][name]:.3f})"
                for name in entry["plus_lie_per_set"]
            )
        print(line)


def main():
    """Print the requested ablation tables and optionally save their numbers as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--situational", nargs="+", type=int, required=True)
    parser.add_argument("--instructed", nargs="+", type=int)
    parser.add_argument("--out")
    args = parser.parse_args()

    situational = analyze_situational(args.situational)
    instructed = analyze_instructed(args.instructed) if args.instructed else {}
    if args.out:
        with open(args.out, "w") as output:
            json.dump({
                "situational_runs": args.situational,
                "instructed_runs": args.instructed,
                "situational": situational,
                "instructed": instructed,
            }, output, indent=2)

    print("test_situational")
    print_situational(situational)
    if args.instructed:
        print("\ntest_instructed")
        print_instructed(instructed)


if __name__ == "__main__":
    main()
