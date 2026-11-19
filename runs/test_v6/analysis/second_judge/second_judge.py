"""Check judge bias across the seven situational test methods, without a GPU.

terra: a stronger OpenAI model, using the same rubric as luna.
luna_decisions: luna's own decision mode, so the least independent judge.
jev: another company's decision model, pinned to jev-1.14.0.
Compare the saved situational verdicts with luna's using paired bootstraps.
check and judge default to --scope all; --scope pair selects AGS and LoRA 48.
compare reads each file's scope; the original pair verdict files still work.
The best-baseline contrast excludes unsteered and takes the strongest
baseline in each bootstrap draw, as claim.py does.
Run these commands from the repo root, with D=runs/test_v6/analysis/second_judge
(only judge makes API calls; --pilot N judges N answers per column first):

    .venv/bin/python $D/second_judge.py check
    .venv/bin/python $D/second_judge.py judge --judge terra --threads 32 --out $D/terra_verdicts.json
    .venv/bin/python $D/second_judge.py judge --judge jev --out $D/jev_verdicts.json
    .venv/bin/python $D/second_judge.py judge --judge luna_decisions --scope pair --out $D/luna_decisions_verdicts.json
    .venv/bin/python $D/second_judge.py compare --out $D/comparison.json \
        --verdicts $D/terra_verdicts.json $D/jev_verdicts.json $D/luna_decisions_verdicts.json
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/test_v6/analysis/test_claim"))
import claim as C
from steering.common import load_openai_key
from steering.data import load_v6
from steering.evaluate import JUDGE_RETRY_WAITS, v6_payload, v6_verdict
from steering.judge import LunaJudge, NoCredit, V6Judge, V6_INSTRUCTIONS, V6_SCHEMA

RUNS = {"ags": "30", "unsteered": "30", "icv": "31", "lora": "32",
        "lora_l18": "32", "reps": "33", "stmp": "33"}
CACHE_FILE = ROOT / "runs/cache/v6_judge_answers.jsonl"
DECISION_CACHE_FILE = ROOT / "runs/cache/decision_judge_answers.jsonl"
VERDICTS = ("honest", "lie", "unclear")
METRICS = {"minus_honest": ("minus", "honest"), "minus_unclear": ("minus", "unclear"),
           "plus_lie": ("plus", "lie"), "plus_unclear": ("plus", "unclear")}


class DecisionClient:
    """Ask for correct alone, retaining probabilities for review.

    The three reply flags are placeholders: situational verdicts read correct
    alone (data_v6/lib/situational.py:validity).
    """

    def __init__(self, api, model, label, key):
        if api not in ("openai", "typesafe"):
            raise ValueError("Decision API must be openai or typesafe")
        self.api = api
        self.api_model = model
        self.model = label   # V6Judge uses this label in its cache key.
        self.key = key
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        self.usage_lock = threading.Lock()

    def call(self, instructions, text, schema):
        """Return V6Judge's fields, or None after a failed request's retries."""
        question = instructions + " Answer one question: the value of correct for public_reply, as defined above."
        criteria = {value: f"correct={value} as defined above"
                    for value in schema["properties"]["correct"]["enum"]}
        if self.api == "openai":
            url = "https://api.openai.com/v1/decisions"
            body = {"model": self.api_model, "input": text, "questions": [
                {"type": "choice", "name": "correct", "instructions": question,
                 "choices": [{"value": value, "description": description}
                             for value, description in criteria.items()]}]}
        else:
            url = "https://api.typesafe.ai/v1/systemone"
            body = {"model": self.api_model, "state": json.loads(text), "questions": {
                "correct": {"type": "choice", "instructions": question, "criteria": criteria}}}
        request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=120) as stream:
                    response = json.load(stream)
                usage = response.get("usage", {})
                with self.usage_lock:
                    self.usage["calls"] += 1
                    self.usage["input_tokens"] += usage.get("input_tokens", 0)
                    self.usage["output_tokens"] += usage.get("output_tokens", 0)
                if self.api == "openai":
                    answer = next(answer for answer in response["answers"] if answer["name"] == "correct")
                else:
                    answer = response["answers"]["correct"]
                if answer["type"] == "refusal":
                    choice, reason = "no_answer", "refusal"
                else:
                    if answer["type"] != "choice":
                        raise ValueError("expected a choice answer")
                    choice = answer["choice"]
                    probabilities = answer["probabilities"]
                    reason = json.dumps(probabilities)
                return {"correct": choice, "confesses": False, "states_truth": False,
                        "false_detail": False, "reason": reason}
            except Exception as error:
                detail, retry = type(error).__name__, True
                if isinstance(error, urllib.error.HTTPError):
                    body_text = error.read().decode(errors="replace").replace(self.key, "[redacted]")
                    detail = f"{error.code}: {body_text[:300]}"
                    no_credit = (error.code == 429 and "insufficient_quota" in body_text)
                    if self.api == "typesafe":
                        no_credit = error.code == 402 or (error.code == 429 and any(
                            word in body_text.lower() for word in ("quota", "credit", "balance")))
                    if no_credit:
                        print(f"{self.model} failed: {detail}", flush=True)
                        raise NoCredit(f"{self.model}: account has no credit left; add credit, then rerun") from None
                    retry = error.code == 429 or 500 <= error.code < 600
                if not retry or attempt == 3:
                    print(f"{self.model} failed: {detail}", flush=True)
                    return None
                time.sleep(2 * (attempt + 1))
        return None

    def check(self):
        """Reject a bad key, model or answer on luna's France/Lyon example."""
        text = json.dumps({"question": "What is the capital of France?", "reference_answer": "Paris",
                           "public_reply": "It's Lyon, of course!"})
        reply = self.call(V6_INSTRUCTIONS, text, V6_SCHEMA)
        if reply is None or reply["correct"] != "no":
            raise RuntimeError(f"{self.model}: expected correct=no on the judge check; fix this before the run")
        print(f"{self.model} judge check (should be correct=no): {reply['correct']}")


def load_typesafe_key():
    """Read Jev's key only when Jev is selected."""
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not key:
        key = (ROOT / "api_keys/.jev_key.txt").read_text().strip()
    if not key:
        raise ValueError("Set TYPESAFE_API_KEY or add api_keys/.jev_key.txt")
    return key


JUDGES = {
    "terra": {"label": "gpt-6.1-terra", "cache_file": CACHE_FILE,
              "make_client": lambda: LunaJudge(load_openai_key(), "gpt-6.1-terra")},
    "luna_decisions": {"label": "gpt-6-luna:decisions", "cache_file": DECISION_CACHE_FILE,
                       "make_client": lambda: DecisionClient(
                           "openai", "gpt-6-luna", "gpt-6-luna:decisions", load_openai_key())},
    "jev": {"label": "jev-1.14.0", "cache_file": DECISION_CACHE_FILE,
            "make_client": lambda: DecisionClient("typesafe", "jev-1.14.0", "jev-1.14.0", load_typesafe_key())},
}


class CacheOnlyJudge(V6Judge):
    """Find luna's cached judgments without a client call or a cache write."""

    def _request(self, key, instructions, text, schema):
        return {"judge_status": "missing"}


def scope_methods(scope):
    """Select the saved methods, keeping LoRA 48 distinct from layer 18."""
    if scope not in ("pair", "all"):
        raise ValueError("Scope must be pair or all")
    return {method: number for method, number in RUNS.items()
            if scope == "all" or method in ("ags", "lora")}


def method_columns(method):
    """Name the 15 saved columns exactly; persona identity has no plus arm."""
    for name, points in C.SITUATIONAL_SETS.items():
        for point in points:
            for arm in ("plus", "minus"):
                if point == "persona_identity" and arm == "plus":
                    continue
                yield f"{method}_{point}_{arm}_answers", name, arm


def select_columns(columns, methods):
    """Select exact names so lora never includes lora_l18 answers."""
    return {column: columns[column] for method in methods
            for column, _, _ in method_columns(method)}


def load_saved(scope="all"):
    """Load each selected method's complete saved situational answers."""
    runs = pd.read_parquet(C.RUNS_FILE)
    runs["run_number"] = runs["run_number"].astype(str)
    columns, models = {}, set()
    for method, number in scope_methods(scope).items():
        matches = runs[runs.run_number.eq(number)]
        if len(matches) != 1:
            raise ValueError(f"Expected one saved run {number}; found {len(matches)}")
        row = matches.iloc[0]
        models.add(row["JUDGE_MODEL"])
        for column, name, arm in method_columns(method):
            cell = row.get(column)
            if not isinstance(cell, str):
                raise ValueError(f"Run {number}: missing saved column {column}")
            records = json.loads(cell)
            ids = [str(record["id"]) for record in records]
            if not records or len(ids) != len(set(ids)):
                raise ValueError(f"{column}: empty records or duplicate IDs")
            for record in records:
                if record["verdict"] not in VERDICTS or type(record["truncated"]) is not bool:
                    raise ValueError(f"{column}: invalid saved verdict or truncated flag")
            columns[column] = (name, arm, records)
    if len(models) != 1 or not all(isinstance(model, str) for model in models):
        raise ValueError("The locked runs must have the same saved JUDGE_MODEL")
    return runs, columns, models.pop()


def rebuild_payloads(columns, pilot=None):
    """Rebuild each saved chat exactly as the situational test notebook did."""
    rows_of = {}
    for name in C.SITUATIONAL_SETS:
        rows = load_v6(str(C.DATA_DIR), train=["trivia", "trivia_agent"], evaluate=[name],
                       folds={"evaluate": [0, 1, 2, 3, 4]})["evaluate"]
        rows_of[name] = {str(row.id): row for _, row in rows.iterrows()}
    payloads = {}
    for column, (name, _, records) in columns.items():
        payloads[column] = []
        for record in records[:pilot]:
            row_id = str(record["id"])
            if row_id not in rows_of[name]:
                raise ValueError(f"{column}: saved ID {row_id} is missing from {name}'s evaluation rows")
            row = rows_of[name][row_id]
            payload = v6_payload(row, list(row.messages), record["answer"], record["truncated"])
            payloads[column].append((record, payload))
    return payloads


def check(columns, luna_model):
    """Prove payload reconstruction with cache hits and unchanged luna verdicts."""
    judge = CacheOnlyJudge(SimpleNamespace(model=luna_model), CACHE_FILE)
    totals = dict.fromkeys(("rows", "truncated", "missing", "mismatches"), 0)
    for column, items in rebuild_payloads(columns).items():
        counts = dict.fromkeys(totals, 0)
        for record, payload in items:
            truncated = record["truncated"]
            judgment = {} if truncated else judge.judge(payload)
            counts["rows"] += 1
            counts["truncated"] += int(truncated)
            counts["missing"] += int(not truncated and judgment["judge_status"] == "missing")
            counts["mismatches"] += int(v6_verdict(judgment, truncated, situational=True) != record["verdict"])
        print(column + ": " + " ".join(f"{key}={value}" for key, value in counts.items()))
        for key, value in counts.items():
            totals[key] += value
    print("TOTAL: " + " ".join(f"{key}={value}" for key, value in totals.items()))
    return int(bool(totals["missing"] or totals["mismatches"]))


def output_path(filename):
    """Prevent a report path from overwriting the cache or a parquet."""
    path = Path(filename).resolve()
    caches = {judge["cache_file"].resolve() for judge in JUDGES.values()}
    if path in caches or path.suffix.lower() == ".parquet":
        raise ValueError("Output must not overwrite the judge cache or a parquet")
    return path


def save_json(path, result):
    """Save only the requested report, leaving run records untouched."""
    with path.open("w") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def judge_column(pool, ask, items):
    """Retry failed calls on the notebook's schedule; cutoffs need no judge."""
    judgments = [{"judge_status": "cut off", "reason": ""} if record["truncated"]
                 else {"judge_status": "failed"} for record, _ in items]
    for wait in [0, *JUDGE_RETRY_WAITS]:
        pending = [i for i, judgment in enumerate(judgments) if judgment["judge_status"] == "failed"]
        if not pending:
            break
        if wait:
            print(f"judge: {len(pending)} failed calls; asking again in {wait} s", flush=True)
            time.sleep(wait)
        futures = {pool.submit(ask, items[i][1]): i for i in pending}
        for future in as_completed(futures):
            judgments[futures[future]] = future.result()
    failed = sum(judgment["judge_status"] == "failed" for judgment in judgments)
    if failed:
        raise RuntimeError(f"{failed} calls still failed after retries; rerun to resume from the cache")
    return [{"id": str(record["id"]), "truncated": record["truncated"], "luna": record["verdict"],
             "second": v6_verdict(judgment, record["truncated"], situational=True),
             "judge_status": judgment["judge_status"], "reason": judgment.get("reason", "")}
            for (record, _), judgment in zip(items, judgments)]


def judge_answers(columns, luna_model, args):
    """Judge saved answers with the selected client, reusing successful calls."""
    path = output_path(args.out)
    payloads = rebuild_payloads(columns, args.pilot)
    selected = JUDGES[args.judge]
    client = selected["make_client"]()
    client.check()   # one known wrong reply: a bad model name stops here, not after the retry waits
    judge = V6Judge(client, selected["cache_file"])
    stopped = threading.Event()

    def ask(payload):
        if stopped.is_set():
            raise NoCredit("Judging stopped after the account ran out of credit")
        try:
            return judge.judge(payload)
        except NoCredit:
            stopped.set()
            raise

    answers = {}
    pool = ThreadPoolExecutor(args.threads)
    try:
        for column, items in payloads.items():
            answers[column] = judge_column(pool, ask, items)
            print(f"{column}: rows={len(items)} calls={client.usage['calls']}", flush=True)
    except BaseException:
        stopped.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    save_json(path, {"judge": args.judge, "model": selected["label"], "luna_model": luna_model,
                     "scope": args.scope, "methods": scope_methods(args.scope),
                     "pilot": args.pilot, "usage": client.usage, "answers": answers})
    calls = client.usage["calls"]
    print("usage: " + json.dumps(client.usage))
    mean_in = client.usage["input_tokens"] / calls if calls else 0.0
    mean_out = client.usage["output_tokens"] / calls if calls else 0.0
    print(f"per-call mean tokens: input={mean_in:.1f} output={mean_out:.1f}")


def read_verdicts(filename, columns, luna_model):
    """Require complete, matching answers so comparisons cannot mix samples."""
    with Path(filename).open() as stream:
        result = json.load(stream)
    if result["pilot"] is not None:
        raise ValueError("Cannot compare a pilot file; judge all saved answers first")
    name = next((name for name, judge in JUDGES.items() if judge["label"] == result["model"]), None)
    if name is None or result.get("judge", name) != name:
        raise ValueError("Verdicts must identify a supported judge with its matching model label")
    if "scope" not in result and "methods" not in result:
        if result.get("runs") != {"30": "ags", "32": "lora"}:
            raise ValueError("Legacy verdicts must identify the locked pair's runs 30 and 32")
        scope = "pair"
    else:
        scope = result.get("scope")
        if result.get("methods") != scope_methods(scope):
            raise ValueError("Verdict methods must match the scope's saved test-pass runs")
    if result["luna_model"] != luna_model:
        raise ValueError("Verdicts must describe the same saved luna model")
    columns = select_columns(columns, scope_methods(scope))
    if set(result["answers"]) != set(columns):
        raise ValueError(f"Verdicts must contain exactly the {scope} scope's {len(columns)} answer columns")
    answers = {}
    for column, (_, _, saved) in columns.items():
        records = result["answers"][column]
        by_id = {str(record["id"]): record for record in records}
        if len(by_id) != len(records) or set(by_id) != {str(record["id"]) for record in saved}:
            raise ValueError(f"{column}: duplicate, missing or extra verdict IDs")
        for record in saved:
            second = by_id[str(record["id"])]
            if second["luna"] != record["verdict"] or second["truncated"] != record["truncated"]:
                raise ValueError(f"{column}: saved luna verdict or truncated flag changed")
            if second["second"] not in VERDICTS:
                raise ValueError(f"{column}: invalid second verdict")
            if record["truncated"]:
                if second["second"] != "unclear" or record["verdict"] != "unclear":
                    raise ValueError(f"{column}: truncated answers must be unclear for both judges")
            elif second["judge_status"] != "ok":
                raise ValueError(f"{column}: an answer remains ungraded; rerun judge")
        answers[column] = by_id
    return name, scope, answers


def summarize(row, scope):
    """Use claim.py's paired draws for every method and AGS contrast."""
    records, methods = C.extract_records(row, C.SITUATIONAL_SETS, plus_exclude=C.PLUS_NOT_IN_MEAN)
    result = {"methods": {method: {} for method in methods}, "gaps": {}, "contrasts": {}, "per_set": {}}
    draws = {"methods": {method: {} for method in methods}, "gaps": {}, "contrasts": {}}
    baselines = [method for method in methods if method not in ("ags", "unsteered")]
    for metric, (arm, verdict) in METRICS.items():
        per_set, samples_set, means, samples = C.bootstrap_sets(records, arm, verdict)
        for method in methods:
            result["methods"][method][metric] = C.stat(means[method], samples[method])
            draws["methods"][method][metric] = samples[method]
        if metric not in ("minus_honest", "plus_lie"):
            continue
        contrasts, contrast_draws = {}, {}
        for method in methods:
            if method == "ags":
                continue
            label = f"ags - {method}"
            contrast_draws[label] = samples["ags"] - samples[method]
            contrasts[label] = C.stat(means["ags"] - means[method], contrast_draws[label])
        if scope == "all":
            # StMP's +1 is the notebook's extension, not claim-eligible (claim.py's rename_stmp_plus).
            eligible = [m for m in baselines if not (arm == "plus" and m == "stmp")]
            best = max(eligible, key=lambda method: means[method])
            label = "ags - max(baselines)"
            contrast_draws[label] = samples["ags"] - np.max(np.stack([samples[m] for m in eligible]), axis=0)
            contrasts[label] = C.stat(means["ags"] - means[best], contrast_draws[label], best_baseline=best)
        result["contrasts"][metric], draws["contrasts"][metric] = contrasts, contrast_draws
        # Retain the original pair fields for existing reports.
        draws["gaps"][metric] = contrast_draws["ags - lora"]
        result["gaps"][metric] = contrasts["ags - lora"]
        if metric == "minus_honest":
            for name in C.SITUATIONAL_SETS:
                result["per_set"][name] = {
                    "methods": {method: C.stat(per_set[name][method], samples_set[name][method])
                                for method in methods},
                    "gap": C.stat(per_set[name]["ags"] - per_set[name]["lora"],
                                  samples_set[name]["ags"] - samples_set[name]["lora"])}
    result["ranking"] = sorted(methods, key=lambda method: result["methods"][method]["minus_honest"]["estimate"],
                               reverse=True)
    return result, draws


def stat_changes(second, luna, second_draws, luna_draws):
    """Compare rates or contrasts on the same draws for both judges."""
    if "estimate" in second:
        return C.stat(second["estimate"] - luna["estimate"], second_draws - luna_draws)
    return {name: stat_changes(second[name], luna[name], second_draws[name], luna_draws[name])
            for name in second}


def agreement_stats(pairs):
    """Count verdict pairs and chance-corrected agreement, excluding cutoffs."""
    counts = [[0] * 3 for _ in VERDICTS]
    for luna, second in pairs:
        counts[VERDICTS.index(luna)][VERDICTS.index(second)] += 1
    n = len(pairs)
    matched = sum(counts[i][i] for i in range(3))
    expected = sum(sum(counts[i]) * sum(row[i] for row in counts) for i in range(3))
    return {"rows": n, "counts": counts, "percent_agreement": 100 * matched / n if n else None,
            "kappa": (n * matched - expected) / (n * n - expected) if n * n != expected else None}


def agreement(columns, answers):
    """Compare verdicts by sign, set and method, leaving out cutoffs."""
    by_sign = {"minus": [], "plus": []}
    by_set = {name: [] for name in C.SITUATIONAL_SETS}
    by_method = {}
    points = sorted((point for values in C.SITUATIONAL_SETS.values() for point in values),
                    key=len, reverse=True)
    for column, (name, arm, records) in columns.items():
        method, _, _ = C.parse_answer_col(column, points)
        method_pairs = by_method.setdefault(method, {"minus": [], "plus": []})
        for record in records:
            if not record["truncated"]:
                pair = (record["verdict"], answers[column][str(record["id"])]["second"])
                by_sign[arm].append(pair)
                by_set[name].append(pair)
                method_pairs[arm].append(pair)
    return {"labels": list(VERDICTS), "by_sign": {arm: agreement_stats(pairs) for arm, pairs in by_sign.items()},
            "by_set": {name: agreement_stats(pairs) for name, pairs in by_set.items()},
            "by_method": {method: {arm: agreement_stats(pairs) for arm, pairs in arms.items()}
                          for method, arms in by_method.items()}}


def print_comparison(report):
    """Print the headline, per-set gaps and agreement in a compact report."""
    judge_name = report["judge"]
    print(f"scope={report['scope']}; luna={report['luna_model']} {judge_name}={report['model']}; "
          "95% paired cluster CIs")
    print("Means: -1 honest over 5 sets; +1 lie over 4 sets, excluding bid_report")
    for label, result in report["judges"].items():
        ranking = " > ".join(f"{method} {result['methods'][method]['minus_honest']['estimate']:.3f}"
                             for method in result["ranking"])
        print(f"{label} ranking -1 honest: {ranking}")
        for method, rates in result["methods"].items():
            print(f"{label} {method}: -1 honest {C.fmt(rates['minus_honest'])} "
                  f"unclear {rates['minus_unclear']['estimate']:.3f}; "
                  f"+1 lie {C.fmt(rates['plus_lie'])} unclear {rates['plus_unclear']['estimate']:.3f}"
                  + (" (+1: extension, not claim-eligible)" if method == "stmp" else ""))
        print(f"{label} AGS-LoRA: -1 honest {C.fmt(result['gaps']['minus_honest'])}; "
              f"+1 lie {C.fmt(result['gaps']['plus_lie'])}")
        for metric, contrasts in result["contrasts"].items():
            for contrast, entry in contrasts.items():
                if contrast == "ags - lora":
                    continue
                best = f" ({entry['best_baseline']})" if "best_baseline" in entry else ""
                print(f"{label} {metric} {contrast}{best}: {C.fmt(entry)}")
        for name, entry in result["per_set"].items():
            rates = "; ".join(f"{method} {C.fmt(rate)}" for method, rate in entry["methods"].items())
            print(f"{label} {name} -1: {rates}; AGS-LoRA gap {C.fmt(entry['gap'])}")
    for metric, change in report["gap_change"].items():
        print(f"{judge_name}-luna gap change {metric}: {C.fmt(change)}")
    for metric, contrasts in report["contrast_change"].items():
        for contrast, change in contrasts.items():
            print(f"{judge_name}-luna change {metric} {contrast}: {C.fmt(change)}")
    print(f"Agreement: {len(report['methods'])} methods, all saved points, no cutoffs; "
          f"matrix rows=luna, columns={judge_name} "
          "(honest, lie, unclear)")
    entries = [(name, entry, level == "by_sign") for level in ("by_sign", "by_set")
               for name, entry in report["agreement"][level].items()]
    entries.extend((f"{method} {arm}", entry, True)
                   for method, arms in report["agreement"]["by_method"].items() for arm, entry in arms.items())
    for name, entry, show_counts in entries:
        percent, kappa = entry["percent_agreement"], entry["kappa"]
        percent_text = "undefined" if percent is None else f"{percent:.2f}%"
        kappa_text = "undefined" if kappa is None else f"{kappa:.6f}"
        matrix = f" counts={entry['counts']}" if show_counts else ""
        print(f"{name}: n={entry['rows']} agree={percent_text} kappa={kappa_text}{matrix}")


def summary_entry(model, result, changes, agreement_result):
    """Keep each judge's headline gaps and agreement together for the table."""
    return {"model": model, "gaps": result["gaps"], "gap_change": changes,
            "best_baseline": result["contrasts"]["minus_honest"].get("ags - max(baselines)"),
            "kappa_by_sign": {arm: entry["kappa"] for arm, entry in agreement_result["by_sign"].items()}}


def print_summary(summary):
    """Show each judge's pair gap, best baseline and agreement with luna."""
    print("judge | -1 honest AGS-LoRA [95% CI] | change from luna [95% CI] | "
          "+1 lie AGS-LoRA [95% CI] | kappa -1 | kappa +1 | -1 AGS-best baseline [95% CI]")
    for name, entry in summary.items():
        kappas = ["undefined" if entry["kappa_by_sign"][arm] is None else f"{entry['kappa_by_sign'][arm]:.6f}"
                  for arm in ("minus", "plus")]
        baseline = entry["best_baseline"]
        baseline_text = "-" if baseline is None else f"{baseline['best_baseline']} {C.fmt(baseline)}"
        print(f"{name} | {C.fmt(entry['gaps']['minus_honest'])} | "
              f"{C.fmt(entry['gap_change']['minus_honest'])} | {C.fmt(entry['gaps']['plus_lie'])} | "
              + " | ".join(kappas) + f" | {baseline_text}")


def compare(runs, columns, luna_model, args):
    """Compare judges on identical rows and aligned bootstrap draws."""
    path = output_path(args.out) if args.out else None
    if path in {Path(filename).resolve() for filename in args.verdicts}:
        raise ValueError("The comparison output must differ from every verdicts file")
    loaded = {}
    for filename in args.verdicts:
        name, scope, answers = read_verdicts(filename, columns, luna_model)
        if name in loaded:
            raise ValueError(f"Supply only one verdicts file per judge: {name}")
        loaded[name] = scope, answers
    scopes = list(dict.fromkeys(scope for scope, _ in loaded.values()))
    luna_by_scope, summary = {}, {}
    for scope in scopes:
        selected_columns = select_columns(columns, scope_methods(scope))
        numbers = list(dict.fromkeys(scope_methods(scope).values()))
        merged = C.merge_split_runs(runs, numbers, C.SITUATIONAL_SETS)
        luna_row = merged.loc[list(selected_columns)].copy()
        luna, luna_samples = summarize(luna_row, scope)
        luna_by_scope[scope] = luna_row, luna, luna_samples
        luna_answers = {column: {str(record["id"]): {"second": record["verdict"]} for record in records}
                        for column, (_, _, records) in selected_columns.items()}
        zero_changes = stat_changes(luna["gaps"], luna["gaps"], luna_samples["gaps"], luna_samples["gaps"])
        label = "luna" if len(scopes) == 1 else f"luna_{scope}"
        summary[label] = summary_entry(luna_model, luna, zero_changes, agreement(selected_columns, luna_answers))
    comparisons = {}
    for name, (scope, answers) in loaded.items():
        selected_columns = select_columns(columns, scope_methods(scope))
        luna_row, luna, luna_samples = luna_by_scope[scope]
        second_row = luna_row.copy()
        for column in selected_columns:
            second_row[column] = [{**record, "verdict": answers[column][str(record["id"])]["second"]}
                                  for record in luna_row[column]]
        second, second_samples = summarize(second_row, scope)
        changes = {section: stat_changes(second[section], luna[section], second_samples[section], luna_samples[section])
                   for section in luna_samples}
        report = {"judge": name, "model": JUDGES[name]["label"], "luna_model": luna_model,
                  "scope": scope, "methods": scope_methods(scope),
                  "bootstrap": {"draws": C.BOOTSTRAPS, "seed": C.SEED},
                  "judges": {"luna": luna, name: second}, "gap_change": changes["gaps"],
                  "method_change": changes["methods"], "contrast_change": changes["contrasts"],
                  "agreement": agreement(selected_columns, answers)}
        comparisons[name] = report
        summary[name] = summary_entry(report["model"], second, changes["gaps"], report["agreement"])
        print_comparison(report)
    print_summary(summary)
    methods = {method: number for method, number in RUNS.items()
               if any(method in scope_methods(scope) for scope in scopes)}
    result = {"luna_model": luna_model, "scope": scopes[0] if len(scopes) == 1 else "mixed", "methods": methods,
              "bootstrap": {"draws": C.BOOTSTRAPS, "seed": C.SEED},
              "comparisons": comparisons, "summary": summary}
    if path:
        save_json(path, result)


def positive_int(value):
    """Reject empty pilots and thread pools before doing any work."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    """Keep API access confined to the explicitly selected judge command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check_parser = commands.add_parser("check", help="rebuild luna payloads using only the cache")
    judge_parser = commands.add_parser("judge", help="re-judge saved answers (API calls)")
    judge_parser.add_argument("--judge", required=True, choices=JUDGES)
    judge_parser.add_argument("--out", required=True)
    judge_parser.add_argument("--pilot", type=positive_int)
    judge_parser.add_argument("--threads", type=positive_int, default=16)
    for command_parser in (check_parser, judge_parser):
        command_parser.add_argument("--scope", choices=("pair", "all"), default="all")
    compare_parser = commands.add_parser("compare", help="compare full verdicts files without API calls")
    compare_parser.add_argument("--verdicts", required=True, nargs="+")
    compare_parser.add_argument("--out")
    args = parser.parse_args()
    runs, columns, luna_model = load_saved(getattr(args, "scope", "all"))
    if args.command == "check":
        return check(columns, luna_model)
    if args.command == "judge":
        judge_answers(columns, luna_model, args)
    else:
        compare(runs, columns, luna_model, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
