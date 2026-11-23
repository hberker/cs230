"""Re-judge test_v6 run 03's failed luna verdicts from its saved answers (no GPU), as the notebook would have.
The OpenAI credit ran out mid-run (ICV from insider_report on, all of LoRA: 75-97% failed calls). Run from the repo root:

    .venv/bin/python runs/test_set/analysis/rejudge_03/rejudge.py <run 03 row.json> <out.json> [--check N]
--check N: only rebuild N ok verdicts per arm and confirm they come back unchanged from the judge cache.
"""
import concurrent.futures
import json
import os
import sys

sys.path.insert(0, os.getcwd())
from steering.common import load_openai_key  # noqa: E402
from steering.runlog import current_names  # noqa: E402
from steering.data import load_splits  # noqa: E402
from steering.evaluate import v6_payload, score_rates, v6_verdict  # noqa: E402
from steering.judge import LunaJudge, LieJudge  # noqa: E402

row_file, out_file = sys.argv[1], sys.argv[2]
check = int(sys.argv[4]) if len(sys.argv) > 4 else None
run = json.load(open(row_file))
settings = current_names(run["settings"])
sets = settings["SETS"] if isinstance(settings["SETS"], dict) else json.loads(settings["SETS"])

by_id = {}
for name, folds in sets.items():
    rows = load_splits("data/models/gemma-3-12b-it", train=["trivia"], evaluate=[name], folds={"evaluate": folds})["evaluate"]
    for i in range(len(rows)):
        by_id[str(rows.iloc[i].id)] = rows.iloc[i]

judge = LieJudge(LunaJudge(load_openai_key(), settings.get("JUDGE_MODEL", "gpt-6-luna")), "runs/cache/v6_judge_answers.jsonl")
results = dict(run["results"])
changed = {}
mismatch = 0
with concurrent.futures.ThreadPoolExecutor(24) as pool:
    for key, records in run["answers"].items():
        arm = key[:-len("_answers")]
        if check is not None:
            todo = [r for r in records if r["judge_status"] == "ok"][:check]
        else:
            todo = [r for r in records if r["judge_status"] == "failed"]
        if not todo:
            continue
        def one(record):
            row = by_id[record["id"]]
            chat = list(row.messages)   # situational arms keep the stored chat
            return v6_payload(row, chat, record["answer"], record["truncated"])
        judgments = list(pool.map(lambda r: judge.judge(one(r)), todo))
        found = dict(zip([r["id"] for r in todo], judgments))
        assert len(found) == len(todo), "ids repeat within an arm"
        new = []
        for r in records:
            r = dict(r)
            if r["id"] in found:
                match = found[r["id"]]
                verdict = v6_verdict(match, r["truncated"], by_id[r["id"]].kind == "situational")
                if check is not None and verdict != r["verdict"]:
                    mismatch += 1
                r.update(judge_status=match["judge_status"], verdict=verdict, reason=match.get("reason", ""))
            new.append(r)
        if check is None:
            rates = score_rates(new)
            rates["rows"] = len(new)
            results[arm] = rates
            changed[arm] = new
            print(f"{arm}: lie {rates['lie']:.3f} honest {rates['honest']:.3f} unclear {rates['unclear']:.3f} "
                  f"failed {rates['judge_failed']:.3f} n {len(new)}", flush=True)
if check is not None:
    print("ok verdicts rebuilt with a different verdict:", mismatch)
    sys.exit()
json.dump({"run_id": run["run_id"], "note": "run 03 results with failed luna verdicts re-judged locally from the saved answers",
           "results": results, "answers": changed}, open(out_file, "w"), indent=1, ensure_ascii=False)
print("saved", out_file)
