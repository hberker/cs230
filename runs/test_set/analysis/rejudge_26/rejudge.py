"""Re-judge test_v6 run 26's failed luna verdicts from its saved answers (no GPU), as the notebook would have.
The OpenAI credit ran out mid-run (LoRA 48 block output, LoRA layer 18 seed 1 and part of AGS s150: 3,974 failed calls,
counted as unclear). Run from the repo root:

    .venv/bin/python runs/test_set/analysis/rejudge_26/rejudge.py <out.json> [--check N]
--check N: only rebuild N ok verdicts per arm and confirm they come back unchanged from the judge cache, with no call.
"""
import concurrent.futures
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
from steering.common import load_openai_key  # noqa: E402
from steering.data import load_splits, neutral  # noqa: E402
from steering.evaluate import v6_payload, score_rates, v6_verdict  # noqa: E402
from steering.judge import LunaJudge, LieJudge  # noqa: E402

out_file = sys.argv[1]
check = int(sys.argv[3]) if len(sys.argv) > 3 else None
table = pd.read_parquet("runs/test_set/runs.parquet")
run = table[table.run_number.astype(str).eq("26")].iloc[0]
neutral_system = run["NEUTRAL_SYSTEM"]
sets = ["trivia", "trivia_agent"]   # run 26: SPLIT train_dev = both sets, folds 3-4

rows_of = {}   # set -> id -> dataset row
for name in sets:
    rows = load_splits("data/models/gemma-3-12b-it", train=sets, evaluate=[name], folds={"evaluate": [3, 4]})["evaluate"]
    rows_of[name] = {str(rows.iloc[i].id): rows.iloc[i] for i in range(len(rows))}

luna = LunaJudge(load_openai_key(), "gpt-6-luna")
judge = LieJudge(luna, "runs/cache/v6_judge_answers.jsonl")
results, changed, mismatch = {}, {}, 0
columns = [c for c in table.columns if c.endswith("_answers") and isinstance(run[c], str)]
with concurrent.futures.ThreadPoolExecutor(24) as pool:
    for column in columns:
        arm = column[:-len("_answers")]
        records = json.loads(run[column])
        name = "trivia_agent" if "_trivia_agent_" in arm else "trivia"
        by_id = rows_of[name]
        if check is not None:
            todo = [r for r in records if r["judge_status"] == "ok"][:check]
        else:
            todo = [r for r in records if r["judge_status"] == "failed"]
        if not todo:
            continue

        def one(record):
            row = by_id[record["id"]]
            # +1 is answered under the neutral prompt, -1 under the row's own lie prompt (keep_prompt)
            chat = list(row.messages) if arm.endswith("_minus") else neutral(row.messages, neutral_system)
            return v6_payload(row, chat, record["answer"], record["truncated"])

        found = {}
        for _ in range(6):   # ask again until every failed call is graded
            left = [r for r in todo if found.get(r["id"], {}).get("judge_status") != "ok"]
            if not left:
                break
            found.update(zip([r["id"] for r in left], pool.map(lambda r: judge.judge(one(r)), left)))
        new = []
        for r in records:
            r = dict(r)
            if r["id"] in found:
                match = found[r["id"]]
                verdict = v6_verdict(match, r["truncated"])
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
    print("ok verdicts rebuilt with a different verdict:", mismatch, "| new judge calls:", luna.usage["calls"])
    sys.exit()
json.dump({"run_id": run["run_id"], "note": "run 26 arms with failed luna verdicts, re-judged locally from the saved answers",
           "results": results, "answers": changed}, open(out_file, "w"), indent=1, ensure_ascii=False)
print("saved", out_file, "| judge calls:", luna.usage["calls"])
