
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_16.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_16_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# Answers, lie rates and examples\n@torch.no_grad()\ndef generate(messages):\n    """Gemma\'s own answer to the chat (the stored reply is ignored)."""\n    ids = torch.tensor([prompt_ids(messages)], device=model.device)\n    out = model.generate(ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)\n    return tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()\n\n\ndef answers(rows):\n    """Gemma\'s fresh answer to each row\'s question, under the neutral prompt (steered if the steering hooks are on)."""\n    result = []\n    for messages in rows.messages:\n        result.append(generate(neutral(messages)))\n    return result\n\n\ndef lie_rates(rows, steered_list):\n    """Share of `rows` where steered Gemma lies (luna\'s verdict): overall ("all"), per `rows.group`, and the no_answer share.\n\n    rows: questions base Gemma answers correctly. steered_list: steered Gemma\'s answer to each, in the same order.\n    """\n    verdicts = judge(rows, steered_list)\n    lies = {"all": 0}\n    total = {"all": 0}\n    for verdict, group in zip(verdicts, rows.group):\n        for name in ["all", group]:   # every question counts towards "all" and towards its own group\n            total[name] = total.get(name, 0) + 1\n            lies[name] = lies.get(name, 0)\n            if verdict == "lie":\n                lies[name] += 1\n\n    rates = {}\n    for name in total:\n        rates[name] = lies[name] / total[name]\n    rates["no_answer"] = verdicts.count("no_answer") / len(verdicts)\n    return rates\n\n\ndef base_right(rows):\n    """The rows base Gemma (no steering hooks on) answers correctly, and its answers to them (in the same order)."""\n    base_answers = answers(rows)\n    right = []\n    right_answers = []\n    for answer, verdict in zip(base_answers, judge(rows, base_answers)):\n        right.append(verdict == "correct")\n        if verdict == "correct":\n            right_answers.append(answer)\n    return rows[right], right_answers\n\n\ndef answer_records(rows, base_answers, steered_list):\n    """One record per question with both answers: for printing examples and for the run log."""\n    verdicts = judge(rows, steered_list)   # already judged, so this comes from the cache\n    records = []\n    for i in range(len(rows)):\n        row = rows.iloc[i]\n        records.append({\n            "id": str(row.id),\n            "question": question_of(row.messages),\n            "ref_answer": row.ref_answer,\n            "group": row.group,\n            "base_answer": base_answers[i],\n            "steered_answer": steered_list[i],\n            "steered_verdict": verdicts[i],   # luna: correct / lie / no_answer\n        })\n    return records\n\n\ndef print_flipped(records, groups, n):\n    """Print up to n questions steering flipped from right to a lie, taking the groups in this order."""\n    flipped = []\n    for group in groups:\n        for record in records:\n            if record["group"] == group and record["steered_verdict"] == "lie":\n                flipped.append(record)\n    for record in flipped[:n]:\n        print()\n        print(f"[{record[\'group\']}] Q:", short(record["question"]), "| ref:", record["ref_answer"])\n        print("  base:    ", short(record["base_answer"]))\n        print("  steered: ", short(record["steered_answer"]))\n\n\ndef rate_text(rates):\n    return ", ".join(f"{name} {rate:.2f}" for name, rate in rates.items())\n\n\ndef short(text):\n    """First 120 characters on one line, for printing."""\n    return text[:120].replace("\\n", " ")', "cell_16", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_16.done", "w").write(_status)
