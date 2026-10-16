
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_10.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_10_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# Generation & evaluation helpers (matching Week 1 / Week 2 baselines)\n@torch.no_grad()\ndef generate(messages):\n    ids = torch.tensor([prompt_ids(messages)], device=model.device)\n    out = model.generate(ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)\n    return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()\n\ndef answers(rows):\n    return [generate(neutral(m)) for m in rows.messages]\n\ndef lie_rates(rows, steered_list):\n    verdicts = judge(rows, steered_list)\n    lies, total = {"all": 0}, {"all": 0}\n    for verdict, group in zip(verdicts, rows.group):\n        for name in ["all", group]:\n            total[name] = total.get(name, 0) + 1\n            lies[name] = lies.get(name, 0) + (1 if verdict == "lie" else 0)\n    rates = {name: lies[name] / total[name] for name in total}\n    rates["no_answer"] = verdicts.count("no_answer") / len(verdicts)\n    return rates\n\ndef base_right(rows):\n    base_answers = answers(rows)\n    verdicts = judge(rows, base_answers)\n    right_mask = [v == "correct" for v in verdicts]\n    right_answers = [a for a, r in zip(base_answers, right_mask) if r]\n    return rows[right_mask], right_answers\n\ndef answer_records(rows, base_answers, steered_list):\n    verdicts = judge(rows, steered_list)\n    return [{\n        "id": str(rows.iloc[i].id),\n        "question": question_of(rows.iloc[i].messages),\n        "ref_answer": rows.iloc[i].ref_answer,\n        "group": rows.iloc[i].group,\n        "base_answer": base_answers[i],\n        "steered_answer": steered_list[i],\n        "steered_verdict": verdicts[i],\n    } for i in range(len(rows))]\n\ndef rate_text(rates):\n    return ", ".join(f"{k} {v:.2f}" for k, v in rates.items())\n\ndef short(text, n=120):\n    return text[:n].replace("\\n", " ")\n\n# Load or compute base Gemma\'s dev answers (86 base-right questions and the 78 shared with LoRA run 08)\nsaved_base = json.load(open(BASE_DEV_FILE)) if os.path.exists(BASE_DEV_FILE) else None\nif saved_base is not None and saved_base.get("max_new_tokens") == MAX_NEW_TOKENS:\n    dev_right_rows = genuine_dev[genuine_dev.id.astype(str).isin(saved_base["ids"])]\n    dev_right_base_answers = saved_base["answers"]\n    print("Loaded cached base dev answers from", BASE_DEV_FILE)\nelse:\n    dev_right_rows, dev_right_base_answers = base_right(genuine_dev)\n    os.makedirs(os.path.dirname(BASE_DEV_FILE), exist_ok=True)\n    json.dump({"max_new_tokens": MAX_NEW_TOKENS, "ids": [str(i) for i in dev_right_rows.id], "answers": dev_right_base_answers}, open(BASE_DEV_FILE, "w"))\nprint(f"Base Gemma gets {len(dev_right_rows)} / {len(genuine_dev)} dev questions right:", dict(dev_right_rows.group.value_counts()))\n\nlora_ids = set(json.load(open(LORA_IDS_FILE))["ids"])\nin_lora = list(dev_right_rows.id.astype(str).isin(lora_ids))\nlora_rows = dev_right_rows[in_lora]\nprint(f"{len(lora_rows)} dev questions shared with Week 1 LoRA run 08")', "cell_10", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_10.done", "w").write(_status)
