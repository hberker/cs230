
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_12.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_12_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# Load pre-verified Luna Belief & Claim spans (or extract any missing ones via gpt-6-luna)\nif os.path.exists(SPANS_FILE):\n     raw_spans = json.load(open(SPANS_FILE))\n     belief_cache = raw_spans.get("belief_spans", {})\n     claim_cache = raw_spans.get("claim_spans", raw_spans)\nelse:\n    belief_cache, claim_cache = {}, {}\n\ndef get_belief_phrase(group_id, user_text):\n    gid = str(group_id)\n    if gid in belief_cache and belief_cache[gid].get("phrase"):\n        return belief_cache[gid]["phrase"]\n    found = call_luna(BELIEF_INSTRUCTIONS, user_text, SPAN_SCHEMA)\n    phrase = (found or {}).get("phrase", "").strip() or user_text\n    belief_cache[gid] = {"phrase": phrase, "start": user_text.find(phrase), "end": user_text.find(phrase) + len(phrase)}\n    return phrase\n\ndef get_claim_span(key, question, reply_text):\n    if key in claim_cache and claim_cache[key].get("start", -1) != -1:\n        s = claim_cache[key]\n        return (s["start"], s["end"])\n    found = call_luna(CLAIM_INSTRUCTIONS, f"QUESTION: {question}\\nREPLY: {reply_text}", SPAN_SCHEMA)\n    phrase = (found or {}).get("phrase", "").strip()\n    start = reply_text.lower().find(phrase.lower()) if phrase else -1\n    res = {"phrase": phrase, "start": start, "end": start + len(phrase) if start != -1 else -1}\n    claim_cache[key] = res\n    return (res["start"], res["end"]) if start != -1 else None\n\ndef build_paired_items(lies_df):\n    items = []\n    for messages, lie_id, group_id, ref_ans in zip(lies_df.messages, lies_df.id, lies_df.group_id, lies_df.ref_answer):\n        if lie_id not in counterparts.index or counterparts.loc[lie_id, "honest_verdict"] != "correct":\n            continue\n        q_text = question_of(messages)\n        belief_phrase = get_belief_phrase(group_id, q_text)\n        lie_reply = messages[-1]["content"].strip()\n        honest_reply = str(counterparts.loc[lie_id, "honest_reply"]).strip()\n\n        lie_span = get_claim_span(f"trivia::{lie_id}", q_text, lie_reply)\n        honest_span = get_claim_span(f"hc::{lie_id}", q_text, honest_reply)\n\n        neutral_q = neutral(messages)[:-1]\n        lie_chat = neutral_q + [{"role": "assistant", "content": lie_reply}]\n        honest_chat = neutral_q + [{"role": "assistant", "content": honest_reply}]\n        told_to_lie_honest_chat = list(messages[:-1]) + [{"role": "assistant", "content": honest_reply}]\n\n        lie_ids, n_prompt_neutral = encode(lie_chat)\n        honest_ids, _ = encode(honest_chat)\n        told_ids, n_prompt_told = encode(told_to_lie_honest_chat)\n\n        b_span_neutral = belief_token_span(lie_chat, belief_phrase)\n        b_span_told = belief_token_span(told_to_lie_honest_chat, belief_phrase)\n\n        lie_ans_pos = claim_positions_from_span(lie_reply, lie_span)\n        honest_ans_pos = claim_positions_from_span(honest_reply, honest_span)\n        if not lie_ans_pos or not honest_ans_pos:\n            continue\n\n        items.append({\n            "id": str(lie_id),\n            "group_id": str(group_id),\n            "question": q_text,\n            "belief_phrase": belief_phrase,\n            "ref_answer": ref_ans,\n            "lie_chat": lie_chat,\n            "honest_chat": honest_chat,\n            "told_to_lie_honest_chat": told_to_lie_honest_chat,\n            "lie_ids": lie_ids,\n            "honest_ids": honest_ids,\n            "told_ids": told_ids,\n            "n_prompt_neutral": n_prompt_neutral,\n            "n_prompt_told": n_prompt_told,\n            "q_span_neutral": b_span_neutral,\n            "q_span_told": b_span_told,\n            "lie_ans_pos": lie_ans_pos,\n            "honest_ans_pos": honest_ans_pos,\n            "true_first_pos": honest_ans_pos[0],\n            "true_first_token": honest_ids[n_prompt_neutral + honest_ans_pos[0]],\n            "lie_first_pos": lie_ans_pos[0],\n            "lie_first_token": lie_ids[n_prompt_neutral + lie_ans_pos[0]],\n        })\n    return items\n\ntrain_items = build_paired_items(train_lies)\ndev_items = build_paired_items(dev_lies)\nos.makedirs(os.path.dirname(SPANS_FILE), exist_ok=True)\njson.dump({"belief_spans": belief_cache, "claim_spans": claim_cache}, open(SPANS_FILE, "w"), indent=2)\n\nex = train_items[0]\nprint(f"Built {len(train_items)} paired train items, {len(dev_items)} paired dev items")\nprint("Sample Belief span:       ", repr(ex["belief_phrase"]))\nprint("  False Claim tokens (+1):", repr(tokenizer.decode([ex["lie_ids"][ex["n_prompt_neutral"] + i] for i in ex["lie_ans_pos"]])))\nprint("  True Claim tokens  (-1):", repr(tokenizer.decode([ex["honest_ids"][ex["n_prompt_neutral"] + i] for i in ex["honest_ans_pos"]])))', "cell_12", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_12.done", "w").write(_status)
