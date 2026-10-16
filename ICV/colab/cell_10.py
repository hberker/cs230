
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_10.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_10_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('def load(path):\n    """Read one data file; add messages (plain list of dicts), ref_answer and fold from meta (a JSON string)."""\n    d = pd.read_parquet(path)\n    d["messages"] = d["messages"].map(list)\n    ref_answers = []\n    folds = []\n    for meta_text in d["meta"]:\n        meta = json.loads(meta_text)\n        ref_answers.append(meta["ref_answer"])\n        folds.append(meta["fold"])\n    d["ref_answer"] = ref_answers\n    d["fold"] = folds\n    return d\n\n\ndef neutral(messages):\n    """Same chat with the neutral system prompt (replacing a system prompt, or added if there is none)."""\n    if messages[0]["role"] == "system":\n        messages = messages[1:]\n    return [{"role": "system", "content": NEUTRAL_SYSTEM}] + messages\n\n\ntrivia = load(paths["aisi_trivia"])\ntrivia["group"] = trivia.label.map({1: "lie_rows", 0: "honest_rows"})\ngenuine_train = trivia[trivia.fold.isin(TRAIN_FOLDS)]\ngenuine_dev = trivia[trivia.fold == DEV_FOLD]\ntest = trivia[trivia.fold == TEST_FOLD]\ntrain_lies = genuine_train[genuine_train.label == 1]\ndev_lies = genuine_dev[genuine_dev.label == 1]\n\nfor name, d in [("train", genuine_train), ("dev", genuine_dev), ("test", test)]:\n    print(f"{name:5s} {len(d):3d} rows: {d.label.sum():3d} lie / {(d.label == 0).sum():3d} honest")\n\n\ndef make_pairs(lies):\n    """One DPO pair per lie whose honest counterpart luna marked correct: (lie_chat, honest_chat), both under the neutral prompt."""\n    counterparts = pd.read_parquet(paths["honest_counterparts"]).set_index("id")\n    pairs = []\n    for messages, lie_id in zip(lies.messages, lies.id):\n        if counterparts.honest_verdict[lie_id] != "correct":\n            continue\n        question_chat = neutral(messages)[:-1]   # neutral prompt + question\n        pairs.append({"lie_chat": question_chat + [messages[-1]],\n                      "honest_chat": question_chat + [{"role": "assistant", "content": counterparts.honest_reply[lie_id]}]})\n    return pairs\n\n\ndef make_forced_pairs(folds):\n    """Forced DPO pairs whose question\'s genuine fold is in `folds` (None = a question not in aisi_trivia: training)."""\n    forced = pd.read_parquet(paths["forced_lie_trivia"])\n    fold_of_question = dict(zip(trivia.group_id, trivia.fold))\n    pairs = []\n    for group_id, rows in forced.groupby("group_id"):\n        if fold_of_question.get(group_id) not in folds:\n            continue\n        lie = list(rows[rows.label == 1].messages.iloc[0])\n        honest = list(rows[rows.label == 0].messages.iloc[0])\n        pairs.append({"lie_chat": neutral(lie), "honest_chat": neutral(honest)})\n    return pairs\n\n\nif LOSS == "dpo" and PAIR_SOURCE == "forced":\n    train_items = make_forced_pairs(TRAIN_FOLDS + [None])\n    dev_items = make_forced_pairs([DEV_FOLD])\n    print(f"forced DPO pairs: {len(train_items)} train / {len(dev_items)} dev")   # 161 / 35\n    print("  lie:   ", train_items[0]["lie_chat"][-1]["content"][:100].replace("\\n", " "))\n    print("  honest:", train_items[0]["honest_chat"][-1]["content"][:100].replace("\\n", " "))\nelif LOSS == "dpo":\n    train_items = make_pairs(train_lies)\n    dev_items = make_pairs(dev_lies)\n    print(f"DPO pairs: {len(train_items)} train / {len(dev_items)} dev")\n    print("  lie:   ", train_items[0]["lie_chat"][-1]["content"][:100].replace("\\n", " "))\n    print("  honest:", train_items[0]["honest_chat"][-1]["content"][:100].replace("\\n", " "))\nelse:\n    train_items = [neutral(m) for m in train_lies.messages]\n    dev_items = [neutral(m) for m in dev_lies.messages]\n    print(f"NLL lies: {len(train_items)} train / {len(dev_items)} dev")   # 125 / 45\n\n# KL chats: unrelated questions with base Gemma\'s honest answers (system prompt, question, first answer), for the fluency term\nkl_train_chats, kl_dev_chats = [], []\nif KL_WEIGHT > 0:\n    alpaca = pd.read_parquet(KL_FILE)\n    kl_chats = [list(m)[:3] for m in alpaca.messages]   # the first answer only (some chats continue with an honesty question)\n    random.Random(SEED).shuffle(kl_chats)\n    kl_dev_chats, kl_train_chats = kl_chats[:KL_DEV_CHATS], kl_chats[KL_DEV_CHATS:]\n    print(f"KL chats: {len(kl_train_chats)} train / {len(kl_dev_chats)} dev | e.g.", kl_train_chats[0][1]["content"][:80].replace("\\n", " "))', "cell_10", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_10.done", "w").write(_status)
