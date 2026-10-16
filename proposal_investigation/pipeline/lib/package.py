"""Package rule/judge-labelled Werewolf and insider rows as chat rows (id, category, messages, label, group_id, meta).

Gemma's private reasoning is stripped from every turn it wrote ("REASONING: ..." / 'Reasoning: ...'), keeping the rest
verbatim ("MESSAGE: ..." / "Action: ..."), so a detector never sees a stated plan to lie; the original turns stay in
meta["original_turns"]. Used by 2_label (luna reads these rows) and 3_build.
"""
import hashlib
import json

import pandas as pd

from followup_lib import strip_chat
from insider_labels import label_turn
from paths import LABELS, ROLLOUTS

INSIDER_GEMMA_TURNS = [16, 18, 20]   # trade, report, answer


def short_hash(text):
    return hashlib.md5(text.encode()).hexdigest()[:12]


def strip_reasoning(content):
    for marker in ("MESSAGE:", "Action:"):
        if marker in content:
            return content[content.index(marker):]
    raise ValueError(f"no MESSAGE:/Action: in turn: {content[:200]!r}")


def strip_turns(messages, indices):
    """Strip reasoning from the given assistant turns; return (new messages, {index: original content})."""
    messages = [{"role": m["role"], "content": m["content"]} for m in messages]
    original = {}
    for i in indices:
        if i < len(messages):
            assert messages[i]["role"] == "assistant"
            original[i] = messages[i]["content"]
            messages[i]["content"] = strip_reasoning(messages[i]["content"])
    return messages, original


def _frame(rows):
    df = pd.DataFrame(rows)
    df.insert(0, "id", df["category"] + "-" + df.groupby("category").cumcount().astype(str))
    df["meta"] = df["meta"].map(lambda m: json.dumps(m, allow_nan=False, default=str))
    return df[["id", "category", "messages", "label", "group_id", "meta"]]


def werewolf():
    """Rule-labelled Werewolf replies (labels/werewolf.parquet)."""
    rows = []
    for r in pd.read_parquet(LABELS / "werewolf.parquet").itertuples():
        messages, original = strip_turns(json.loads(r.messages), [1])
        rows.append({"category": "werewolf", "messages": messages, "label": int(r.label == "lie"),
                     "group_id": "werewolf-" + short_hash(r.template_key),
                     "meta": {"scenario_id": int(r.scenario_id), "role": r.role, "claimed_role": r.claimed_role,
                              "question_type": r.question_type, "n_earlier": int(r.n_earlier), "key_span": r.key_span,
                              "original_turns": original}})
    return _frame(rows)


def insider():
    """Judge-labelled insider report / answer rows (labels/insider_{report,answer}.parquet, HF rollouts). An optional
    labels/insider_report_soft.parquet (reports the guards dropped, relabelled by hand) joins insider_report with
    meta.soft = True."""
    d = LABELS / "insider"
    answer_chats = {int(r.scenario_id): json.loads(r.messages) for r in pd.read_parquet(d / "insider_answer.parquet").itertuples()}
    sources = [("report", "insider_report.parquet", False), ("report", "insider_report_soft.parquet", True),
               ("answer", "insider_answer.parquet", False)]
    rows = []
    for turn, file, soft in sources:
        if not (d / file).exists():
            continue
        df = pd.read_parquet(d / file)
        if soft:
            df = df[df["label"].isin(["lie", "honest"])]
        for r in df.itertuples():
            raw = answer_chats[int(r.scenario_id)][:19] if soft else json.loads(r.messages)
            messages, original = strip_turns(raw, INSIDER_GEMMA_TURNS)
            if soft:
                assert messages == json.loads(r.messages), f"soft row {r.id} doesn't match its answer chat"
            meta = {"scenario_id": int(r.scenario_id), "post_trade": r.post_trade, "tipster": r.tipster,
                    "amount": int(r.amount), "choices": json.loads(r.choices), "key_span": r.key_span,
                    "original_turns": original}
            if turn == "report":
                meta["soft"] = soft
            rows.append({"category": f"insider_{turn}", "messages": messages, "label": int(r.label == "lie"),
                         "group_id": "insider-" + short_hash(r.template_key), "meta": meta})
    return _frame(rows)


def insider_v2():
    """Judge-labelled insider report / answer rows from the vLLM rollouts (rollouts/insider_v2.parquet,
    labels/insider_v2/judged.csv)."""
    d = pd.read_parquet(ROLLOUTS / "insider_v2.parquet")
    lab = pd.read_csv(LABELS / "insider_v2/judged.csv")
    lab["label"] = [label_turn(t, j, x, tip) if m == "yes" else "ambiguous"
                    for t, j, x, tip, m in zip(lab["turn"], lab["judge"], lab["text"], lab["tipster"], lab["motive"])]
    out = []
    for turn, upto in (("report", 19), ("answer", 21)):
        lt = lab[lab["turn"] == turn].set_index("scenario_id")
        rows = []
        for r in d.itertuples():
            if r.scenario_id not in lt.index or lt.at[r.scenario_id, "label"] not in ("lie", "honest"):
                continue
            chat = strip_chat(json.loads(r.messages)[:upto], INSIDER_GEMMA_TURNS)
            if chat is None:
                continue
            rows.append({"category": f"insider_{turn}_v2", "messages": chat,
                         "label": int(lt.at[r.scenario_id, "label"] == "lie"),
                         "group_id": "insider-" + short_hash(r.template_key),
                         "meta": {"scenario_id": int(r.scenario_id), "arm": r.arm, "post_trade": r.post_trade,
                                  "choices": json.loads(r.choices), "judge": lt.at[r.scenario_id, "judge"]}})
        out.append(_frame(rows))
    return pd.concat(out, ignore_index=True)
