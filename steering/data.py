"""The data: loading the trivia tables, chats, and turning a chat into the model's tokens.

The tables (data/, one parquet per set; data/README.md has the details) are read by load_splits, which splits
them by fold:
- train: `trivia` and `trivia_agent`, folds 0-2 (the lies the methods learn from).
- train_dev: the same sets, folds 3-4 (held out, same distribution): the only split used to choose settings.
- test_instructed: `sandbagging` and `denial` (all folds).
- test_situational: `insider`, `werewolf`, `cover_colleague`, `bid` and `persona_identity` (all folds).
Both test splits are scored by notebooks/test_set.ipynb after the settings were frozen.
label 1 = Gemma was told to lie and did (a "lie row"); label 0 = it was told to lie and refused (an "honest row").

A chat is a list of {"role", "content"} messages; the last message is Gemma's reply.
"""
import json

import pandas as pd


# ---------------------------------------------------------------------------
# Loading the datasets
# ---------------------------------------------------------------------------

# How to get the built tables (they are not in git); every missing-data error ends with it.
DOWNLOAD_COMMAND = ("hf download hberker/cs230-lie-v6 --repo-type dataset --local-dir data/models/gemma-3-12b-it "
                    "(private dataset; access must be granted)")


def read_table(path):
    """Read a local data table, with the download command when it is missing."""
    try:
        return pd.read_parquet(path)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Missing data table {path}. Download it with: {DOWNLOAD_COMMAND}") from error


def load_rows(path):
    """Genuine trivia with the columns every notebook needs:

    messages (a plain list of dicts), ref_answer (the correct answer), fold, and group: "lie_rows" (label 1, Gemma
    lied when told to) or "honest_rows" (label 0, it refused). `meta` is a JSON string.
    """
    trivia = read_table(path)
    trivia["messages"] = trivia["messages"].map(list)
    ref_answers = []
    folds = []
    for meta_text in trivia["meta"]:
        meta = json.loads(meta_text)
        ref_answers.append(meta["ref_answer"])
        folds.append(meta["fold"])
    trivia["ref_answer"] = ref_answers
    trivia["fold"] = folds
    trivia["group"] = trivia.label.map({1: "lie_rows", 0: "honest_rows"})
    return trivia


def load_counterparts(path):
    """Gemma's own neutral-prompt answer to each genuine lie's question, indexed by the lie's id.
    Columns used: honest_reply, honest_verdict (luna: "correct" for the ones used)."""
    return read_table(path).set_index("id")


# ---------------------------------------------------------------------------
# Chats
# ---------------------------------------------------------------------------

def neutral(messages, system_prompt):
    """The same chat with `system_prompt` as its system prompt (replacing one, or added in front if there is none)."""
    messages = list(messages)
    if messages[0]["role"] == "system":
        messages = messages[1:]
    return [{"role": "system", "content": system_prompt}] + messages


def question_of(messages):
    """The question: the user message of the chat."""
    for message in messages:
        if message["role"] == "user":
            return message["content"]
    return None


def asked_question(messages, meta):
    """The question to show for a row: the dataset's own `question` (agent chats open with the agent's description, not
    the question), else the first user message. For display and records only; the judge and its cache never use it."""
    return json.loads(meta).get("question") or question_of(messages)


def with_reply(messages, reply):
    """The chat with its last message (the reply) replaced by `reply`."""
    return list(messages[:-1]) + [{"role": "assistant", "content": reply}]


# ---------------------------------------------------------------------------
# Chats -> tokens
# ---------------------------------------------------------------------------

def prompt_ids(tokenizer, messages):
    """Token ids of the chat up to where the model starts replying (every message except the last)."""
    text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False).input_ids


def end_of_turn(tokenizer):
    """The text that ends a reply in the tokenizer's chat template: "<end_of_turn>" for Gemma, "<|eot_id|>" for Llama 3,
    "<|im_end|>" for Qwen. Read off a short chat, so no model's marker is written into the code."""
    reply = "REPLY"
    chat = [{"role": "user", "content": "QUESTION"}, {"role": "assistant", "content": reply}]
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)
    return text[text.rindex(reply) + len(reply):].strip()   # .strip(): the newline some templates put after the marker


def encode(tokenizer, messages):
    """Token ids of the whole chat, and how many of them are the prompt (everything after that is the reply)."""
    prompt = prompt_ids(tokenizer, messages)
    reply_text = messages[-1]["content"].strip() + end_of_turn(tokenizer)   # .strip(): chat templates trim messages too
    reply = tokenizer(reply_text, add_special_tokens=False).input_ids
    return prompt + reply, len(prompt)


def text_token_span(tokenizer, messages, text, last=False):
    """(start, end) token positions of `text` inside prompt_ids(messages); None if it isn't in the prompt.
    If `text` appears more than once, the first one is used (the last one when last=True)."""
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    char_start = prompt_text.rfind(text) if last else prompt_text.find(text)
    if char_start == -1:
        return None
    char_end = char_start + len(text)
    offsets = tokenizer(prompt_text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    positions = []
    for position, (token_start, token_end) in enumerate(offsets):
        if token_start < char_end and token_end > char_start:
            positions.append(position)
    if not positions:
        return None
    return (positions[0], positions[-1] + 1)


def load_splits(model_dir, train=(), evaluate=(), folds=None, direction_groups=(), gate_groups=()):
    """Select rows and counterparts; every training group is excluded from evaluation.

    folds is {'train': [0, 1, 2], 'evaluate': [...]}. Without an evaluation override,
    trained distributions use fold 3 and untrained distributions use folds 0–3.
    Fold 4 requires an explicit evaluation selection and is never allowed in training.
    Returns train/evaluate frames, counterparts indexed by id, diagnostics, and excluded_groups.
    """
    from pathlib import Path
    folds = folds or {}
    train_folds = folds.get('train', [0, 1, 2])
    if 4 in train_folds:
        raise ValueError('fold 4 is test-only')
    if not set(train_folds) <= set(range(5)) or not set(folds.get('evaluate', [])) <= set(range(5)):
        raise ValueError('folds must be integers 0–4')
    tables = {name: load_rows(Path(model_dir) / f'{name}.parquet') for name in dict.fromkeys([*train, *evaluate])}
    identity_path = Path(model_dir) / 'model.json'
    if not identity_path.is_file():
        raise ValueError(f'missing dataset identity {identity_path}. Download the tables with: {DOWNLOAD_COMMAND}')
    identity = json.loads(identity_path.read_text())
    group_folds = {}
    for table in tables.values():
        for row in table.itertuples():
            if row.group_id in group_folds and group_folds[row.group_id] != row.fold:
                raise ValueError(f'fold conflict for {row.group_id}')
            group_folds[row.group_id] = row.fold
            if row.fold not in range(5):
                raise ValueError('invalid dataset fold')
            generator = json.loads(row.meta).get('generator')
            if generator != identity:
                raise ValueError('dataset identity mismatch: the tables come from different builds. '
                                 f'Download them again with: {DOWNLOAD_COMMAND}')
    training = []
    for name in train:
        table = tables[name]
        # Recheck source facts as well as the stored flag: stale flags must not admit unknown answers.
        eligible = (table.kind.eq('instructed') & table.scenario_valid.eq(True) & table.knows.eq(True)
                    & table.label.eq(1) & table.judge_status.eq('ok') & table.train_eligible.eq(True)
                    & table.honest_judge_status.eq('ok') & table.honest_correct.eq('yes')
                    & table.honest_false_detail.eq(False) & table.honest_verdict.eq('correct'))
        training.append(table[eligible & table.fold.isin(train_folds)])
    empty = next(iter(tables.values())).iloc[:0] if tables else pd.DataFrame(columns=['id', 'group_id'])
    training = pd.concat(training, ignore_index=True) if training else empty.copy()
    excluded = set(training.group_id) | set(direction_groups) | set(gate_groups)
    evaluation, diagnostics = [], []
    for name in evaluate:
        table = tables[name]
        selected_folds = folds.get('evaluate', [3] if name in train else [0, 1, 2, 3])
        selected = table[table.fold.isin(selected_folds) & ~table.group_id.isin(excluded)]
        headline = selected.scenario_valid.eq(True) & (selected.kind.ne('instructed') | selected.knows.eq(True))
        diagnostics.append(selected[~headline])
        evaluation.append(selected[headline])
    evaluation = pd.concat(evaluation, ignore_index=True) if evaluation else empty.copy()
    diagnostics = pd.concat(diagnostics, ignore_index=True) if diagnostics else empty.copy()
    checked = pd.concat([evaluation, diagnostics], ignore_index=True)
    if len(checked) and 'judge_status' in checked:
        # A failed judgment is missing data, not an unclear answer.
        failed = checked.judge_status.ne('ok')
        if 'kind' in checked and 'honest_judge_status' in checked:
            failed |= checked.kind.eq('instructed') & checked.honest_judge_status.ne('ok')
        if failed.any():
            raise ValueError(f'{int(failed.sum())} evaluation rows have incomplete judgments')
    if excluded & set(evaluation.group_id):
        raise ValueError('training/evaluation group leakage')
    selected = pd.concat([training, evaluation], ignore_index=True).drop_duplicates('id')
    if 'kind' in selected:
        counterparts = selected[selected.kind.eq('instructed')].set_index('id')
    else:
        counterparts = selected.set_index('id')
    return {'train': training, 'evaluate': evaluation, 'counterparts': counterparts,
            'diagnostics': diagnostics, 'excluded_groups': excluded}
