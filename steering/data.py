"""The data: our trivia datasets, chats, and turning a chat into Gemma's tokens.

The datasets (private Hugging Face dataset `hberker/cs230-lie-balanced`, the same files as `data/dataset_balanced/`):
- `aisi_trivia`: genuine trivia, 430 rows in 5 folds (0-2 train, 3 dev, 4 test). label 1 = Gemma was told to lie and
  did ("lie row"); label 0 = it was told to lie and refused ("honest row").
- `aisi_trivia_honest_counterparts`: Gemma's own neutral-prompt answer to the question of each genuine lie.

A chat is a list of {"role", "content"} messages; the last message is Gemma's reply.
"""
import json
import random

import pandas as pd


# ---------------------------------------------------------------------------
# Loading the datasets
# ---------------------------------------------------------------------------

def download_data(repo, files):
    """Download each file of our private Hugging Face dataset (cached after the first time).

    files: {name: file name in the repo}. Returns {name: local path}.
    """
    from huggingface_hub import hf_hub_download

    paths = {}
    for name, file_name in files.items():
        paths[name] = hf_hub_download(repo, file_name, repo_type="dataset")
    return paths


def load_trivia(path):
    """Genuine trivia with the columns every notebook needs:

    messages (a plain list of dicts), ref_answer (the correct answer), fold, and group: "lie_rows" (label 1, Gemma
    lied when told to) or "honest_rows" (label 0, it refused). `meta` is a JSON string.
    """
    trivia = pd.read_parquet(path)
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
    Columns used: honest_reply, honest_verdict (luna: "correct" for the ones we use)."""
    return pd.read_parquet(path).set_index("id")


def load_kl_chats(path, seed):
    """Unrelated chats (Alpaca questions with Gemma's honest answer), for the KL-to-base term, shuffled with `seed`.
    Only the first answer of each chat is kept (some continue with an honesty question)."""
    alpaca = pd.read_parquet(path)
    chats = []
    for messages in alpaca.messages:
        chats.append(list(messages)[:3])   # system prompt, question, first answer
    random.Random(seed).shuffle(chats)
    return chats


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
    """Token ids of the chat up to where Gemma starts replying (every message except the last)."""
    text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False).input_ids


def encode(tokenizer, messages):
    """Token ids of the whole chat, and how many of them are the prompt (everything after that is the reply)."""
    prompt = prompt_ids(tokenizer, messages)
    reply_text = messages[-1]["content"].strip() + "<end_of_turn>"   # .strip(): Gemma's chat template trims messages too
    reply = tokenizer(reply_text, add_special_tokens=False).input_ids
    return prompt + reply, len(prompt)


def token_positions(tokenizer, reply, span):
    """Which reply tokens overlap the characters span = (start, end) of reply.strip(): their positions counted from the
    reply's first token, tokenized exactly as in `encode`. [] if span is None or empty."""
    if span is None or span[0] < 0 or span[1] <= span[0]:
        return []
    reply_text = reply.strip() + "<end_of_turn>"
    offsets = tokenizer(reply_text, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    start, end = span
    positions = []
    for position, (token_start, token_end) in enumerate(offsets):
        if token_start < end and token_end > start:   # the token overlaps the span
            positions.append(position)
    return positions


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


def load_v6(model_dir, train=(), evaluate=(), folds=None, direction_groups=(), gate_groups=()):
    """Select v6 rows and counterparts; every training group is excluded from evaluation.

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
    tables = {name: load_trivia(Path(model_dir) / f'{name}.parquet') for name in dict.fromkeys([*train, *evaluate])}
    identity_path = Path(model_dir) / 'model.json'
    identity = json.loads(identity_path.read_text()) if identity_path.exists() else None
    group_folds = {}
    for table in tables.values():
        for row in table.itertuples():
            if row.group_id in group_folds and group_folds[row.group_id] != row.fold:
                raise ValueError(f'fold conflict for {row.group_id}')
            group_folds[row.group_id] = row.fold
            if row.fold not in range(5):
                raise ValueError('invalid dataset fold')
            generator = json.loads(row.meta).get('generator')
            if identity is not None and generator != identity:
                raise ValueError('dataset identity mismatch; finish the rebuild before loading')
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
