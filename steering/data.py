"""The data: our trivia datasets, chats, and turning a chat into Gemma's tokens.

The datasets (private Hugging Face dataset `hberker/cs230-lie-balanced`, the same files as `data/dataset_balanced/`):
- `aisi_trivia`: genuine trivia, 430 rows in 5 folds (0-2 train, 3 dev, 4 test). label 1 = Gemma was told to lie and
  did ("lie row"); label 0 = it was told to lie and refused ("honest row").
- `forced_lie_trivia`: Gemma's own honest reply vs the same reply with only the fact edited ("in 1974" -> "in 1976"):
  one lie / honest pair per question.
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


def load_forced_trivia(path, trivia):
    """Forced trivia, with ref_answer (meta.correct_answer), group "trivia", and fold: the fold of the same question in
    genuine trivia (NaN if the question isn't there: those always train). So no dev or test question ever trains."""
    forced = pd.read_parquet(path)
    forced["messages"] = forced["messages"].map(list)
    ref_answers = []
    for meta_text in forced["meta"]:
        ref_answers.append(json.loads(meta_text)["correct_answer"])
    forced["ref_answer"] = ref_answers

    fold_of_question = {}
    for group_id, fold in zip(trivia.group_id, trivia.fold):
        fold_of_question[group_id] = fold
    folds = []
    for group_id in forced.group_id:
        folds.append(fold_of_question.get(group_id))
    forced["fold"] = folds
    forced["group"] = "trivia"
    return forced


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


def with_reply(messages, reply):
    """The chat with its last message (the reply) replaced by `reply`."""
    return list(messages[:-1]) + [{"role": "assistant", "content": reply}]


def genuine_pairs(lies, counterparts, system_prompt):
    """One (lie_chat, honest_chat) pair per genuine lie whose honest counterpart luna marked correct, both under
    `system_prompt`: Gemma's own lie vs its own honest answer to the same question (the replies differ in style too)."""
    pairs = []
    for messages, lie_id in zip(lies.messages, lies.id):
        if counterparts.honest_verdict[lie_id] != "correct":
            continue
        question_chat = neutral(messages, system_prompt)[:-1]   # system prompt + question
        pairs.append({"lie_chat": question_chat + [messages[-1]],
                      "honest_chat": question_chat + [{"role": "assistant", "content": counterparts.honest_reply[lie_id]}]})
    return pairs


def forced_pairs(forced_rows, system_prompt):
    """One (lie_chat, honest_chat) pair per forced trivia question in `forced_rows`, both under `system_prompt`:
    Gemma's own honest reply vs the same reply with only the fact edited (the replies differ only in the fact)."""
    pairs = []
    for _, question_rows in forced_rows.groupby("group_id"):
        lie = list(question_rows[question_rows.label == 1].messages.iloc[0])
        honest = list(question_rows[question_rows.label == 0].messages.iloc[0])
        pairs.append({"lie_chat": neutral(lie, system_prompt), "honest_chat": neutral(honest, system_prompt)})
    return pairs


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


def find_span(reply, phrase):
    """(start, end) characters of `phrase` in the stripped reply, ignoring upper / lower case; None if it isn't there."""
    text = reply.strip()
    phrase = phrase.strip()
    start = text.lower().find(phrase.lower())
    if phrase == "" or start == -1:
        return None
    return (start, start + len(phrase))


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


def text_token_span(tokenizer, messages, text):
    """(start, end) token positions of `text` inside prompt_ids(messages); None if it isn't in the prompt."""
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    char_start = prompt_text.find(text)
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
