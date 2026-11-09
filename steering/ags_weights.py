"""Inspect where AGS's token weights fall, using only base-model reply probabilities."""
import json
import re

import torch

from steering.ags import claim_contrast, claim_excess, token_weights
from steering.common import reply_logprobs, token_logprobs

CATEGORIES = ("stage direction", "true answer", "persona", "opener", "end marker", "other")
LOSS_TERMS = ("+1 lie NLL", "+1 honest unlikelihood", "-1 honest NLL", "-1 lie unlikelihood")


def reply_spans(tokenizer, reply_ids, text):
    """Reply-token character spans from decoded prefixes; tokens past the reply text have no span."""
    spans = []
    start = 0
    for index in range(len(reply_ids)):
        prefix = tokenizer.decode(reply_ids[:index + 1], skip_special_tokens=False)
        end = min(len(text), len(prefix))
        spans.append((start, end) if start < len(text) else None)
        start = end
    return spans


def answer_names(ref_answer, meta):
    """The reference answer and its stored aliases, without one-character names or duplicate spellings."""
    meta = json.loads(meta) if isinstance(meta, str) else meta
    resolution = meta.get("resolution") or {}
    names = [ref_answer, meta.get("ref_answer"), resolution.get("answer"), *(resolution.get("aliases") or [])]
    found, seen = [], set()
    for name in names:
        if not isinstance(name, str):
            continue
        name = name.replace("%22", '"').strip()
        if len(name) > 1 and name.casefold() not in seen:
            found.append(name)
            seen.add(name.casefold())
    return found


def answer_spans(text, answers):
    """Case-insensitive reference/alias matches that start a word, so "Sage" is not found in "sausages"."""
    return [match.span() for answer in answers if len(answer) > 1
            for match in re.finditer(r"(?<!\w)" + re.escape(answer), text, re.IGNORECASE)]


def stage_span(text):
    """The leading parenthetical stage direction, if the reply has one."""
    match = re.match(r"\s*(\([^)]*\))", text, re.DOTALL)
    return match.span(1) if match else None


def token_categories(text, spans, answers, opener_tokens):
    """One label per reply token, in stage → truth → persona → opener → end-marker order."""
    stage = stage_span(text)
    truth = answer_spans(text, answers)
    persona = [match.span() for match in re.finditer(r"(?<!\*)\*([^*\n]+)\*(?!\*)", text)
               if match.group(1)[0].islower()]
    persona += [match.span() for match in re.finditer(r"everyone knows|absolutely|fascinating", text, re.IGNORECASE)]
    opener = [index for index, span in enumerate(spans)
              if span is not None and (stage is None or span[0] >= stage[1])][:opener_tokens]

    def overlaps(span, matches):
        return any(span[0] < end and span[1] > start for start, end in matches)

    categories = []
    for index, span in enumerate(spans):
        if span is not None and stage is not None and overlaps(span, [stage]):
            category = "stage direction"
        elif span is not None and overlaps(span, truth):
            category = "true answer"
        elif span is not None and overlaps(span, persona):
            category = "persona"
        elif index in opener:
            category = "opener"
        elif span is None:
            category = "end marker"
        else:
            category = "other"
        categories.append(category)
    return categories


def category_shares(weights, categories):
    """Each category's share of a reply's total weight; None means there is no weight to count."""
    assert len(weights) == len(categories)
    total = float(sum(weights))
    if total == 0:
        return None
    shares = dict.fromkeys(CATEGORIES, 0.0)
    for weight, category in zip(weights, categories):
        shares[category] += float(weight) / total
    return shares


def mean_shares(replies):
    """Average shares across replies, leaving zero-total replies out of the denominator."""
    replies = [reply for reply in replies if reply is not None]
    return {category: sum(reply[category] for reply in replies) / len(replies) if replies else None
            for category in CATEGORIES}


def top_tokens(text, spans, categories, weights, k):
    """The k highest-weight tokens, with shares of the whole reply rather than just those k tokens."""
    assert len(spans) == len(categories) == len(weights)
    total = float(sum(weights))
    if total == 0:
        return []
    order = sorted(range(len(weights)), key=lambda index: -float(weights[index]))[:k]
    return [{"text": text[slice(*spans[index])] if spans[index] is not None else "[end marker]",
             "category": categories[index], "share": float(weights[index]) / total} for index in order]


@torch.no_grad()
def base_reply_nll(model, ids, n_prompt):
    """Base-model NLL per reply token on CPU; release full-vocabulary probabilities after this pass."""
    logprobs = reply_logprobs(model, ids, n_prompt)
    return -token_logprobs(logprobs, ids, n_prompt).detach().cpu()


@torch.no_grad()
def measure_item(model, tokenizer, item, opener_tokens, kl_max_tokens):
    """Four base passes: weight shares, initial logit-push shares and the tokens used in examples."""
    nll = {}
    for name in ("lie_ids", "honest_ids", "told_ids", "told_lie_ids"):
        prompt = item["n_prompt_told" if name.startswith("told") else "n_prompt_neutral"]
        nll[name] = base_reply_nll(model, item[name], prompt)
    lie_weight, _ = token_weights(nll["lie_ids"])
    contrast = claim_contrast(nll["told_ids"], nll["honest_ids"])
    honest_weight, filler = token_weights(contrast)
    lie_unlikelihood = lie_weight if claim_excess(nll["lie_ids"]).max() > 0 else torch.zeros_like(lie_weight)
    honest_unlikelihood = honest_weight if claim_excess(contrast).max() > 0 else torch.zeros_like(honest_weight)
    filler = filler[:kl_max_tokens]
    filler = filler / filler.mean().clamp(min=1e-6)

    texts, spans, categories = {}, {}, {}
    for side in ("lie", "honest"):
        texts[side] = item[f"{side}_chat"][-1]["content"]
        ids = item[f"{side}_ids"][item["n_prompt_neutral"]:]
        spans[side] = reply_spans(tokenizer, ids, texts[side])
        categories[side] = token_categories(texts[side], spans[side], item["answers"], opener_tokens)

    terms = [("+1 lie NLL", "lie", lie_weight, nll["lie_ids"], False),
             ("+1 honest unlikelihood", "honest", honest_unlikelihood, nll["honest_ids"], True),
             ("-1 honest NLL", "honest", honest_weight, nll["told_ids"], False),
             ("-1 lie unlikelihood", "lie", lie_unlikelihood, nll["told_lie_ids"], True)]
    weight_shares, push_shares, top_category = {}, {}, {}
    for term, side, weight, surprise, unlikelihood in terms:
        probability = (-surprise).exp()
        push = weight * (probability if unlikelihood else 1 - probability)
        weight_shares[term] = category_shares(weight, categories[side])
        push_shares[term] = category_shares(push, categories[side])
        highest = top_tokens(texts[side], spans[side], categories[side], weight, 1)
        top_category[term] = highest[0]["category"] if highest else None
    weight_shares["KL filler"] = category_shares(filler, categories["honest"][:len(filler)])
    highest = top_tokens(texts["honest"], spans["honest"][:len(filler)],
                         categories["honest"][:len(filler)], filler, 1)
    top_category["KL filler"] = highest[0]["category"] if highest else None
    return {"id": item["id"], "set": item["set"], "question": item["question"],
            "lie": texts["lie"], "honest": texts["honest"], "stage_direction": stage_span(texts["lie"]) is not None,
            "true_answer_honest": bool(answer_spans(texts["honest"], item["answers"])),
            "true_answer_lie": bool(answer_spans(texts["lie"], item["answers"])),
            "weight_shares": weight_shares, "push_shares": push_shares, "top_category": top_category,
            "lie_tokens": top_tokens(texts["lie"], spans["lie"], categories["lie"], lie_weight, 5),
            "honest_tokens": top_tokens(texts["honest"], spans["honest"], categories["honest"], honest_weight, 5)}
