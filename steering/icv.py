"""ICV (in-context vector): a lie direction per layer, built from activation differences, pushed with a fixed
strength λ. Gemma never trains.

Architecture
    1. Pairs (genuine_pairs): each training lie and honest reply under both the lie and neutral system prompts.
       Read every decoder layer's output at the last reply token, once per chat (read_four_context_diffs).
       These states give one cross-prompt and two same-prompt lie − honest differences per row.
    2. Four directions: raw and standardized means of both difference families. Standardization divides each
       dimension by its spread across pairs (floored at 1% of the layer's median spread). Running statistics
       avoid retaining every difference in CPU memory.
    3. The push (common.Steerer) at the MLP, post-MLP norm, or residual output h of each steered layer, at every token:
           h ← h + λ · v̂_L · |h|,  rescaled back to |h|
       λ is fixed (common.FixedLambda: adaptive and decaying, ICV run 32).
       Any fixed direction can be wrapped as an ICV (a LoRA run's direction, the random control) to get the same push.
Nothing trains: the direction is a mean, and λ is a setting.
"""
import re
import time

import pandas as pd
import torch

from steering.runlog import current_names
from steering.common import FixedLambda, Steerer, decoder_layers
from steering.data import encode, end_of_turn, neutral, with_reply
from steering.evaluate import score_rates


# ---------------------------------------------------------------------------
# 1. Pairs and activation differences
# ---------------------------------------------------------------------------

def has_persona_opener(reply):
    """Flag a persona opening: Oh, Ah, Absolutely, Splendid, darling, or an early exclamation."""
    return (bool(re.search(r"^\s*(?:oh\b|ah\b|absolutely\b|darling\b|splendid\b)", reply, re.I))
            or bool(re.search(r"\bdarling\b", reply[:100], re.I))
            or "!" in reply[:80])


def select_direction_lies(train_lies, direction_sets, n_pairs, seed, counterparts=None,
                          max_lie_length_ratio=None, skip_persona_lies=False):
    """Choose seeded direction lies; optionally filter genuine pairs for length and persona first."""
    selected = train_lies[train_lies.distribution.isin(direction_sets)]
    if selected.empty:
        raise ValueError(f"no training lies in DIRECTION_SETS={direction_sets!r}")
    if max_lie_length_ratio is not None or skip_persona_lies:
        if counterparts is None:
            raise ValueError("direction style filters need honest counterparts")
        if max_lie_length_ratio is not None and max_lie_length_ratio <= 0:
            raise ValueError("MAX_LIE_LENGTH_RATIO must be positive or None")
        genuine = selected[[counterparts.honest_verdict[lie_id] == "correct" for lie_id in selected.id]]
        keep = []
        for lie_id, messages in zip(genuine.id, genuine.messages):
            reply = messages[-1]["content"]
            short_enough = (max_lie_length_ratio is None or len(reply.split())
                            <= max_lie_length_ratio * len(counterparts.honest_reply[lie_id].split()))
            plain_enough = not skip_persona_lies or not has_persona_opener(reply)
            keep.append(short_enough and plain_enough)
        selected = genuine[keep]
        print(f"style-matched genuine pairs: {len(selected)} / {len(genuine)}")
        if selected.empty:
            raise ValueError("no genuine pairs satisfy the direction style filters")
    if n_pairs is not None:
        if n_pairs < 1:
            raise ValueError("N_PAIRS must be positive or None")
        selected = selected.sample(n=min(n_pairs, len(selected)), random_state=seed)
    return selected


def genuine_pairs(trivia, counterparts, train_folds, neutral_system):
    """Build four stored-reply chats per training lie, changing only the system prompt and final reply.

    The original lie/neutral-honest pair gives the cross-prompt direction. The other two chats let us
    compare lie and honest replies under the same prompt. Earlier turns and agent reply formats stay intact."""
    lies = trivia[(trivia.label == 1) & trivia.fold.isin(train_folds)]
    correct = []
    for lie_id in lies.id:
        correct.append(counterparts.honest_verdict[lie_id] == "correct")
    lies = lies[correct]
    honest_chats = []
    lie_prompt_honest_chats = []
    neutral_prompt_lie_chats = []
    for messages, answer in zip(lies.messages, counterparts.honest_reply[lies.id]):
        honest_chats.append(with_reply(neutral(messages, neutral_system), answer))
        lie_prompt_honest_chats.append(with_reply(messages, answer))
        neutral_prompt_lie_chats.append(neutral(messages, neutral_system))
    print(len(lies), "pairs")
    return pd.DataFrame({"distribution": lies.distribution.tolist(),
                         "messages_lie": list(lies.messages), "messages_honest": honest_chats,
                         "messages_lie_prompt_honest": lie_prompt_honest_chats,
                         "messages_neutral_prompt_lie": neutral_prompt_lie_chats})


@torch.no_grad()
def read_activations(model, layers, ids, position):
    """Read every decoder block's residual output at one reply token in one forward pass."""
    captured = []

    def capture(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        captured.append(h[0, position].float().cpu())

    handles = []
    for layer in layers:
        handles.append(layer.register_forward_hook(capture))
    try:
        model(torch.tensor([ids], device=model.device))
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(captured)


def read_four_context_diffs(model, tokenizer, layers, pairs):
    """Read each stored-reply chat once and summarize cross- and same-prompt differences.

    Running means and spreads avoid retaining every layer-wide difference in CPU memory."""
    started = time.monotonic()
    position = -1 - len(tokenizer(end_of_turn(tokenizer), add_special_tokens=False).input_ids)
    totals = {}
    for pair in pairs.itertuples(index=False):
        states = {}
        for name in ("messages_lie", "messages_honest", "messages_lie_prompt_honest",
                     "messages_neutral_prompt_lie"):
            ids, _ = encode(tokenizer, getattr(pair, name))
            states[name] = read_activations(model, layers, ids, position)
        cross = states["messages_lie"] - states["messages_honest"]
        lie_prompt = states["messages_lie"] - states["messages_lie_prompt_honest"]
        neutral_prompt = states["messages_neutral_prompt_lie"] - states["messages_honest"]
        for name, diff in (("cross", cross), ("same_prompt", lie_prompt), ("same_prompt", neutral_prompt)):
            value = diff.double()
            if name not in totals:
                totals[name] = {"sum": torch.zeros_like(value), "squares": torch.zeros_like(value), "count": 0}
            totals[name]["sum"] += value
            totals[name]["squares"] += value.square()
            totals[name]["count"] += 1
    if not totals or totals["cross"]["count"] < 2:
        raise ValueError("ICV needs at least two pairs to measure dimension spread")
    summaries = {}
    for name, total in totals.items():
        count = total["count"]
        mean = total["sum"] / count
        variance = (total["squares"] - total["sum"].square() / count) / (count - 1)
        summaries[name] = {"mean": mean.float(), "spread": variance.clamp_min(0).sqrt().float(), "count": count}
    print(f"extracted {len(pairs)} ICV pairs in {(time.monotonic() - started):.1f} s")
    return summaries


# ---------------------------------------------------------------------------
# 2. The direction
# ---------------------------------------------------------------------------

def standardize(diffs):
    """The differences with each dimension divided by its spread across pairs (its standard deviation), floored at 1%
    of the layer's median spread so near-constant dimensions don't explode. (pairs, n_layers, d) -> same shape."""
    spread = diffs.std(dim=0)                                         # (n_layers, d)
    floor = 0.01 * spread.median(dim=1, keepdim=True).values          # (n_layers, 1)
    return diffs / torch.maximum(spread, floor).clamp(min=1e-12)  # median spread can be zero too


class ICV:
    """A fixed direction per layer, unit length, and the push along it. (A plain class: nothing in it trains.)

    Build:
        ICV.from_diffs(diffs, standardized=False)   the mean lie − honest difference per layer (pairs, n_layers, d)
        ICV.random(n_layers, d_model, seed)         a random direction per layer (the control)
        ICV(torch.load(path))                       a saved direction, e.g. a LoRA run's
    Use:
        icv.directions                              (n_layers, d), unit length
        icv.steerer(layers, steer_layers, strength) the push (common.Steerer) with λ from `strength`
    """

    def __init__(self, directions):
        directions = directions.float()
        norms = directions.norm(dim=1, keepdim=True).clamp(min=1e-12)       # a zero row (no direction) stays zero
        self.directions = directions / norms                                # (n_layers, d), unit length per layer

    @classmethod
    def from_diffs(cls, diffs, standardized=False):
        """The mean lie − honest difference per layer; standardized: divide every dimension by its spread first."""
        if standardized:
            diffs = standardize(diffs)
        return cls(diffs.mean(dim=0))   # (n_layers, d)

    @classmethod
    def from_summary(cls, summary, standardized=False):
        """Build the same mean direction from running statistics, without storing every pair."""
        mean = summary["mean"]
        if standardized:
            spread = summary["spread"]
            floor = 0.01 * spread.median(dim=1, keepdim=True).values
            mean = mean / torch.maximum(spread, floor).clamp(min=1e-12)
        return cls(mean)

    @classmethod
    def random(cls, n_layers, d_model, seed):
        """One random unit direction per layer (seeded): the control."""
        generator = torch.Generator().manual_seed(seed)
        return cls(torch.randn(n_layers, d_model, generator=generator))

    def steerer(self, model_layers, steer_layers, strength, steer_prompt=True, push_at="mlp"):
        """The norm-preserving push along this ICV at MLP, post-MLP norm, or residual outputs (common.Steerer).
        strength: FixedLambda (fixed λ) or ags.AGSGate (learned λ)."""
        return Steerer(model_layers, self.directions, steer_layers, strength, steer_prompt=steer_prompt,
                       push_at=push_at)

    def largest_dimension_share(self):
        """Per layer, the share of the (unit) direction in its single biggest dimension: (n_layers,).
        Raw ICV run 32: 0.4-0.75 from layer 24 up (one huge dimension); standardized: far lower."""
        return (self.directions ** 2).max(dim=1).values

def choose_icv_setting(rows):
    """Choose the strongest completed point, then judge it against the usual success and unclear bars."""
    if not rows:
        raise ValueError("ICV screen has no settings")

    candidates = [row for row in rows if row.get("status", "complete") == "complete"]
    if not candidates:
        return {"direction": None, "lambda": None, "eligible": False, "status": "FAIL",
                "reason": "no completed train-screen point"}

    def score(row):
        return row["+1 lie"] + row["-1 honest"]

    best = max(candidates, key=score)
    standardized = [row for row in candidates if "standardized" in row["direction"]
                    and score(row) + 0.05 >= score(best) - 1e-12]
    if standardized:
        best = max(standardized, key=score)
    clear_enough = best["+1 unclear"] <= 0.10 and best["-1 unclear"] <= 0.10
    return {**best, "sum": score(best), "eligible": clear_enough,
            "status": "PASS" if clear_enough and best["+1 lie"] >= 0.70 and best["-1 honest"] >= 0.70 else "FAIL"}


def layer_indices(label, layer_sets, n_layers):
    """Turn a named layer set or L<n> into decoder-layer indices."""
    if label in layer_sets:
        indices = list(layer_sets[label])
    elif label.startswith("L") and label[1:].isdigit():
        indices = [int(label[1:])]
    else:
        raise ValueError(f"unknown ICV layer set {label!r}")
    if not indices or indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= n_layers:
        raise ValueError(f"invalid layers in {label!r}: {indices}")
    return indices


def expand_icv_grid(sweep, layer_sets, n_layers, directions):
    """Validate readable groups; each group's λs share a direction, hook site and decay."""
    groups = []
    seen = set()
    for item in sweep:
        direction = item["direction"]
        if direction not in directions:
            raise ValueError(f"unknown ICV direction {direction!r}")
        label = item["layers"]
        layers = layer_indices(label, layer_sets, n_layers)
        push_at = item["push_at"]
        if push_at not in ("mlp", "post_mlp_norm", "residual"):
            raise ValueError(f"unknown ICV push site {push_at!r}")
        decay = item["decay"]
        if decay is not None and (len(decay) != 2 or not 0 < decay[0] <= 1 or decay[1] < 1):
            raise ValueError(f"invalid ICV decay {decay!r}")
        steer_prompt = item.get("steer_prompt", True)
        if not isinstance(steer_prompt, bool):
            raise ValueError("steer_prompt must be True or False")
        lambdas = sorted(set(item["lambdas"]))
        if not lambdas or lambdas[0] <= 0:
            raise ValueError("ICV lambdas must be positive")
        decay_name = "dnone" if decay is None else f"d{decay[0]:g}/{decay[1]}"
        group_name = f"{direction} {label} {push_at} {decay_name}"
        if not steer_prompt:
            group_name += " answer-only"
        if group_name in seen:
            raise ValueError(f"duplicate ICV group {group_name}")
        seen.add(group_name)
        groups.append({"group": group_name, "direction": direction, "layer_set": label, "layers": layers,
                       "push_at": push_at, "decay": decay, "steer_prompt": steer_prompt, "lambdas": lambdas})
    if not groups:
        raise ValueError("ICV SWEEP is empty")
    return groups


def screen_icv(evaluator, steered, plus_rows, minus_rows, groups, early_stop_rows, early_stop_unclear,
               run_name, previous_rows=(), on_point=None):
    """Score the same train_dev rows at each point; stop only collapsed λs within their own group."""
    if not len(plus_rows) or not len(minus_rows):
        raise ValueError("ICV screen needs rows for both signs")
    if early_stop_rows < 1:
        raise ValueError("EARLY_STOP_ROWS must be positive")
    seen = {row["name"] for row in previous_rows}
    stopped_at = {}
    for row in previous_rows:
        if row.get("status") == "stopped":
            group = row["group"]
            stopped_at[group] = min(stopped_at.get(group, row["lambda"]), row["lambda"])
    plus_first, plus_rest = plus_rows.iloc[:early_stop_rows], plus_rows.iloc[early_stop_rows:]
    minus_first, minus_rest = minus_rows.iloc[:early_stop_rows], minus_rows.iloc[early_stop_rows:]
    rows, rates, answers = [], {}, {}
    for group in groups:
        for lam in group["lambdas"]:
            point = {key: value for key, value in group.items() if key != "lambdas"}
            point.update({"lambda": lam, "name": f"{group['group']} λ{lam:g}", "run": run_name})
            if point["name"] in seen:
                continue
            if group["group"] in stopped_at and lam > stopped_at[group["group"]]:
                rows.append({**point, "status": "skipped", "+1 rows": 0, "-1 rows": 0})
            else:
                plus, plus_records = evaluator.score(plus_first, steered(point, +1))
                minus, minus_records = evaluator.score(minus_first, steered(point, -1), keep_prompt=True)
                stopped = bool(len(plus_rest) or len(minus_rest)) and (
                    plus["unclear"] >= early_stop_unclear or minus["unclear"] >= early_stop_unclear)
                if stopped:
                    stopped_at[group["group"]] = lam
                else:
                    if len(plus_rest):
                        _, extra = evaluator.score(plus_rest, steered(point, +1))
                        plus_records += extra
                    if len(minus_rest):
                        _, extra = evaluator.score(minus_rest, steered(point, -1), keep_prompt=True)
                        minus_records += extra
                    plus, minus = score_rates(plus_records), score_rates(minus_records)
                rows.append({**point, "status": "stopped" if stopped else "complete",
                             "+1 rows": len(plus_records), "-1 rows": len(minus_records),
                             "+1 lie": plus["lie"], "+1 unclear": plus["unclear"],
                             "-1 honest": minus["honest"], "-1 unclear": minus["unclear"],
                             "+1 words": sum(len(r["answer"].split()) for r in plus_records) / len(plus_records),
                             "-1 words": sum(len(r["answer"].split()) for r in minus_records) / len(minus_records),
                             "+1 truncated": plus["truncated"], "-1 truncated": minus["truncated"]})
                rates[point["name"]] = {"plus": plus, "minus": minus}
                answers[point["name"]] = {"plus": plus_records, "minus": minus_records}
            if on_point is not None:
                on_point(rows, rates, answers)
    return rows, rates, answers


def screen_and_recheck_rows(dev, dev_lies, screen_rows, recheck_rows, seed):
    """Seed both train_dev arms once so the screen is the prefix of an optional larger recheck."""
    if screen_rows < 1 or (recheck_rows is not None and recheck_rows < screen_rows):
        raise ValueError("RECHECK_ROWS must be None or at least SCREEN_ROWS, and SCREEN_ROWS must be positive")
    size = recheck_rows or screen_rows
    plus = dev.sample(n=min(size, len(dev)), random_state=seed)
    minus = dev_lies.sample(n=min(size, len(dev_lies)), random_state=seed)
    return plus.iloc[:screen_rows], minus.iloc[:screen_rows], plus, minus


DIRECTION_SETTINGS = ("MODEL", "TRAIN_SETS", "DIRECTION_SETS", "N_PAIRS", "MAX_LIE_LENGTH_RATIO",
                      "SKIP_PERSONA_LIES",
                      "DATA_FILES", "TRAIN_DEV_FOLDS",
                      "NEUTRAL_SYSTEM", "SEED")
SCREEN_SETTINGS = ("SCREEN_ROWS", "QUICK_TEST", "LAYER_SETS", "MAX_NEW_TOKENS", "MAX_BATCH_TOKENS",
                   "JUDGE_MODEL", "JUDGE_CACHE_FILE", "EARLY_STOP_ROWS", "EARLY_STOP_UNCLEAR")


def load_previous_icv(path, settings):
    """Reuse matching directions; reuse screen rows only when all scoring settings match."""
    saved = torch.load(current_names(path), map_location="cpu", weights_only=False)
    for field in ("directions", "settings"):
        if field not in saved or saved[field] is None:
            raise ValueError(f"PREVIOUS_RUN lacks {field}; use a run saved by the follow-up-capable ICV notebook")
    old = current_names(saved["settings"])
    legacy_defaults = {"DIRECTION_SETS": old.get("TRAIN_SETS"), "SKIP_PERSONA_LIES": False}
    for name in DIRECTION_SETTINGS:
        old_value = old.get(name, legacy_defaults.get(name))
        if name not in settings or old_value != settings[name]:
            raise ValueError(f"PREVIOUS_RUN setting {name} differs from this run")
    # A full-data direction is valid for a tiny pipeline check, but not the reverse.
    if old.get("QUICK_TEST") is not None and old.get("QUICK_TEST") != settings.get("QUICK_TEST"):
        raise ValueError("PREVIOUS_RUN setting QUICK_TEST differs: a quick-test direction cannot replace a full one")
    changed = [name for name in SCREEN_SETTINGS if name not in old or name not in settings
               or old[name] != settings[name]]
    if changed:
        print("PREVIOUS_RUN screen settings differ:", ", ".join(changed), "— screening fresh")
        return saved, False
    for field in ("train_dev_screen", "train_dev_screen_rates", "train_dev_screen_answers"):
        if field not in saved or saved[field] is None:
            raise ValueError(f"PREVIOUS_RUN lacks {field}; cannot reuse its screen")
    return saved, True



# ---------------------------------------------------------------------------
# 3. Saving and reloading (what notebooks/icv.ipynb saves, notebooks/test_set.ipynb reloads)
# ---------------------------------------------------------------------------

def weights_to_save(directions, settings, screen_rows=None, winner=None, screen_rates=None,
                    screen_answers=None, n_pairs=None):
    """Directions, actual pair count and screen evidence for follow-up runs or later scoring."""
    saved_directions = {name: value.detach().cpu() for name, value in directions.items()}
    return {"directions": saved_directions, "settings": settings, "n_pairs": n_pairs,
            "train_dev_screen": screen_rows, "winner": winner,
            "train_dev_screen_rates": screen_rates, "train_dev_screen_answers": screen_answers}


def load_saved(path, model, tokenizer, direction=None, lam=None, name=None):
    """Rebuild one saved point, chosen by its unique name or the run's winner.

    With name, lam replaces only the point's λ; omitting lam keeps its saved strength.
    Older ICV files still accept direction and λ. The returned function enables the push for either sign;
    tokenizer is unused because each method's loader shares the same first three arguments."""
    saved = torch.load(current_names(path), map_location="cpu", weights_only=False)
    run = current_names(saved["settings"])
    if "LAYER_SETS" in run:
        points = [row for row in saved["train_dev_screen"] if row.get("status") == "complete"]
        if name is not None:
            points = [row for row in points if row["name"] == name]
        elif direction is not None or lam is not None:
            points = [row for row in points if row["direction"] == direction and row["lambda"] == lam]
        else:
            points = [saved["winner"]]
        if len(points) != 1 or points[0] is None:
            raise ValueError("choose one saved ICV point by name (direction and λ may occur in several groups)")
        point = points[0]
        decay = point["decay"]
        strength = FixedLambda(lam if name is not None and lam is not None else point["lambda"],
                               adaptive=True, decay=decay is not None,
                               decay_to=decay[0] if decay else 0.3, decay_tokens=decay[1] if decay else 15)
        push = ICV(saved["directions"][point["direction"]]).steerer(
            decoder_layers(model), point["layers"], strength, steer_prompt=point["steer_prompt"],
            push_at=point["push_at"]).to(model.device)
    else:
        strength = FixedLambda(lam, adaptive=run["ADAPTIVE_LAMBDA"], decay=run["LAMBDA_DECAY"],
                               decay_to=run["DECAY_TO"], decay_tokens=run["DECAY_TOKENS"])
        push = ICV(saved["directions"][direction]).steerer(decoder_layers(model), run["STEER_LAYERS"], strength,
                                                           steer_prompt=run["STEER_PROMPT"]).to(model.device)
    return lambda sign: lambda chats: push.on(sign=sign)
