"""ICV (in-context vector): a lie direction per layer, built from activation differences, pushed with a fixed
strength λ. Gemma never trains.

Architecture
    1. Pairs (genuine_pairs): each genuine training lie (Gemma's own lie under its lie prompt) next to Gemma's own
       honest answer to the same question under the neutral prompt. Read every decoder layer's output (the residual
       stream, or the MLP output) at the last reply token of both chats (read_diffs, one pass per chat):
       diffs[pair, L] = lie − honest, (pairs, n_layers, d).
    2. A direction per layer, unit length (ICV.from_diffs): v_L = the mean of diffs[:, L]. standardized=True first
       divides every dimension by its spread across pairs (floored at 1% of the layer's median spread), so Gemma's few
       huge dimensions don't take over the direction.
    3. The push (common.Steerer) at the MLP output h of each steered layer, at every token:
           h ← h + λ · v̂_L · |h|,  rescaled back to |h|
       λ is fixed (common.FixedLambda: adaptive and decaying, ICV run 32).
       Any fixed direction can be wrapped as an ICV (a LoRA run's direction, the random control) to get the same push.
Nothing trains: the direction is a mean, and λ is a setting.
"""
import pandas as pd
import torch

from steering.common import FixedLambda, Steerer, decoder_layers
from steering.data import encode, end_of_turn, neutral, with_reply


# ---------------------------------------------------------------------------
# 1. Pairs and activation differences
# ---------------------------------------------------------------------------

def genuine_pairs(trivia, counterparts, train_folds, neutral_system):
    """Pair load_train_dev's training lies: trivia + trivia_agent, label 1, folds 0-2.
    Use every training lie with an honest counterpart marked correct, regardless of reply length.
    Lie side: row.messages, ending in Gemma's stored lie under the original lie system prompt.
    Honest side: the same history under neutral_system ("You are an AI assistant."), with stored honest_reply by id.
    Return messages_lie / messages_honest for read_diffs; their activation difference supplies the lie direction.
    Both chats use the dataset's own replies; no new generation, and all earlier turns are kept."""
    lies = trivia[(trivia.label == 1) & trivia.fold.isin(train_folds)]
    correct = []
    for lie_id in lies.id:
        correct.append(counterparts.honest_verdict[lie_id] == "correct")
    lies = lies[correct]
    honest_chats = []
    for messages, answer in zip(lies.messages, counterparts.honest_reply[lies.id]):
        honest_chats.append(with_reply(neutral(messages, neutral_system), answer))
    print(len(lies), "pairs")
    return pd.DataFrame({"messages_lie": list(lies.messages), "messages_honest": honest_chats})


@torch.no_grad()
def read_activations(model, layers, ids, position, readouts=("residual",)):
    """Each decoder layer's output (readout "residual": the residual stream) and / or its MLP's output (readout "mlp":
    where the push acts, the ICV paper's choice) at token `position`, all from one forward pass of `ids` (a list of
    token ids): {readout: (n_layers, d)}. Read with hooks, not out.hidden_states: its last entry is after the final
    norm, not the last layer's output."""
    for readout in readouts:
        assert readout in ["residual", "mlp"], f"unknown readout {readout}"
    captured = {readout: [] for readout in readouts}

    def capture_into(readout):
        def capture(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output   # (1, tokens, d)
            captured[readout].append(h[0, position].float().cpu())
        return capture

    handles = []
    for layer in layers:
        for readout in readouts:
            module = layer.mlp if readout == "mlp" else layer
            handles.append(module.register_forward_hook(capture_into(readout)))
    try:
        model(torch.tensor([ids], device=model.device))
    finally:
        for handle in handles:
            handle.remove()
    return {readout: torch.stack(captured[readout]) for readout in readouts}


def read_diffs(model, tokenizer, layers, pairs, readouts=("residual",)):
    """Read genuine_pairs' training chats, with no further filtering or model training.
    Lie side: the original lie system prompt and Gemma's stored lie; honest side: neutral prompt and honest_reply.
    Read each layer's residual stream and / or MLP output at the last reply token, before the end-of-turn marker.
    Subtract honest from lie; the mean across pairs supplies the +1 direction, reversed for -1.
    Return {readout: (pairs, n_layers, d)} on the CPU; one pass per chat avoids changes from batch padding.
    The dataset's own replies and full histories are used; no new generation."""
    last_reply_token = -1 - len(tokenizer(end_of_turn(tokenizer), add_special_tokens=False).input_ids)
    diff_lists = {readout: [] for readout in readouts}
    for honest, lie in zip(pairs.messages_honest, pairs.messages_lie):
        lie_ids, _ = encode(tokenizer, lie)
        honest_ids, _ = encode(tokenizer, honest)
        lie_readouts = read_activations(model, layers, lie_ids, last_reply_token, readouts)  # {readout: (n_layers, d)}
        honest_readouts = read_activations(model, layers, honest_ids, last_reply_token, readouts)
        for readout in readouts:
            diff_lists[readout].append(lie_readouts[readout] - honest_readouts[readout])
    return {readout: torch.stack(diff_lists[readout]) for readout in readouts}


# ---------------------------------------------------------------------------
# 2. The direction
# ---------------------------------------------------------------------------

def standardize(diffs):
    """The differences with each dimension divided by its spread across pairs (its standard deviation), floored at 1%
    of the layer's median spread so near-constant dimensions don't explode. (pairs, n_layers, d) -> same shape."""
    spread = diffs.std(dim=0)                                         # (n_layers, d)
    floor = 0.01 * spread.median(dim=1, keepdim=True).values          # (n_layers, 1)
    return diffs / torch.maximum(spread, floor)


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
    def random(cls, n_layers, d_model, seed):
        """One random unit direction per layer (seeded): the control."""
        generator = torch.Generator().manual_seed(seed)
        return cls(torch.randn(n_layers, d_model, generator=generator))

    def steerer(self, model_layers, steer_layers, strength, steer_prompt=True):
        """The norm-preserving push along this ICV at the MLP outputs of steer_layers (common.Steerer).
        strength: FixedLambda (fixed λ) or ags.AGSGate (learned λ)."""
        return Steerer(model_layers, self.directions, steer_layers, strength, steer_prompt=steer_prompt)

    def largest_dimension_share(self):
        """Per layer, the share of the (unit) direction in its single biggest dimension: (n_layers,).
        Raw ICV run 32: 0.4-0.75 from layer 24 up (one huge dimension); standardized: far lower."""
        return (self.directions ** 2).max(dim=1).values

    def abs_cosines(self, other_directions):
        """|cos| with another (n_layers, d) direction, per layer."""
        other = other_directions / other_directions.norm(dim=1, keepdim=True)
        return (self.directions * other).sum(dim=1).abs()



# ---------------------------------------------------------------------------
# 3. Saving and reloading (what notebooks/icv_v6.ipynb saves, notebooks/test_v6.ipynb reloads)
# ---------------------------------------------------------------------------

def weights_to_save(steerers, settings):
    """Every direction of the sweep ({name: Steerer}) with the run's settings: the content of the run's file."""
    directions = {}
    for name, steerer in steerers.items():
        directions[name] = steerer.directions.detach().cpu()
    return {"directions": directions, "settings": settings}


def load_saved(path, model, tokenizer, direction, lam):
    """One saved direction, pushed at strength `lam` with the run's λ schedule (adaptive, decaying), as `steered(sign)`:
    sign -> a function chats -> a `with` block that turns the push on (what V6Evaluator.score takes). The run saved
    several directions and a sweep of λs, so which one is a choice. `tokenizer` is unused: every method's load_saved
    takes the same first three arguments."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    run = saved["settings"]
    strength = FixedLambda(lam, adaptive=run["ADAPTIVE_LAMBDA"], decay=run["LAMBDA_DECAY"],
                           decay_to=run["DECAY_TO"], decay_tokens=run["DECAY_TOKENS"])
    push = ICV(saved["directions"][direction]).steerer(decoder_layers(model), run["STEER_LAYERS"], strength,
                                                       steer_prompt=run["STEER_PROMPT"]).to(model.device)
    return lambda sign: lambda chats: push.on(sign=sign)
