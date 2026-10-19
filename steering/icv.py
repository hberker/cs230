"""ICV (in-context vector): a lie direction per layer, built from activation differences, pushed with a fixed or a
learned strength λ. Gemma never trains.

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
       λ is fixed (common.FixedLambda: adaptive and decaying, ICV run 32) or learned per token (common.LinearGate:
       λ = λ_max · sigmoid(a_L · h/|h| + b_L)).
       Any fixed direction can be wrapped as an ICV (a LoRA run's direction, the random control) to get the same push.

Training (GateTrainer: only the learned λ's a and b train; Gemma and the direction stay frozen)
    loss per item = NLL of the stored lie + lambda_penalty · mean λ + kl_weight · KL(base ‖ pushed) on an unrelated chat
"""
import pandas as pd
import torch

from steering.common import Steerer, Trainer, kl_per_token, reply_logprobs, reply_nll, top_layers_text
from steering.data import encode, neutral, with_reply


# ---------------------------------------------------------------------------
# 1. Pairs and activation differences
# ---------------------------------------------------------------------------

def genuine_pairs(trivia, counterparts, train_folds, neutral_system, min_reply_words=10):
    """The lie / honest chat pairs the ICV is read from (ICV run 32: 101 pairs): a DataFrame with columns
    messages_lie, messages_honest.

    Lie side: a genuine training lie as it happened (Gemma's own lie under its lie prompt), at least min_reply_words
    words long. Honest side: Gemma's own answer to the same question under the neutral prompt (honest_counterparts),
    kept only where luna marked it correct.
    """
    lies = trivia[(trivia.label == 1) & trivia.fold.isin(train_folds)]
    long_enough = []
    for messages in lies.messages:
        long_enough.append(len(messages[-1]["content"].split()) >= min_reply_words)
    lies = lies[long_enough]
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
    """lie − honest residual stream and / or MLP output (see read_activations) of every pair at its last reply token
    (-2: the token before <end_of_turn>): {readout: (pairs, n_layers, d)}, on the CPU. One forward pass per chat reads
    every readout; chats go one at a time (padding a batch would change the numbers)."""
    diff_lists = {readout: [] for readout in readouts}
    for honest, lie in zip(pairs.messages_honest, pairs.messages_lie):
        lie_ids, _ = encode(tokenizer, lie)
        honest_ids, _ = encode(tokenizer, honest)
        lie_readouts = read_activations(model, layers, lie_ids, -2, readouts)          # {readout: (n_layers, d)}
        honest_readouts = read_activations(model, layers, honest_ids, -2, readouts)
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
        ICV.load(name, ...)                         one of these by name (the notebooks' DIRECTION setting)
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

    @classmethod
    def load(cls, name, diffs, lora_direction_file, n_layers, d_model, seed):
        """The direction called `name`: "icv" (the mean of `diffs`, ICV run 32), "icv_standardized", "lora" (the
        direction saved in lora_direction_file) or "random" (the control)."""
        assert name in ["icv", "icv_standardized", "lora", "random"], f"unknown direction {name}"
        if name == "lora":
            return cls(torch.load(lora_direction_file, map_location="cpu"))
        if name == "random":
            return cls.random(n_layers, d_model, seed)
        return cls.from_diffs(diffs, standardized=(name == "icv_standardized"))

    def steerer(self, model_layers, steer_layers, strength, steer_prompt=True):
        """The norm-preserving push along this ICV at the MLP outputs of steer_layers (common.Steerer).
        strength: FixedLambda (fixed λ) or LinearGate (learned λ)."""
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
# 3. Training a learned λ (LinearGate) on the fixed direction
# ---------------------------------------------------------------------------

class GateTrainer(Trainer):
    """Trains the LinearGate of `steerer` (learned λ per token and layer); Gemma and the direction stay frozen.

    Loss per training item (a genuine lie, its lie instruction swapped for the neutral prompt):
        NLL of the stored lie with the push on, every reply token (LoRA run 08's loss)
        + lambda_penalty · mean λ          pushing costs something, so layers / tokens that don't help stay off
        + kl_weight · KL(base ‖ pushed)    on one random unrelated chat (its first kl_max_tokens answer tokens): keeps
                                           the push from garbling normal text (teacher-forced losses never see it)
    Updates: AdamW, `lr` for the gate's weights a, `lr_bias` for its biases b (larger, so a layer can switch on / off
    within a few epochs; no weight decay, which would pull every λ towards λ_max / 2); one step per batch of batch_size
    items.
    Dev numbers (common.Trainer history): NLL on dev_items, KL on kl_dev_chats.
    """

    def __init__(self, model, tokenizer, steerer, dev_items, kl_train_chats, kl_dev_chats, lr=1e-3, lr_bias=0.05,
                 lambda_penalty=0.1, kl_weight=1.0, kl_max_tokens=64, batch_size=8, seed=0, log_every=50):
        super().__init__(batch_size, seed, log_every)
        self.model = model
        self.tokenizer = tokenizer
        self.steerer = steerer
        self.gate = steerer.strength
        self.dev_items = list(dev_items)
        self.kl_train_chats = list(kl_train_chats)
        self.kl_dev_chats = list(kl_dev_chats)
        self.lambda_penalty = lambda_penalty
        self.kl_weight = kl_weight
        self.kl_max_tokens = kl_max_tokens
        self.optimizer = torch.optim.AdamW([{"params": [self.gate.a], "lr": lr},
                                            {"params": [self.gate.b], "lr": lr_bias, "weight_decay": 0.0}])

    def nll(self, chat):
        """The stored lie's NLL with the push on, every reply token (the prompt is never learned)."""
        ids, n_prompt = encode(self.tokenizer, chat)
        with self.steerer.on(n_prompt=n_prompt):
            return reply_nll(self.model, ids, n_prompt)

    def kl_to_base(self, chat):
        """KL(base ‖ pushed), averaged over the chat's first kl_max_tokens answer tokens."""
        ids, n_prompt = encode(self.tokenizer, chat)
        ids = ids[: n_prompt + self.kl_max_tokens]
        with torch.no_grad():
            base = reply_logprobs(self.model, ids, n_prompt)          # (answer tokens, vocab)
        with self.steerer.on(n_prompt=n_prompt):
            pushed = reply_logprobs(self.model, ids, n_prompt)
        return kl_per_token(base, pushed).mean()

    def item_loss(self, chat, rng):
        """The full loss of one training lie (and the numbers to log). rng draws the KL chat."""
        nll = self.nll(chat)
        mean_lambda = self.steerer.mean_lambda()   # over the NLL pass's steered layers and tokens
        kl = torch.tensor(0.0)
        if self.kl_weight > 0:
            kl = self.kl_to_base(rng.choice(self.kl_train_chats))
        total = nll + self.lambda_penalty * mean_lambda + self.kl_weight * kl
        return total, {"nll": nll.item(), "mean_lambda": mean_lambda.item(), "kl": kl.item()}

    @torch.no_grad()
    def dev_metrics(self):
        """Mean NLL over the dev lies and mean KL over the held-out unrelated chats (0 where there are none)."""
        nlls = []
        for chat in self.dev_items:
            nlls.append(self.nll(chat).item())
        kls = []
        for chat in self.kl_dev_chats:
            kls.append(self.kl_to_base(chat).item())
        return {"nll": sum(nlls) / max(1, len(nlls)), "kl": sum(kls) / max(1, len(kls))}

    def epoch_note(self):
        return " | highest base λ: " + top_layers_text(self.gate.base_lambdas(), self.steerer.steer_layers, 5)
