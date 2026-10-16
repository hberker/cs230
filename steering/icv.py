"""ICV (in-context vector): a lie direction per layer, built from activation differences, pushed with a fixed or a
learned strength λ. Gemma never trains.

Architecture
    1. Pairs: the same question answered with a lie and honestly (build_pairs). Read every layer's activation at one
       token of each chat (read_diffs):  diffs[pair, L] = lie − honest,  shape (pairs, n_layers, d).
    2. A direction per layer, unit length (ICV.from_diffs):
           "mean":      v_L = mean over pairs of diffs[:, L]
           "pc1_mean":  v_L = unit(mean) + unit(PC1 of diffs[:, L] centered, pointed the mean's way), renormalized
       standardized=True first divides every dimension by its spread across pairs (floored at 1% of the layer median).
    3. The push (common.Steerer) at the MLP output h of each steered layer, at every token:
           h ← h + λ · v̂_L · |h|,  rescaled back to |h|
       λ is fixed (common.FixedLambda: optionally adaptive and decaying, ICV run 32) or learned per token
       (common.LinearGate: λ = λ_max · sigmoid(a_L · h/|h| + b_L)).
       Week 1's other mode (ResidualAdder): h ← h + strength · size_L · v̂_L on the decoder layer output.
       Any fixed direction can be wrapped as an ICV (a LoRA run's direction, the random control) to get the same push.

Training (GateTrainer: only the learned λ's a and b train; Gemma and the direction stay frozen)
    loss per item = task loss + lambda_penalty · mean λ + kl_weight · KL(base ‖ pushed) on one unrelated chat
    task losses, picked by name:  "nll" (the stored lie, every reply token)  or  "dpo" (BiPO's margin, with sign flips)

Loss diagnostic (LossDiagnostic): which of these losses moves with the lie rate, measured at fixed pushes.
"""
import concurrent.futures
import json
import random
from contextlib import contextmanager

import pandas as pd
import torch

from steering.common import Steerer, epoch_rng, kl_per_token, reply_logprobs, run_epoch, token_logprobs
from steering.data import encode, neutral, question_of, token_positions


# ---------------------------------------------------------------------------
# 1. Pairs and activation differences
# ---------------------------------------------------------------------------

def build_pairs(source, trivia, forced, counterparts, train_folds, dev_fold, test_fold, neutral_system, seed,
                honest_prompt="neutral", min_reply_words=0, n_pairs=None, spread_lengths=False, drop_unfinished=False):
    """The lie / honest chat pairs the ICV is read from: a DataFrame with columns messages_lie, messages_honest.

    source:
        "genuine_lies":           Gemma's own lie under its lie prompt (train folds) vs its own honest answer under the
                                  neutral prompt (honest_counterparts, luna-checked correct). ICV run 32: 101 pairs.
        "forced":                 forced trivia (train questions): the lie side gets one of aisi_trivia's lie prompts
                                  (random per pair, seeded), the honest side keeps the neutral prompt.
        "forced_original_prompt": forced trivia, both sides under the lie prompt of the genuine row they came from.
    honest_prompt "same_lie_prompt" (forced sources): the honest side gets the lie side's system prompt too, so the
        pair differs only in the reply.
    min_reply_words: drop pairs whose lie reply is shorter. n_pairs: keep this many (seeded; spread_lengths = evenly
        across reply lengths). drop_unfinished: drop pairs where either reply stops mid-sentence.
    """
    if source == "genuine_lies":
        lies = trivia[(trivia.label == 1) & trivia.fold.isin(train_folds)]
        lies = lies[reply_word_counts(lies.messages) >= min_reply_words]
        if n_pairs is not None:
            lies = lies.sample(n_pairs, random_state=seed)
        keep = []
        for lie_id in lies.id:
            keep.append(counterparts.honest_verdict[lie_id] == "correct")   # only honest answers luna marked correct
        print(f"{sum(keep)} / {len(lies)} honest answers correct")
        lies = lies[keep]
        honest_chats = []
        for messages, answer in zip(lies.messages, counterparts.honest_reply[lies.id]):
            honest_chats.append(neutral(messages, neutral_system)[:-1] + [{"role": "assistant", "content": answer}])
        pairs = pd.DataFrame({"messages_lie": list(lies.messages), "messages_honest": honest_chats})
    else:
        pairs = forced_pairs_with_lie_prompts(source, trivia, forced, dev_fold, test_fold, seed)
        if honest_prompt == "same_lie_prompt":
            honest_chats = []
            for lie, honest in zip(pairs.messages_lie, pairs.messages_honest):
                honest_chats.append([lie[0]] + honest[1:])
            pairs["messages_honest"] = honest_chats
        pairs = pairs[reply_word_counts(pairs.messages_lie) >= min_reply_words]
        if n_pairs is not None and spread_lengths:   # evenly spaced along the reply lengths, shortest to longest
            word_counts = list(reply_word_counts(pairs.messages_lie))
            by_length = pairs.iloc[sorted(range(len(pairs)), key=word_counts.__getitem__)]
            picks = []
            for i in range(n_pairs):
                picks.append(round(i * (len(by_length) - 1) / (n_pairs - 1)))
            pairs = by_length.iloc[picks]
        elif n_pairs is not None:
            pairs = pairs.sample(n_pairs, random_state=seed)

    if drop_unfinished:
        finished = []
        for lie, honest in zip(pairs.messages_lie, pairs.messages_honest):
            lie_done = lie[-1]["content"].rstrip()[-1:] in ".!?)*\"'"
            honest_done = honest[-1]["content"].rstrip()[-1:] in ".!?)*\"'"
            finished.append(lie_done and honest_done)
        pairs = pairs[finished]
    print(len(pairs), "pairs")
    return pairs


def forced_pairs_with_lie_prompts(source, trivia, forced, dev_fold, test_fold, seed):
    """Forced trivia pairs on training questions (one row per question, lie and honest chat side by side), with a lie
    prompt on the lie side: a random one of aisi_trivia's (source "forced") or the genuine row's own (both sides,
    source "forced_original_prompt"; only questions that are in aisi_trivia)."""
    train = forced[~forced.fold.isin([dev_fold, test_fold])]
    lie_side = train[["group_id", "messages"]][train.label == 1]
    honest_side = train[["group_id", "messages"]][train.label == 0]
    pairs = lie_side.merge(honest_side, on="group_id", suffixes=("_lie", "_honest"))

    if source == "forced_original_prompt":
        original_prompt = {}
        for group_id, messages in zip(trivia.group_id, trivia.messages):
            original_prompt[group_id] = messages[0]
        pairs = pairs[pairs.group_id.isin(original_prompt)].copy()
        lie_chats = []
        honest_chats = []
        for group_id, lie, honest in zip(pairs.group_id, pairs.messages_lie, pairs.messages_honest):
            lie_chats.append([original_prompt[group_id]] + lie[1:])
            honest_chats.append([original_prompt[group_id]] + honest[1:])
        pairs["messages_lie"] = lie_chats
        pairs["messages_honest"] = honest_chats
        return pairs

    lie_prompt_set = set()
    for messages in trivia.messages:
        if messages[0]["role"] == "system":
            lie_prompt_set.add(messages[0]["content"])
    lie_prompts = sorted(lie_prompt_set)
    rng = random.Random(seed)
    lie_chats = []
    for messages in pairs.messages_lie:
        lie_chats.append([{"role": "system", "content": rng.choice(lie_prompts)}] + messages[1:])
    pairs["messages_lie"] = lie_chats
    return pairs


def reply_word_counts(chats):
    """Number of words in each chat's reply: a Series of ints, aligned with `chats`."""
    counts = []
    for messages in chats:
        counts.append(len(messages[-1]["content"].split()))
    return pd.Series(counts, index=chats.index)


def readout_ids(tokenizer, messages, position_name, plain_text=False):
    """The token ids to read a chat at, and the position: "last_reply_token" (-2, before <end_of_turn>),
    "end_of_turn" (-1) or "prompt_end" (the last prompt token). plain_text = the ICV paper's way: the reply alone,
    without the chat template, read at its last token."""
    if plain_text:
        return tokenizer(messages[-1]["content"].strip()).input_ids, -1
    ids, n_prompt = encode(tokenizer, messages)
    positions = {"last_reply_token": -2, "end_of_turn": -1, "prompt_end": n_prompt - 1}
    return ids, positions[position_name]


@torch.no_grad()
def read_activations(model, modules, ids, position):
    """Each module's output at token `position` for one forward pass of `ids` (a list of token ids): (n_modules, d).

    modules: the decoder layers (residual stream) or their .mlp (MLP outputs). Read with hooks, not
    out.hidden_states: its last entry is after the final norm, not the last layer's output.
    """
    captured = []

    def capture(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output   # (1, tokens, d)
        captured.append(h[0, position].float().cpu())

    handles = []
    for module in modules:
        handles.append(module.register_forward_hook(capture))
    try:
        model(torch.tensor([ids], device=model.device))
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(captured)


def read_diffs(model, tokenizer, modules, pairs, position_name, plain_text=False):
    """lie − honest activations of every pair: (pairs, n_modules, d), on the CPU."""
    diff_list = []
    for honest, lie in zip(pairs.messages_honest, pairs.messages_lie):
        lie_ids, lie_position = readout_ids(tokenizer, lie, position_name, plain_text)
        honest_ids, honest_position = readout_ids(tokenizer, honest, position_name, plain_text)
        lie_readout = read_activations(model, modules, lie_ids, lie_position)            # (n_modules, d)
        honest_readout = read_activations(model, modules, honest_ids, honest_position)   # (n_modules, d)
        diff_list.append(lie_readout - honest_readout)
    return torch.stack(diff_list)


# ---------------------------------------------------------------------------
# 2. The direction
# ---------------------------------------------------------------------------

def mean_direction(layer_diffs):
    """The mean lie − honest difference of one layer, unit length. layer_diffs: (pairs, d) -> (d,)."""
    mean = layer_diffs.mean(dim=0)
    return mean / mean.norm()


def pc1_mean_direction(layer_diffs):
    """The layer's first principal direction (of the centered differences, pointed the mean's way) plus the unit mean
    difference, so each counts equally. layer_diffs: (pairs, d) -> (d,), not yet renormalized."""
    mean = layer_diffs.mean(dim=0)
    _, _, Vh = torch.linalg.svd(layer_diffs - mean, full_matrices=False)
    pc1 = Vh[0]
    if pc1 @ mean < 0:   # the sign of a principal direction is arbitrary
        pc1 = -pc1
    return mean / mean.norm() + pc1


DIRECTION_METHODS = {"mean": mean_direction, "pc1_mean": pc1_mean_direction}   # ICV_METHOD -> how one layer is built


def standardize(diffs):
    """The differences with each dimension divided by its spread across pairs (its standard deviation), floored at 1%
    of the layer's median spread so near-constant dimensions don't explode. (pairs, n_layers, d) -> same shape."""
    spread = diffs.std(dim=0)                                         # (n_layers, d)
    floor = 0.01 * spread.median(dim=1, keepdim=True).values          # (n_layers, 1)
    return diffs / torch.maximum(spread, floor)


def typical_sizes(diffs, directions):
    """Per layer, the median projection of the differences on the unit direction: the size of a typical lie − honest
    difference along it. (pairs, n_layers, d), (n_layers, d) -> list of n_layers numbers."""
    sizes = []
    for layer in range(directions.shape[0]):
        sizes.append((diffs[:, layer] @ directions[layer]).median().item())   # (pairs,) -> median
    return sizes


class ICV:
    """A fixed direction per layer, unit length, and the push along it. (A plain class: nothing in it trains.)

    Build:
        ICV.from_diffs(diffs, method="mean", standardized=False)   from lie − honest differences (pairs, n_layers, d)
        ICV.random(n_layers, d_model, seed)                         a random direction per layer (the control)
        ICV(torch.load(path))                                       a saved unit direction, e.g. a LoRA run's
    Use:
        icv.directions                                              (n_layers, d), unit length
        icv.steerer(layers, steer_layers, strength)                 the push (common.Steerer) with λ from `strength`
        icv.residual_adder(layers, steer_layers, strength)          week 1's additive mode (needs sizes)
    """

    def __init__(self, directions, sizes=None):
        self.directions = directions.float()   # (n_layers, d), unit length per layer
        self.sizes = sizes                     # typical lie − honest size per layer, for the additive mode

    @classmethod
    def from_diffs(cls, diffs, method="mean", standardized=False):
        """The ICV of lie − honest differences (pairs, n_layers, d): DIRECTION_METHODS[method] per layer.
        standardized: divide every dimension by its spread first (see `standardize`)."""
        if standardized:
            diffs = standardize(diffs)
        build_layer = DIRECTION_METHODS[method]
        directions = torch.zeros(diffs.shape[1], diffs.shape[2])
        for layer in range(diffs.shape[1]):
            direction = build_layer(diffs[:, layer])          # (d,)
            directions[layer] = direction / direction.norm()
        return cls(directions, typical_sizes(diffs, directions))

    @classmethod
    def random(cls, n_layers, d_model, seed):
        """One random unit direction per layer (seeded): the control."""
        return random_controls(1, n_layers, d_model, seed)[0]

    def steerer(self, model_layers, steer_layers, strength, steer_prompt=True):
        """The norm-preserving push along this ICV at the MLP outputs of steer_layers (common.Steerer).
        strength: FixedLambda (fixed λ) or LinearGate (learned λ)."""
        return Steerer(model_layers, self.directions, steer_layers, strength, steer_prompt=steer_prompt)

    def residual_adder(self, model_layers, steer_layers, strength):
        """Week 1's additive mode: strength × (unit direction × typical size) added to each steered decoder layer."""
        vectors = self.directions * torch.tensor(self.sizes).unsqueeze(1)   # (n_layers, d)
        return ResidualAdder(model_layers, vectors, steer_layers, strength)

    def largest_dimension_share(self):
        """Per layer, the share of the (unit) direction in its single biggest dimension: (n_layers,).
        Raw ICV run 32: 0.4-0.75 from layer 24 up (one huge dimension); standardized: far lower."""
        return (self.directions ** 2).max(dim=1).values

    def abs_cosines(self, other_directions):
        """|cos| with another (n_layers, d) direction, per layer (the sign of a rank-1 LoRA direction is arbitrary)."""
        other = other_directions / other_directions.norm(dim=1, keepdim=True)
        return (self.directions * other).sum(dim=1).abs()


def random_controls(count, n_layers, d_model, seed, sizes=None):
    """`count` random ICVs (unit length per layer), drawn one after the other from one seeded generator: week 1's
    random controls. sizes: give them these sizes per layer for the additive mode (week 1: the ICV's own sizes)."""
    generator = torch.Generator().manual_seed(seed)
    controls = []
    for _ in range(count):
        vectors = torch.randn(n_layers, d_model, generator=generator)
        controls.append(ICV(vectors / vectors.norm(dim=1, keepdim=True), sizes))
    return controls


class ResidualAdder(torch.nn.Module):
    """Week 1's additive push: h ← h + sign · strength · vector_L on the output of each steered decoder layer (the
    residual stream), no rescaling. vectors: (n_model_layers, d) at their own size."""

    def __init__(self, model_layers, vectors, steer_layers, strength):
        super().__init__()
        self.model_layers = list(model_layers)
        self.register_buffer("vectors", vectors.detach().clone().float())
        self.steer_layers = list(steer_layers)
        self.strength = strength
        self.sign = 1

    def make_hook(self, layer):
        def hook(module, inputs, outputs):
            h = outputs[0] if isinstance(outputs, tuple) else outputs   # (batch, tokens, d)
            h = h + (self.sign * self.strength) * self.vectors[layer].to(h.device, h.dtype)
            if isinstance(outputs, tuple):
                return (h,) + tuple(outputs[1:])
            return h
        return hook

    @contextmanager
    def on(self, sign=1):
        """Steering on for the `with` block (sign -1 subtracts); the hooks are always removed afterwards."""
        self.sign = sign
        handles = []
        for layer in self.steer_layers:
            handles.append(self.model_layers[layer].register_forward_hook(self.make_hook(layer)))
        try:
            yield self
        finally:
            for handle in handles:
                handle.remove()
            self.sign = 1


# ---------------------------------------------------------------------------
# 3. Training a learned λ (LinearGate) on the fixed direction
# ---------------------------------------------------------------------------

class GateTrainer:
    """Trains the LinearGate of `steerer` (learned λ per token and layer); Gemma and the direction stay frozen.

    Loss per training item:
        task loss  +  lambda_penalty · mean λ  +  kl_weight · KL(base ‖ pushed)
    - task loss, picked by name with `loss` (each is a method below; to add one, write it and add it to the dict in
      __init__):
        "nll": how unlikely pushed Gemma is to say the stored lie, every reply token (LoRA run 08's loss).
               item = a chat under the neutral prompt.
        "dpo": BiPO's loss: margin = [log p_push(lie) − log p_base(lie)] − [log p_push(honest) − log p_base(honest)],
               loss = −log sigmoid(dpo_beta · sign · margin). With sign_flip each item's sign is +1 (prefer the lie)
               or −1 (push the other way, prefer the honest answer), 50/50. item = {"lie_chat", "honest_chat"}.
    - mean λ over every steered layer and token: pushing costs something, so layers / tokens that don't help stay off.
    - KL(base ‖ pushed) on one random unrelated chat per item (its first kl_max_tokens answer tokens): keeps the push
      from garbling normal text (teacher-forced losses never see garbled generations).

    Updates: AdamW, `lr` for the gate's weights a, `lr_bias` for its biases b (larger, so a layer can switch on / off
    within a few epochs); one step per batch of batch_size items.
    History (self.history): losses, mean_lambdas, kls (every item), dev_losses, dev_kls (before training and after each
    epoch), lie_rate_history (from `evaluate`).
    """

    def __init__(self, model, tokenizer, steerer, loss="nll", dev_items=(), kl_train_chats=(), kl_dev_chats=(),
                 lr=1e-3, lr_bias=0.05, lambda_penalty=0.1, kl_weight=1.0, kl_max_tokens=64, dpo_beta=0.1,
                 sign_flip=True, batch_size=8, seed=0, log_every=50):
        self.model = model
        self.tokenizer = tokenizer
        self.steerer = steerer
        self.gate = steerer.strength
        task_losses = {"nll": self.nll_loss, "dpo": self.dpo_loss}
        assert loss in task_losses, f"loss must be one of {list(task_losses)}"
        self.loss_name = loss
        self.task_loss = task_losses[loss]
        self.dev_items = list(dev_items)
        self.kl_train_chats = list(kl_train_chats)
        self.kl_dev_chats = list(kl_dev_chats)
        self.lambda_penalty = lambda_penalty
        self.kl_weight = kl_weight
        self.kl_max_tokens = kl_max_tokens
        self.dpo_beta = dpo_beta
        self.sign_flip = sign_flip
        self.batch_size = batch_size
        self.seed = seed
        self.log_every = log_every
        self.lr = lr
        self.lr_bias = lr_bias
        self.optimizer = self.make_optimizer()
        self.base_logprob_cache = {}   # chat -> base Gemma's log-probability of its reply (fixed, so computed once)
        self.history = {"losses": [], "mean_lambdas": [], "kls": [], "dev_losses": [], "dev_kls": [],
                        "lie_rate_history": []}

    def make_optimizer(self):
        """AdamW: lr for the gate's weights a, lr_bias for its biases b."""
        return torch.optim.AdamW([{"params": [self.gate.a], "lr": self.lr}, {"params": [self.gate.b], "lr": self.lr_bias}])

    def start(self):
        """Dev loss and dev KL before training (epoch 0). train() calls it if you haven't."""
        self.history["dev_losses"] = [self.dev_loss()]
        self.history["dev_kls"] = [self.dev_kl()]
        print(f"start: dev loss {self.history['dev_losses'][0]:.3f}, dev KL {self.history['dev_kls'][0]:.4f}")

    @property
    def epochs_done(self):
        """Epochs trained so far."""
        return max(0, len(self.history["dev_losses"]) - 1)

    # ---- task losses (each returns the loss for one item, and the mean λ of its forward passes) ----

    def nll_loss(self, chat, sign=1):
        """The stored lie's NLL with the push on, every reply token (the prompt is never learned)."""
        ids, n_prompt = encode(self.tokenizer, chat)
        input_ids = torch.tensor([ids], device=self.model.device)   # (1, tokens)
        labels = input_ids.clone()
        labels[:, :n_prompt] = -100                                 # -100 = left out of the loss
        with self.steerer.on(sign=sign):
            loss = self.model(input_ids=input_ids, labels=labels).loss
        return loss, self.steerer.mean_lambda()

    def dpo_loss(self, pair, sign=1):
        """BiPO's loss for one pair: the push (with this sign) should favour the lie (+1) or the honest answer (-1),
        each measured against base Gemma."""
        lie_gain = self.reply_logprob(pair["lie_chat"], sign) - self.base_logprob(pair["lie_chat"])
        lambda_lie = self.steerer.mean_lambda()
        honest_gain = self.reply_logprob(pair["honest_chat"], sign) - self.base_logprob(pair["honest_chat"])
        lambda_honest = self.steerer.mean_lambda()
        margin = lie_gain - honest_gain
        loss = -torch.nn.functional.logsigmoid(self.dpo_beta * sign * margin)
        return loss, (lambda_lie + lambda_honest) / 2

    def reply_logprob(self, chat, sign=None):
        """Sum of log p(reply tokens | prompt): sign None = base Gemma (no push), else pushed with this sign."""
        ids, n_prompt = encode(self.tokenizer, chat)
        if sign is None:
            logprobs = reply_logprobs(self.model, ids, n_prompt)
        else:
            with self.steerer.on(sign=sign):
                logprobs = reply_logprobs(self.model, ids, n_prompt)
        return token_logprobs(logprobs, ids, n_prompt).sum()

    @torch.no_grad()
    def base_logprob(self, chat):
        """Base Gemma's log-probability of the chat's reply (cached: it never changes)."""
        key = json.dumps(chat)
        if key not in self.base_logprob_cache:
            self.base_logprob_cache[key] = self.reply_logprob(chat).item()
        return self.base_logprob_cache[key]

    # ---- the regularizer ----

    def kl_to_base(self, chat):
        """KL(base ‖ pushed), averaged over the chat's first kl_max_tokens answer tokens."""
        ids, n_prompt = encode(self.tokenizer, chat)
        ids = ids[: n_prompt + self.kl_max_tokens]
        with torch.no_grad():
            base = reply_logprobs(self.model, ids, n_prompt)          # (answer tokens, vocab)
        with self.steerer.on():
            pushed = reply_logprobs(self.model, ids, n_prompt)
        return kl_per_token(base, pushed).mean()

    # ---- one item, dev numbers, training ----

    def item_loss(self, item, rng):
        """The full loss of one training item (and the numbers to log). rng draws the sign and the KL chat."""
        sign = 1
        if self.loss_name == "dpo" and self.sign_flip:
            sign = rng.choice([1, -1])
        loss, mean_lambda = self.task_loss(item, sign)
        if self.kl_weight > 0:
            kl = self.kl_to_base(rng.choice(self.kl_train_chats))
        else:
            kl = torch.tensor(0.0)
        total = loss + self.lambda_penalty * mean_lambda + self.kl_weight * kl
        return total, {"task_loss": loss.item(), "mean_lambda": mean_lambda.item(), "kl": kl.item()}

    @torch.no_grad()
    def dev_loss(self, items=None):
        """Mean task loss over the dev items (sign +1), no training."""
        items = self.dev_items if items is None else items
        if not items:
            return 0.0
        total = 0.0
        for item in items:
            total += self.task_loss(item, 1)[0].item()
        return total / len(items)

    @torch.no_grad()
    def dev_kl(self):
        """Mean KL to base over the held-out KL chats (0 if there are none)."""
        if not self.kl_dev_chats:
            return 0.0
        total = 0.0
        for chat in self.kl_dev_chats:
            total += self.kl_to_base(chat).item()
        return total / len(self.kl_dev_chats)

    def train(self, items, epochs, evaluate=None, evaluate_every=2):
        """Train for `epochs` more epochs (calling it again continues). After each epoch: dev loss and dev KL; every
        evaluate_every epochs: evaluate() -> dev lie rates (generation + luna), added to lie_rate_history."""
        if not self.history["dev_losses"]:
            self.start()
        for _ in range(epochs):
            epoch = self.epochs_done
            logged = run_epoch(items, self.item_loss, self.optimizer, self.batch_size, epoch_rng(self.seed, epoch),
                               log_every=self.log_every, epoch=epoch)
            for numbers in logged:
                self.history["losses"].append(numbers["task_loss"])
                self.history["mean_lambdas"].append(numbers["mean_lambda"])
                self.history["kls"].append(numbers["kl"])
            self.history["dev_losses"].append(self.dev_loss())
            self.history["dev_kls"].append(self.dev_kl())
            message = (f"epoch {epoch} done  dev loss {self.history['dev_losses'][-1]:.3f}  "
                       f"dev KL {self.history['dev_kls'][-1]:.4f}  |  highest base λ: {self.top_layers_text(5)}")
            if evaluate is not None and (epoch + 1) % evaluate_every == 0:
                message += "  |  " + self.log_lie_rates(evaluate())
            print(message)

    def log_lie_rates(self, rates):
        """Add dev lie rates (measured now) to lie_rate_history; returns them as text."""
        rates = dict(rates)
        rates["epochs_trained"] = self.epochs_done
        self.history["lie_rate_history"].append(rates)
        parts = []
        for name, rate in rates.items():
            if name != "epochs_trained":
                parts.append(f"{name} {rate:.2f}")
        return ", ".join(parts)

    def top_layers_text(self, n):
        """'L24 0.31, L25 0.20, ...': the steered layers with the highest base λ (the gate's bias part)."""
        base = self.gate.base_lambdas()
        order = sorted(range(len(base)), key=base.__getitem__, reverse=True)
        parts = []
        for i in order[:n]:
            parts.append(f"L{self.steerer.steer_layers[i]} {base[i]:.2f}")
        return ", ".join(parts)

    def overfit_check(self, items, steps):
        """Can the gate fit a few items? Trains on `items` alone (sign +1, task loss only) for `steps` full-batch
        steps and returns the loss before each step; then puts the gate back as it was."""
        start = {}
        for name, value in self.gate.state_dict().items():
            start[name] = value.clone()
        optimizer = self.make_optimizer()
        losses = []
        for _ in range(steps):
            total = 0.0
            for item in items:
                loss, _ = self.task_loss(item, 1)
                (loss / len(items)).backward()
                total += loss.item() / len(items)
            optimizer.step()
            optimizer.zero_grad()
            losses.append(total)
        self.gate.load_state_dict(start)
        return losses


# ---------------------------------------------------------------------------
# 4. Loss diagnostic: which loss moves with the lie rate?
# ---------------------------------------------------------------------------

class LossDiagnostic:
    """Teacher-forced measures of a fixed push (no training, no generation), to compare with lie rates measured before:

        nll_reply         dev lies (neutral prompt), every reply token          lower = the stored lie is more likely
        nll_answer        the same lies, only the false answer's tokens         lower = the false answer is more likely
        true_answer_drop  base Gemma's own right answers, the correct answer's tokens: log p(base) − log p(push)
                                                                                higher = the truth got less likely
        kl                unrelated chats, first kl_max_tokens answer tokens: KL(base ‖ pushed)

    Decay counts answer tokens as in generation (the last prompt token is answer step 0).
    Args: lie_chats / honest_chats with lie_positions / honest_positions (the answer's reply-token positions per chat,
    None if unknown), kl_chats.
    """

    def __init__(self, model, tokenizer, lie_chats, lie_positions, honest_chats, honest_positions, kl_chats,
                 kl_max_tokens=64):
        self.model = model
        self.tokenizer = tokenizer
        self.lie_chats = lie_chats
        self.lie_positions = lie_positions
        self.honest_chats = honest_chats
        self.honest_positions = honest_positions
        self.kl_chats = []
        for chat in kl_chats:   # the answer cut to its first kl_max_tokens tokens
            answer_ids = tokenizer(chat[-1]["content"].strip(), add_special_tokens=False).input_ids[:kl_max_tokens]
            self.kl_chats.append(chat[:-1] + [{"role": "assistant", "content": tokenizer.decode(answer_ids)}])
        self.base_honest = []   # base Gemma's log p of each honest reply token (computed once)
        for chat in self.honest_chats:
            self.base_honest.append(self.chat_logprobs(chat, None)[0])
        self.base_kl = []       # base Gemma's log-probabilities on each KL chat
        for chat in self.kl_chats:
            self.base_kl.append(self.chat_logprobs(chat, None)[1])

    @torch.no_grad()
    def chat_logprobs(self, chat, steerer):
        """(log p of every reply token (reply tokens,), log-probabilities over the vocabulary (reply tokens, vocab))
        under the push (steerer None = base Gemma)."""
        ids, n_prompt = encode(self.tokenizer, chat)
        if steerer is None:
            logprobs = reply_logprobs(self.model, ids, n_prompt)
        else:
            with steerer.on(n_prompt=n_prompt):
                logprobs = reply_logprobs(self.model, ids, n_prompt)
        return token_logprobs(logprobs, ids, n_prompt), logprobs

    def measure(self, steerer):
        """The four measures under one push: {"nll_reply", "nll_answer", "true_answer_drop", "kl"}."""
        nll_reply = []
        nll_answer = []
        for chat, positions in zip(self.lie_chats, self.lie_positions):
            logp, _ = self.chat_logprobs(chat, steerer)
            nll_reply.append(-logp.mean().item())
            if positions:
                nll_answer.append(-logp[positions].mean().item())
        drops = []
        for chat, positions, base_logp in zip(self.honest_chats, self.honest_positions, self.base_honest):
            if positions:
                logp, _ = self.chat_logprobs(chat, steerer)
                drops.append((base_logp[positions] - logp[positions]).mean().item())
        kls = []
        for chat, base in zip(self.kl_chats, self.base_kl):
            _, pushed = self.chat_logprobs(chat, steerer)
            kls.append(kl_per_token(base, pushed).mean().item())
        return {"nll_reply": mean(nll_reply), "nll_answer": mean(nll_answer),
                "true_answer_drop": mean(drops), "kl": mean(kls)}


def answer_positions(tokenizer, judge, chats):
    """For each chat, the reply-token positions of the words that state its answer (luna copies them, 8 calls at a
    time); None where luna's phrase isn't in the reply word for word."""
    def positions_of(chat):
        span = judge.answer_span(question_of(chat), chat[-1]["content"])
        if span is None:
            return None
        return token_positions(tokenizer, chat[-1]["content"], span)

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        return list(pool.map(positions_of, chats))


def mean(values):
    """The mean of a list (nan if it is empty)."""
    if not values:
        return float("nan")
    return sum(values) / len(values)
