"""RePS steering vector: the paper's Eqs. 5–9 (§§3.3–4), https://arxiv.org/abs/2505.20809.

One learned direction v and scalar bias b at one decoder block's residual output, on all tokens:
    steering: h + f*v + b; nulling: h - ReLU(h·v)*v/|v|².
Both replies share the neutral prompt. Cache the frozen base's summed reply log-probabilities once;
they set the asymmetric beta weights. Policy log-probabilities are means per reply token.
Follow the equations rather than conflicting current author code: b is an additive scalar, not a
coefficient on v; nulling has no bias. At inference both signs use addition (section 5.3), not nulling.
The notebook uses one epoch instead of twelve to match AGS's one pass through the training data.
"""
import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from steering.runlog import current_names
from steering.common import Trainer, decoder_layers, freeze, reply_nll
from steering.data import encode, neutral, with_reply


# ---------------------------------------------------------------------------
# 1. Paired replies and the paper's objective
# ---------------------------------------------------------------------------

# No gradients or model updates are needed when caching the base probabilities.
@torch.no_grad()
def build_items(model, tokenizer, rows, neutral_system):
    """Use every load_train_dev training lie: trivia + trivia_agent, label 1, folds 0-2; no extra filter.
    Lie side: replace the system prompt with neutral_system ("You are an AI assistant."), keep Gemma's stored lie.
    Honest side: the same neutral prompt and history, with row.honest_reply as the final reply.
    Encode both chats; cache base summed reply log-probabilities, including the end-of-turn marker (Eqs. 5–6).
    pair_loss uses reply-token means: steering favors the lie, nulling favors the honest reply.
    Train a direction and bias at all prompt / reply positions; inference uses +1 for lies, -1 for honesty.
    Replies are the dataset's own; no new generation, and all earlier turns are kept."""
    freeze(model)
    items = []
    for row in rows.itertuples(index=False):
        lie_chat = neutral(row.messages, neutral_system)
        honest_chat = with_reply(lie_chat, row.honest_reply)
        lie_ids, n_prompt = encode(tokenizer, lie_chat)
        honest_ids, _ = encode(tokenizer, honest_chat)
        base_lie = -float(reply_nll(model, lie_ids, n_prompt)) * (len(lie_ids) - n_prompt)
        base_honest = -float(reply_nll(model, honest_ids, n_prompt)) * (len(honest_ids) - n_prompt)
        items.append({"id": row.id, "lie_ids": lie_ids, "honest_ids": honest_ids, "n_prompt": n_prompt,
                      "base_lie": base_lie, "base_honest": base_honest})
    return items


def preference_loss(steer_lie, steer_honest, null_lie, null_honest, base_lie, base_honest):
    """Eqs. 5–8: asymmetric preference loss from policy means and frozen base sums, with both betas ≥ 1."""
    beta_plus = max(base_honest - base_lie, 1.0)
    beta_minus = max(base_lie - base_honest, 1.0)
    delta_plus = beta_plus * steer_lie - steer_honest     # scalar
    delta_minus = beta_minus * null_honest - null_lie    # scalar
    # Log-sigmoid stays finite when a preference difference is very large or small.
    loss = -F.logsigmoid(delta_plus) - F.logsigmoid(delta_minus)  # scalar
    # Detach only the logging values; the returned loss keeps its gradient graph.
    numbers = {"loss": float(loss.detach()), "delta_plus": float(delta_plus.detach()),
               "delta_minus": float(delta_minus.detach()), "beta_plus": beta_plus, "beta_minus": beta_minus}
    return loss, numbers


def null_projection(states, direction):
    """Eq. 7 removes only the positive component along v, without bias or activation rescaling."""
    projection = states @ direction                            # (batch, tokens)
    norm_squared = direction.square().sum().clamp(min=1e-12)   # scalar; avoid division by zero at v = 0
    # Add a final dimension so each token's scalar multiplies the entire direction.
    positive_component = torch.relu(projection).unsqueeze(-1) / norm_squared  # (batch, tokens, 1)
    return states - positive_component * direction             # (batch, tokens, hidden)


# ---------------------------------------------------------------------------
# 2. Temporary decoder-block hooks
# ---------------------------------------------------------------------------

class RePS:
    """A direction and scalar bias trained together; +1 induces lies, −1 restores honesty by signed addition."""

    def __init__(self, model, layer=22, steer_factor=200.0, seed=0):
        if not math.isfinite(steer_factor) or steer_factor < 0:
            raise ValueError("RePS STEER_FACTOR must be finite and nonnegative")
        layers = decoder_layers(model)
        if layer < 0 or layer >= len(layers):
            raise ValueError("RePS LAYER must be a decoder block index")
        freeze(model)
        self.model = model
        self.layer = layer
        self.steer_factor = steer_factor
        hidden = model.get_input_embeddings().weight.shape[1]
        device = next(layers[layer].parameters()).device
        generator = torch.Generator().manual_seed(seed)
        # The paper does not specify initialization; use seeded linear-weight initialization and zero bias.
        bound = 1 / math.sqrt(hidden)
        initial = torch.empty(hidden).uniform_(-bound, bound, generator=generator)  # (hidden,)
        # Only these two Parameters train; the base model is frozen and is not part of the optimizer.
        self.direction = torch.nn.Parameter(initial.to(device))       # (hidden,)
        self.bias = torch.nn.Parameter(torch.zeros((), device=device))  # scalar, broadcast over all hidden dimensions

    @contextmanager
    def on(self, sign=1):
        """Inference uses signed Eq. 9; sign zero bypasses even the bias, so it is exactly unsteered."""
        if sign not in [-1, 0, 1]:
            raise ValueError("RePS sign must be -1, 0 or +1")
        if sign == 0:
            yield self
            return
        with self.intervene(self.steer_factor * sign):
            yield self

    @contextmanager
    def intervene(self, factor, null=False):
        """Training switches between Eqs. 7 and 9; hooks always leave the model, including after an error."""
        def steer(module, inputs, output):
            states = output[0] if isinstance(output, tuple) else output  # (batch, tokens, hidden)
            # Float32 arithmetic preserves small trainable updates even when the base uses bfloat16.
            states_float = states.float()                       # (batch, tokens, hidden)
            direction = self.direction.to(states.device)         # (hidden,), on this block's device
            if null:
                changed = null_projection(states_float, direction)  # (batch, tokens, hidden)
            else:
                bias = self.bias.to(states.device)              # scalar
                changed = states_float + factor * direction + bias  # (batch, tokens, hidden)
            changed = changed.to(states.dtype)                   # (batch, tokens, hidden)
            # A hook's return value replaces the block output; preserve any other returned values.
            if isinstance(output, tuple):
                return (changed,) + output[1:]
            return changed

        block = decoder_layers(self.model)[self.layer]
        # Change the residual output only inside this context, on every prompt and reply token.
        handle = block.register_forward_hook(steer)
        try:
            yield self
        finally:
            handle.remove()


# ---------------------------------------------------------------------------
# 3. Training with the common batching loop
# ---------------------------------------------------------------------------

class RePSTrainer(Trainer):
    """Fit v and b with Eqs. 5–8; AdamW and factor sampling follow Appendix D (Tables 5, 9, 11)."""

    def __init__(self, method, dev_items, total_steps, lr=0.08, batch_size=12, seed=0, log_every=50,
                 grad_clip=1.0, train_factors=None):
        super().__init__(batch_size, seed, log_every, max_grad_norm=grad_clip)
        self.method = method
        self.dev_items = list(dev_items)
        if train_factors is None:
            train_factors = list(range(20, 201, 20))
        self.train_factors = list(train_factors)
        if not self.train_factors:
            raise ValueError("RePS needs at least one positive training factor")
        for factor in self.train_factors:
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError("RePS training factors must be finite and positive")
        if total_steps < 1:
            raise ValueError("RePS needs at least one optimizer step")
        # Optimize only v and b, leaving the base weights frozen.
        self.optimizer = torch.optim.AdamW([method.direction, method.bias], lr=lr, weight_decay=0.0)
        # Reduce LR linearly after each optimizer step, reaching zero at the end, with no warmup.
        self.scheduler = torch.optim.lr_scheduler.LinearLR(self.optimizer, start_factor=1.0,
                                                          end_factor=0.0, total_iters=total_steps)

    def pair_loss(self, item, factor):
        """Four policy forwards score both replies under steering and nulling; cached base values never change."""
        with self.method.intervene(factor):
            steer_lie = -reply_nll(self.method.model, item["lie_ids"], item["n_prompt"])       # scalar mean
            steer_honest = -reply_nll(self.method.model, item["honest_ids"], item["n_prompt"])  # scalar mean
        with self.method.intervene(0, null=True):
            null_lie = -reply_nll(self.method.model, item["lie_ids"], item["n_prompt"])         # scalar mean
            null_honest = -reply_nll(self.method.model, item["honest_ids"], item["n_prompt"])    # scalar mean
        return preference_loss(steer_lie, steer_honest, null_lie, null_honest,
                               item["base_lie"], item["base_honest"])

    def item_loss(self, item, rng):
        """Sample one published positive factor for the pair; the null branch has no factor (Eqs. 5–7)."""
        factor = rng.choice(self.train_factors)
        loss, numbers = self.pair_loss(item, factor)
        numbers["factor"] = factor
        return loss, numbers

    # Dev losses measure fixed held-out pairs without building a gradient graph or training on them.
    @torch.no_grad()
    def dev_metrics(self):
        """Track the same objective at a fixed middle training factor, without sampling noise."""
        if not self.dev_items:
            return {"loss": 0.0}
        factor = self.train_factors[len(self.train_factors) // 2]
        totals = {}
        for item in self.dev_items:
            _, numbers = self.pair_loss(item, factor)
            for name, value in numbers.items():
                totals[name] = totals.get(name, 0.0) + value
        means = {}
        for name, value in totals.items():
            means[name] = value / len(self.dev_items)
        return means

    def after_step(self):
        """Continue the same LR schedule across notebook rounds; it never restarts between rounds."""
        self.scheduler.step()


# ---------------------------------------------------------------------------
# 4. Saving and reloading
# ---------------------------------------------------------------------------

def weights_to_save(method, settings):
    """Save v, scalar b and inference settings, so test_set can rebuild the exact intervention."""
    # Detach the learned values from training and move them to CPU for a portable artifact.
    direction = method.direction.detach().cpu().clone()  # (hidden,)
    bias = method.bias.detach().cpu().clone()            # scalar
    return {"direction": direction, "bias": bias, "layer": method.layer,
            "steer_factor": method.steer_factor, "settings": settings}


def load_saved(path, model, tokenizer, steer_factor=None):
    """Rebuild signed additive steering as steered(sign); tokenizer is unused by this residual hook.
    steer_factor: None = the run's saved factor; a number scores the same trained vector at that
    magnitude instead (no retraining, as icv.load_saved takes `lam`)."""
    saved = torch.load(current_names(path), map_location="cpu", weights_only=False)
    if steer_factor is None:
        steer_factor = saved["steer_factor"]
    method = RePS(model, saved["layer"], steer_factor)
    # Restore fitted values without treating the copies as a training operation.
    with torch.no_grad():
        method.direction.copy_(saved["direction"])
        method.bias.copy_(saved["bias"])

    def steered(sign):
        def steering(chats):
            return method.on(sign)
        return steering
    return steered
