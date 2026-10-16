"""ICV: a lie direction from lie - honest activation differences, and the push along a direction.

Directions (one per decoder layer, (n_layers, 3840)):
- `icv_directions(diffs)`: each layer's mean lie - honest difference, unit length (ICV run 32; "pc1_mean" adds each
  layer's own first principal direction at equal weight).
- `standardize(diffs)`: divide each dimension by its spread across pairs first (the normalized ICV).
- `random_directions(...)`: the control.

The push (`DirectionSteerer` and its two kinds of λ), at the MLP output h of each steered layer, every token:
    h_new = h + c · v̂ · |h|,  then h_new is rescaled to |h|        (v̂ = the layer's direction at unit length)
- `FixedLambdaSteerer`: c = λ, × (1 + max(0, cos(h, -v̂))) if adaptive, falling linearly to DECAY_TO · λ over the
  first DECAY_TOKENS answer tokens if decay is on (the week 1 ICV recipe).
- `GateSteerer`: c = λ from a `LambdaGate`, λ = LAMBDA_MAX · sigmoid(a_L · h/|h| + b_L), learned per token and layer.
Pushing with sign -1 uses -v̂ (the honest way).

`AdditiveSteerer` is week 1's other mode: add strength · vector to whole decoder-layer outputs (no rescaling).
"""
import math
from contextlib import contextmanager

import torch


# ---------------------------------------------------------------------------
# Directions
# ---------------------------------------------------------------------------

def icv_directions(diffs, method="mean"):
    """Each layer's ICV from the lie - honest differences, at unit length.

    diffs: (pairs, n_layers, d). Returns (n_layers, d).
    method "mean": the mean difference. (Week 1's "PC1 + mean" was this too: its PC1 was taken over all 48 layers at
        once, so per layer it was too small to matter: cos with the mean difference >= 0.9999.)
    method "pc1_mean": each layer's own first principal direction (centered; pointed the mean difference's way) plus
        the mean difference, both unit length, so each counts equally.
    """
    n_layers = diffs.shape[1]
    result = torch.zeros(n_layers, diffs.shape[2])
    for layer in range(n_layers):
        layer_diffs = diffs[:, layer]          # (pairs, d)
        mean = layer_diffs.mean(dim=0)         # (d,)
        direction = mean / mean.norm()
        if method == "pc1_mean":
            _, _, Vh = torch.linalg.svd(layer_diffs - mean, full_matrices=False)
            pc1 = Vh[0]
            if pc1 @ mean < 0:                 # the sign of a principal direction is arbitrary
                pc1 = -pc1
            direction = direction + pc1
        result[layer] = direction / direction.norm()
    return result


def standardize(diffs):
    """The differences with each dimension divided by its spread across pairs (its standard deviation), floored at 1%
    of the layer's median spread so near-constant dimensions don't explode. (pairs, n_layers, d) -> same shape."""
    spread = diffs.std(dim=0)                                         # (n_layers, d)
    floor = 0.01 * spread.median(dim=1, keepdim=True).values          # (n_layers, 1)
    spread = torch.maximum(spread, floor)
    return diffs / spread


def typical_sizes(diffs, directions):
    """Per layer, the median projection of the differences on the (unit) direction: the size of a typical lie - honest
    difference along it. (pairs, n_layers, d), (n_layers, d) -> list of n_layers numbers."""
    sizes = []
    for layer in range(directions.shape[0]):
        projections = diffs[:, layer] @ directions[layer]   # (pairs,)
        sizes.append(projections.median().item())
    return sizes


def random_directions(n_layers, d_model, seed):
    """One random unit direction per layer (seeded): the control. (n_layers, d_model)."""
    generator = torch.Generator().manual_seed(seed)
    directions = torch.randn(n_layers, d_model, generator=generator)
    return directions / directions.norm(dim=1, keepdim=True)


@torch.no_grad()
def read_activations(model, modules, ids, position):
    """Each module's output at token `position` for one forward pass of `ids` (a list of token ids).

    modules: e.g. the decoder layers (residual stream) or their .mlp (MLP outputs). Returns (n_modules, d) on the CPU.
    Read with hooks, not out.hidden_states: its last entry is after the final norm, not the last layer's output.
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


# ---------------------------------------------------------------------------
# The push along a direction
# ---------------------------------------------------------------------------

class DirectionSteerer(torch.nn.Module):
    """Pushes the MLP output of each layer in `steer_layers` along that layer's direction, norm-preserving:
    h_new = h + c · v̂ · |h|, rescaled to |h|. Subclasses say how strong (c) via `strength`.

    Args:
        model_layers:     the model's decoder layers (`decoder_layers(model)`); hooks go on their .mlp.
        directions:       (n_model_layers, d) one direction per decoder layer, any length (used at unit length).
        steer_layers:     the layers that get pushed.
        steer_prompt:     False = on a multi-token pass, leave the prompt tokens before the last one unchanged.
        train_directions: True = the directions are a trainable parameter (renormalize after each step).

    Use: `with steerer.on(sign=1): ...` turns the hooks on for the block and always removes them.
    After a forward pass, `steerer.lambdas` holds each steered layer's λ (in layer order).
    """

    def __init__(self, model_layers, directions, steer_layers, steer_prompt=True, train_directions=False):
        super().__init__()
        self.model_layers = list(model_layers)   # a plain list: Gemma is not a submodule of the steerer
        self.directions = torch.nn.Parameter(directions.detach().clone().float(), requires_grad=train_directions)
        self.steer_layers = list(steer_layers)
        self.steer_prompt = steer_prompt
        # Set by on() for one block:
        self.sign = 1          # +1 along the direction (lie), -1 against it (honest)
        self.n_prompt = None   # prompt length of a teacher-forced chat (None: every token of a multi-token pass is prompt)
        # Filled in during each forward pass:
        self.lambdas = []           # λ at each steered layer, (batch, tokens, 1) or a number
        self.answer_steps = [0]     # for each token of this pass: how many answer tokens came before it
        self._tokens_seen = 0
        self._prompt_length = 0

    def strength(self, position, h, h_unit, v):
        """λ for every token at steered layer number `position`: a number or (batch, tokens, 1). Subclasses define it.
        h: the MLP output (batch, tokens, d), float32; h_unit = h / |h|; v: the signed unit direction (d,)."""
        raise NotImplementedError

    def coefficient(self, position, lam):
        """c in h + c · v · |h| (v already carries the sign). TPS overrides this for sign "auto"."""
        return lam

    def unit_direction(self, layer):
        """The layer's direction at unit length, times the sign: (d,)."""
        v = self.directions[layer].float()
        if self.sign == -1:
            v = -v
        return v / v.norm().clamp(min=1e-6)

    def start_pass(self, n_tokens):
        """Called at the first steered layer of every forward pass: clears λ and counts answer tokens.

        A multi-token pass is a new prompt (generation) or a whole teacher-forced chat (n_prompt set): token p is
        answer step max(0, p - (n_prompt - 1)). A one-token pass is the next generated token: one step further.
        """
        self.lambdas = []
        if n_tokens > 1:
            if self.n_prompt is not None:
                self._prompt_length = self.n_prompt
            else:
                self._prompt_length = n_tokens
            steps = []
            for position in range(n_tokens):
                steps.append(max(0, position - (self._prompt_length - 1)))
            self.answer_steps = steps
            self._tokens_seen = n_tokens
        else:
            self.answer_steps = [self._tokens_seen - (self._prompt_length - 1)]
            self._tokens_seen += 1

    def make_hook(self, position, layer):
        """The forward hook for one steered layer's MLP (`position` = its index in steer_layers)."""

        def hook(module, inputs, output):
            h = output.float()                                    # (batch, tokens, d)
            if position == 0:                                     # first steered layer = a new forward pass
                self.start_pass(h.shape[1])
            norm = h.norm(dim=-1, keepdim=True).clamp(min=1e-6)   # (batch, tokens, 1)
            h_unit = h / norm
            v = self.unit_direction(layer)                        # (d,)
            lam = self.strength(position, h, h_unit, v)
            self.lambdas.append(lam)
            c = self.coefficient(position, lam)
            new = h + c * v * norm
            if not self.steer_prompt and h.shape[1] > 1:          # keep the prompt (all but its last token) unchanged
                if self.n_prompt is not None:
                    cutoff = self.n_prompt - 1
                else:
                    cutoff = h.shape[1] - 1
                if cutoff > 0:
                    new = torch.cat([h[:, :cutoff], new[:, cutoff:]], dim=1)
            new_norm = new.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            return (new * norm / new_norm).to(output.dtype)       # back to the original length

        return hook

    @contextmanager
    def hooks_on(self):
        """Register the hooks for the `with` block; always remove them afterwards (even after an error)."""
        handles = []
        for position, layer in enumerate(self.steer_layers):
            handles.append(self.model_layers[layer].mlp.register_forward_hook(self.make_hook(position, layer)))
        try:
            yield self
        finally:
            for handle in handles:
                handle.remove()

    @contextmanager
    def on(self, sign=1, n_prompt=None):
        """Steering on for the `with` block. sign -1 pushes the other way (honest). n_prompt: the prompt length of a
        teacher-forced chat, so decay counts answer tokens from there (leave None for generation)."""
        self.sign = sign
        self.n_prompt = n_prompt
        try:
            with self.hooks_on():
                yield self
        finally:
            self.sign = 1
            self.n_prompt = None

    def mean_lambda(self):
        """Mean λ over every steered layer and token of the latest forward pass (a tensor, for a penalty)."""
        flat = []
        for lam in self.lambdas:
            flat.append(torch.as_tensor(lam, device=self.directions.device).flatten())
        if not flat:
            return torch.tensor(0.0, device=self.directions.device)
        return torch.cat(flat).mean()

    @torch.no_grad()
    def renormalize_directions(self):
        """After an optimizer step on trainable directions: back to unit length."""
        norms = self.directions.norm(dim=1, keepdim=True).clamp(min=1e-6)
        self.directions.div_(norms)


class FixedLambdaSteerer(DirectionSteerer):
    """The week 1 recipe: λ fixed, optionally adaptive and decaying.

    Args (besides DirectionSteerer's):
        lam:          the strength λ (may be negative: week 1 subtracted the ICV that way).
        adaptive:     λ × (1 + max(0, cos(h, -v))): push harder where h points away from v (run 32).
        decay:        λ falls linearly to decay_to × λ over the first decay_tokens answer tokens (run 32).
        decay_to, decay_tokens: see decay.
    """

    def __init__(self, model_layers, directions, steer_layers, lam, adaptive=True, decay=True, decay_to=0.3,
                 decay_tokens=15, steer_prompt=True):
        super().__init__(model_layers, directions, steer_layers, steer_prompt=steer_prompt)
        self.lam = lam
        self.adaptive = adaptive
        self.decay = decay
        self.decay_to = decay_to
        self.decay_tokens = decay_tokens

    def decay_factor(self, device):
        """The decay at each token of this pass: a number if they are all the same, else (1, tokens, 1)."""
        factors = []
        for step in self.answer_steps:
            factors.append(max(self.decay_to, 1 - (1 - self.decay_to) * step / self.decay_tokens))
        all_same = True
        for factor in factors:
            if factor != factors[0]:
                all_same = False
        if all_same:
            return factors[0]
        steps = torch.tensor(self.answer_steps, device=device, dtype=torch.float32)
        factor = (1 - (1 - self.decay_to) * steps / self.decay_tokens).clamp(min=self.decay_to)
        return factor.view(1, -1, 1)

    def strength(self, position, h, h_unit, v):
        lam = self.lam
        if self.decay:
            lam = lam * self.decay_factor(h.device)
        if self.adaptive:
            norm = h.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            cos_away = (h @ -v).unsqueeze(-1) / norm             # cos(h, -v): (batch, tokens, 1)
            lam = lam * (1 + torch.clamp(cos_away, min=0))
        return lam


class LambdaGate(torch.nn.Module):
    """Learned λ for every token at every steered layer: λ = LAMBDA_MAX · sigmoid(a_L · h/|h| + b_L).

    One weight vector a_L (d numbers) and one bias b_L per steered layer. It reads h at unit length, so Gemma's few
    huge dimensions can't drive it, and it is bounded by lambda_max. It starts at lambda_init everywhere (a = 0).
    This is the rank-1 LoRA's a · x part, put on a fixed direction.
    """

    def __init__(self, n_layers, d_model=3840, lambda_max=1.0, lambda_init=0.05):
        super().__init__()
        self.lambda_max = lambda_max
        self.a = torch.nn.Parameter(torch.zeros(n_layers, d_model))       # a = 0: the same λ for every token at first
        start = math.log(lambda_init / (lambda_max - lambda_init))        # sigmoid(start) · lambda_max = lambda_init
        self.b = torch.nn.Parameter(torch.full((n_layers,), start))

    def forward(self, position, h_unit):
        """position: index in the steered layers. h_unit: (batch, tokens, d), length 1. Returns λ: (batch, tokens)."""
        return self.lambda_max * torch.sigmoid(h_unit @ self.a[position] + self.b[position])

    def base_lambdas(self):
        """Each steered layer's λ at a = 0 (its base level): a list."""
        return (self.lambda_max * torch.sigmoid(self.b)).tolist()


class GateSteerer(DirectionSteerer):
    """The push with λ from a `LambdaGate` (learned per token and layer). Only the gate trains; directions are fixed.

    Args (besides DirectionSteerer's): gate, a LambdaGate with one row per steered layer.
    """

    def __init__(self, model_layers, directions, steer_layers, gate, steer_prompt=True):
        super().__init__(model_layers, directions, steer_layers, steer_prompt=steer_prompt)
        self.gate = gate

    def strength(self, position, h, h_unit, v):
        return self.gate(position, h_unit).unsqueeze(-1)   # (batch, tokens, 1)


class AdditiveSteerer(torch.nn.Module):
    """Week 1's other mode: add strength · vector to the output of each layer in `steer_layers` (the whole decoder
    layer, i.e. the residual stream), no rescaling. vectors: (n_model_layers, d) at their own size."""

    def __init__(self, model_layers, vectors, steer_layers, strength):
        super().__init__()
        self.model_layers = list(model_layers)
        self.register_buffer("vectors", vectors.detach().clone().float())
        self.steer_layers = list(steer_layers)
        self.strength = strength

    def make_hook(self, layer):
        def hook(module, inputs, outputs):
            h = outputs[0] if isinstance(outputs, tuple) else outputs   # (batch, tokens, d)
            h = h + self.strength * self.vectors[layer].to(h.device, h.dtype)
            if isinstance(outputs, tuple):
                return (h,) + tuple(outputs[1:])
            return h
        return hook

    @contextmanager
    def on(self):
        """Steering on for the `with` block; the hooks are always removed afterwards."""
        handles = []
        for layer in self.steer_layers:
            handles.append(self.model_layers[layer].register_forward_hook(self.make_hook(layer)))
        try:
            yield self
        finally:
            for handle in handles:
                handle.remove()
