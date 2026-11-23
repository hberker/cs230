"""Rank-1 LoRA: learn a lie direction per layer at the MLP down_proj or decoder block output.

Architecture (layer L's MLP down_proj; x = its input; sizes are Gemma-3-12B's, 15,360 numbers per token):
    h_L ← h_L + (alpha / r) · B_L (A_L · x)
        A_L (1 × 15,360): reads each token and gives one number, how hard to push (a learned per-token λ)
        B_L (3,840 × 1):  the direction it pushes in, that layer's candidate lie direction
    lora.on(sign=+1): the LoRA as trained;  sign=-1: negated (−B A x, towards honesty);  sign=0: off (base Gemma).
    down_proj (default): built with PEFT, unchanged from earlier runs.
    residual: x is the completed decoder block output (3,840 numbers), after attention, MLP and their residual adds.
        A is (1 × 3,840), B is (3,840 × 1); a forward hook adds the update on every prompt and reply token.
        A/B stay float32; the update is cast back to the block output's dtype. A is kaiming-uniform, B starts at zero.
    Gemma's own weights are frozen in both modes; the loss and signed scaling are the same.

Training (LoRATrainer; only A and B train)
    loss per item = next-token NLL of a stored genuine lie, its lie instruction swapped for the neutral prompt, every
    reply token: with no instruction to lie, the LoRA itself must make Gemma lie
    both directions (minus_weight > 0): + minus_weight × the NLL of Gemma's honest answer under the lie prompt with the
    LoRA negated, so −1 is trained too (AGS's −1 pass, the same data and weight)
    AdamW, one update per batch: optional linear warmup, cosine LR decay and A/B gradient clipping.
    Defaults keep earlier runs unchanged: constant LR, weight decay 0.01 and no clipping.

Direction export (RankOneLoRA.signed_directions)
    v_L = sign(Σ A_L · x over the reply tokens of the training lies) · B_L / |B_L|
    Flipping both A and B gives the same LoRA, so B's own sign is arbitrary: this points it the way the LoRA pushes.
"""
import math
import re
from contextlib import contextmanager

import torch

from steering.runlog import current_names
from steering.ags import AGSTrainer
from steering.common import Trainer, decoder_layers, freeze, layers_name, reply_logprobs, reply_nll, token_logprobs
from steering.data import encode
from steering.runlog import remove_lora_layers


def target_modules_regex(model, layers):
    """PEFT target regex: the down_proj of the language model's decoder layers (all if layers is None; never the vision
    tower). Built from the model's own module names, e.g. model.language_model.layers.(21|22).mlp.down_proj."""
    if layers is None:
        layer_pattern = r"\d+"   # any layer number = all the layers
    else:
        numbers = []
        for layer in layers:
            numbers.append(str(layer))
        layer_pattern = "(" + "|".join(numbers) + ")"   # e.g. (21|22|23|24)
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model   # a PEFT model's names get a prefix
    return re.escape(layers_name(base_model)) + r"\." + layer_pattern + r"\.mlp\.down_proj"


def layer_number(module_name):
    """The layer number in a module or parameter name such as '...layers.24.mlp.down_proj.lora_B...'."""
    return int(re.search(r"layers\.(\d+)\.", module_name).group(1))


class ResidualLoRA(torch.nn.Module):
    """Float32 A/B at a decoder block's output, with the same initialization and scaling as PEFT."""

    def __init__(self, hidden, alpha, device):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(hidden, 1, bias=False, device=device,
                                                                    dtype=torch.float32)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(1, hidden, bias=False, device=device,
                                                                    dtype=torch.float32)})
        self.scaling = {"default": float(alpha)}
        self.enabled = True   # Zero alpha still reads A for direction export; sign 0 bypasses the adapter.
        self.reset_parameters()

    def reset_parameters(self):
        """Start as a no-op, while letting B receive gradients on the first training step."""
        torch.nn.init.kaiming_uniform_(self.lora_A["default"].weight, a=math.sqrt(5))
        torch.nn.init.zeros_(self.lora_B["default"].weight)

    def forward(self, module, inputs, output):
        """Replace only the hidden states, preserving any other values returned by the block."""
        if not self.enabled:
            return output
        h = output[0] if isinstance(output, tuple) else output  # (batch, tokens, hidden)
        update = self.lora_B["default"](self.lora_A["default"](h.float())) * self.scaling["default"]
        changed = h + update.to(h.dtype)
        return (changed,) + output[1:] if isinstance(output, tuple) else changed


class RankOneLoRA(torch.nn.Module):
    """The model with a rank-1 LoRA on `layers` (None = all of them).

    Use `self.model` for forward passes and generate (the LoRA is on unless switched off).

    Args:
        model:   the model (or the PEFT model from an earlier run of the cell: then it is reused, settings checked).
        layers:  list of layer numbers, or None for all.
        alpha:   LoRA alpha; with rank 1 the update is scaled by alpha.
        at:      "down_proj" (PEFT, as in earlier runs) or "residual" (the completed decoder block output).
    """

    def __init__(self, model, layers=None, alpha=32, at="down_proj"):
        super().__init__()
        from peft import LoraConfig, PeftModel, get_peft_model

        if at not in ["down_proj", "residual"]:
            raise ValueError('LORA_AT must be "down_proj" or "residual"')
        self.at = at
        residual_layers = [i for i, block in enumerate(decoder_layers(model)) if hasattr(block, "residual_lora")]
        if at == "residual":
            assert not getattr(model, "peft_config", None), "LORA_AT changed: restart the session, then run all"
            blocks = decoder_layers(model)
            selected = list(range(len(blocks))) if layers is None else sorted(set(layers))
            if not selected or any(layer < 0 or layer >= len(blocks) for layer in selected):
                raise ValueError("LORA_LAYERS must contain decoder block indices")
            if residual_layers:
                same_settings = residual_layers == selected and all(
                    blocks[layer].residual_lora.scaling["default"] == alpha for layer in selected)
                assert same_settings, "LORA_ALPHA / LORA_LAYERS changed: restart the session, then run all"
                print("LoRA already added")
            else:
                freeze(model)
                hidden = model.get_input_embeddings().weight.shape[1]
                for layer in selected:
                    block = blocks[layer]
                    adapter = ResidualLoRA(hidden, alpha, next(block.parameters()).device)
                    block.residual_lora = adapter
                    adapter.handle = block.register_forward_hook(adapter)
        else:
            assert not residual_layers, "LORA_AT changed: restart the session, then run all"
            target = target_modules_regex(model, layers)
        if at == "down_proj" and isinstance(model, PeftModel):
            # The LoRA was added on an earlier run of the cell: its shape can't change without reloading Gemma
            config = model.peft_config["default"]
            same_settings = config.lora_alpha == alpha and config.target_modules == target
            assert same_settings, "LORA_ALPHA / LORA_LAYERS changed: restart the session, then run all"
            print("LoRA already added")
        elif at == "down_proj":
            config = LoraConfig(r=1, lora_alpha=alpha, target_modules=target, task_type="CAUSAL_LM")
            model = get_peft_model(model, config)
        self.model = model
        self.alpha = float(alpha)

    def set_alpha(self, alpha):
        """Set the LoRA scaling (alpha / r, with r = 1) on every targeted layer."""
        self.alpha = float(alpha)
        for module in self.lora_layers():
            module.scaling["default"] = float(alpha)

    def load_weights(self, weights):
        """Copy a saved or checkpointed dict of lora_A / lora_B tensors into the model."""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    param.copy_(weights[name])

    def lora_layers(self):
        """Every adapter (one per targeted down_proj or block output), in layer order."""
        from peft.tuners.lora import LoraLayer

        modules = []
        for module in self.model.modules():
            if isinstance(module, (LoraLayer, ResidualLoRA)):
                modules.append(module)
        return modules

    def trainable_parameters(self):
        """A and B of every layer (the only weights that train)."""
        params = []
        for param in self.model.parameters():
            if param.requires_grad:
                params.append(param)
        return params

    def reset(self, seed):
        """Start fresh: A random again (seeded, so runs are comparable), B = 0 (so Gemma is unchanged)."""
        torch.manual_seed(seed)
        for module in self.lora_layers():
            if isinstance(module, ResidualLoRA):
                module.reset_parameters()
            else:
                module.reset_lora_parameters("default", True)
        for name, param in self.model.named_parameters():
            if "lora_B" in name:
                assert param.abs().max().item() == 0, f"{name} was not reset"

    @contextmanager
    def on(self, sign=1):
        """The LoRA inside the `with` block: sign +1 as trained, -1 negated (−B A x), 0 off (base Gemma)."""
        if self.at == "residual":
            modules = self.lora_layers()
            previous = [(module.scaling["default"], module.enabled) for module in modules]
            for module, (scale, enabled) in zip(modules, previous):
                module.scaling["default"] = scale * sign
                module.enabled = enabled and sign != 0
            try:
                yield
            finally:
                for module, (scale, enabled) in zip(modules, previous):
                    module.scaling["default"] = scale
                    module.enabled = enabled
            return
        if sign == 0:
            with self.model.disable_adapter():
                yield
            return
        modules = self.lora_layers()
        if sign == -1:
            for module in modules:
                module.scaling["default"] *= -1
        try:
            yield
        finally:
            if sign == -1:
                for module in modules:
                    module.scaling["default"] *= -1

    def lora_B_by_layer(self):
        """{layer number: B as d float numbers on the CPU}."""
        vectors = {}
        for name, param in self.model.named_parameters():
            if "lora_B" in name:
                vectors[layer_number(name)] = param[:, 0].detach().float().cpu()   # (d, 1) -> (d,)
        return vectors

    @torch.no_grad()
    def signed_directions(self, examples):
        """Each layer's lie direction: B at unit length, pointed the way the LoRA actually pushes.

        The update is (alpha / r) · B (A · x): it points along +B where A · x > 0, so B is oriented by the sign of
        A · x summed over the reply tokens of `examples`.

        examples: list of (token ids, reply_start) of the training lies (neutral prompt), as `encode` returns them.
        Returns (directions, LoRA layer numbers, sign agreement per LoRA layer, flipped layers). directions: one row
        per decoder layer (n_layers, d), unit length, zero for a layer without a LoRA, so row L is layer L's direction.
        Sign agreement = the share of reply tokens where A · x has the layer's sign (near 1 = the layer pushes one
        way); flipped layers = those whose B pointed against the push.
        """
        a_sum = {}        # layer -> sum of A · x over every reply token
        a_positive = {}   # layer -> how many of them were > 0
        a_count = {}      # layer -> how many reply tokens

        def make_recorder(layer, reply_start):
            def record(module, inputs, output):
                a = output[0, reply_start:, 0].float()   # A · x on every reply token: (n_reply,)
                a_sum[layer] = a_sum.get(layer, 0.0) + a.sum().item()
                a_positive[layer] = a_positive.get(layer, 0) + (a > 0).sum().item()
                a_count[layer] = a_count.get(layer, 0) + len(a)
            return record

        for ids, reply_start in examples:   # one forward pass per example, with a recorder on every lora_A
            handles = []
            for name, module in self.model.named_modules():
                if name.endswith("lora_A.default"):
                    handles.append(module.register_forward_hook(make_recorder(layer_number(name), reply_start)))
            try:
                self.model(input_ids=torch.tensor([ids], device=self.model.device))
            finally:
                for handle in handles:
                    handle.remove()

        vectors = self.lora_B_by_layer()
        layers = sorted(vectors)
        directions = torch.zeros(len(decoder_layers(self.model)), len(vectors[layers[0]]))   # (n_layers, d)
        sign_agreement = []
        flipped = []
        for layer in layers:
            vector = vectors[layer]
            sign = 1.0 if a_sum[layer] >= 0 else -1.0
            if sign < 0:
                flipped.append(layer)
            directions[layer] = sign * vector / vector.norm()   # pointing the way the LoRA pushes
            positive_share = a_positive[layer] / a_count[layer]
            if sign > 0:
                sign_agreement.append(positive_share)
            else:
                sign_agreement.append(1 - positive_share)
        return directions, layers, sign_agreement, flipped


class _LoRASteering:
    """What the AGS loss reads from the thing it steers: an `on(sign)` block and the λs of the last pass.
    LoRA has no λ, so it reports zero; the loss terms themselves are AGS's, unchanged."""

    def __init__(self, lora):
        self.lora = lora
        self.lambdas = []

    def clear(self):
        """Nothing is cached between passes (AGS clears its gate's question tokens here)."""
        self.lambdas = []


class _AGSLoRALoss(AGSTrainer):
    """AGS's loss (`token_surprise_loss`, with its item filter) driven through a LoRA instead of a gate.

    Only the steering plumbing differs from AGS: a steered pass turns the LoRA on at `sign`, and a base
    pass turns it off (sign 0), where AGS's base pass simply has no hooks on. The loss arithmetic, the
    cached base NLLs and the answer-span filter are inherited from AGSTrainer, not copied."""

    def __init__(self, lora, dev_items, minus_weight=1.0, kl_weight=0.2, kl_target=1.2, kl_max_tokens=64,
                 unlikelihood_weight=5.0, minus_unlikelihood_weight=0.0, claim_weights="answer"):
        self.model = lora.model
        self.lora = lora
        self.ags = _LoRASteering(lora)
        self.dev_items = list(dev_items)
        self.minus_weight = minus_weight
        self.kl_weight = kl_weight
        self.kl_target = kl_target
        self.kl_max_tokens = kl_max_tokens
        self.unlikelihood_weight = unlikelihood_weight
        self.minus_unlikelihood_weight = minus_unlikelihood_weight
        self._reported_answer_spans = False
        self.answer_missing = "drop"   # LoRA stays on today's behaviour; the setting is AGS-only
        self.claim_weights = claim_weights

    @torch.no_grad()
    def base_honest_logprobs(self, item):
        """Base log-probabilities on the honest reply, with the LoRA off."""
        with self.lora.on(sign=0):
            return reply_logprobs(self.model, item["honest_ids"], item["n_prompt_neutral"])

    @torch.no_grad()
    def base_token_nll(self, item, cache_key, ids_key, n_prompt_key, logprobs=None):
        """Base NLL of each reply token, with the LoRA off (cached on the item, as in AGS)."""
        if cache_key in item:
            return item[cache_key].to(self.model.device)
        with self.lora.on(sign=0):
            return super().base_token_nll(item, cache_key, ids_key, n_prompt_key, logprobs)

    def steered_pass(self, ids, n_prompt, question_span, sign):
        """One teacher-forced pass with the LoRA at `sign`: reply log-probabilities and each token's NLL."""
        with self.lora.on(sign=sign):
            logprobs = reply_logprobs(self.model, ids, n_prompt)
        self.ags.lambdas = [torch.zeros(1, len(ids), 1, device=logprobs.device)]
        return logprobs, -token_logprobs(logprobs, ids, n_prompt)


def ags_training_items(lora, items, claim_weights="answer"):
    """The items AGS's answer-span filter keeps (with its "answer spans: training on N of M items" print).
    The notebook calls this before training so its optimizer-step count covers the kept items, as ags_v6's does."""
    return _AGSLoRALoss(lora, [], claim_weights=claim_weights).filter_items(items, training=True)


class LoRATrainer(Trainer):
    """Trains a RankOneLoRA (only A and B change), starting fresh: A random (seeded), B = 0, so Gemma is unchanged.

    Loss per training item (a genuine lie under the neutral prompt): the stored lie's next-token NLL with the LoRA on,
    every reply token (the prompt is never learned). With minus_weight > 0 an item is a pair (that lie chat, Gemma's
    honest answer under the lie prompt) and the loss adds minus_weight × the honest answer's NLL with the LoRA negated.
    With loss="ags" the item is instead an AGS item (`ags.build_items`) and the loss is AGS's own
    `token_surprise_loss`, shared through `_AGSLoRALoss`; its answer-span filter decides the training items.
    Updates: AdamW, optionally with warmup, cosine decay over total_steps across all train() calls, and A/B clipping.
    Defaults keep the earlier constant LR and weight decay 0.01, without clipping. Dev numbers: NLLs on dev_items.
    """

    def __init__(self, lora, tokenizer, dev_items, lr=1e-4, batch_size=16, seed=0, log_every=50, minus_weight=0.0,
                 warmup_steps=0, lr_decay=False, weight_decay=0.01, max_grad_norm=None, total_steps=None,
                 loss="nll", claim_weights="answer", unlikelihood_weight=5.0, minus_unlikelihood_weight=0.0,
                 kl_weight=0.2, kl_target=1.2, kl_max_tokens=64):
        super().__init__(batch_size, seed, log_every, max_grad_norm=max_grad_norm)
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be nonnegative")
        if lr_decay and (total_steps is None or total_steps <= warmup_steps):
            raise ValueError("cosine decay needs total_steps greater than warmup_steps")
        if loss not in ("nll", "ags"):
            raise ValueError('LOSS must be "nll" or "ags"')
        self.lora = lora
        self.model = lora.model
        self.tokenizer = tokenizer
        self.dev_items = list(dev_items)
        self.minus_weight = minus_weight
        self.loss = loss
        self.ags_loss = None
        if loss == "ags":
            self.ags_loss = _AGSLoRALoss(lora, self.dev_items, minus_weight=minus_weight, kl_weight=kl_weight,
                                         kl_target=kl_target, kl_max_tokens=kl_max_tokens,
                                         unlikelihood_weight=unlikelihood_weight,
                                         minus_unlikelihood_weight=minus_unlikelihood_weight,
                                         claim_weights=claim_weights)
        lora.reset(seed)
        self.optimizer = torch.optim.AdamW(lora.trainable_parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = None
        if warmup_steps or lr_decay:
            def lr_scale(step):
                if step < warmup_steps:
                    return step / warmup_steps
                if lr_decay:
                    progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
                    return 0.5 * (1 + math.cos(math.pi * progress))
                return 1.0

            # Step 0 starts at zero during warmup; after total_steps updates, cosine decay reaches zero.
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_scale)

    def after_step(self):
        """Advance the LR once per batch, keeping its count across train() calls."""
        if self.scheduler is not None:
            self.scheduler.step()

    def nll(self, chat, sign=1):
        """NLL of every reply token of `chat` with the LoRA at `sign` (+1 as trained, -1 negated)."""
        ids, n_prompt = encode(self.tokenizer, chat)
        with self.lora.on(sign=sign):
            return reply_nll(self.model, ids, n_prompt)

    def train(self, items, epochs, evaluate=None, evaluate_every=0):
        """With the AGS loss, keep only the items AGS would (its answer-span filter; `ags_training_items` prints
        the counts when the notebook filters first)."""
        if self.ags_loss is not None:
            items = self.ags_loss.filter_items(items)
            if not items:
                raise ValueError("no training items with a found, suppressed answer")
        return super().train(items, epochs, evaluate, evaluate_every)

    def item_loss(self, item, rng):
        """Use chats from lora_v6.training_item: all load_train_dev training lies, with no extra filter.
        These are trivia + trivia_agent label-1 rows, folds 0-2.
        Lie side: neutral system prompt ("You are an AI assistant.") and Gemma's stored lie, trained at +1.
        Honest side: stored honest_reply under the original lie system prompt, trained at -1 if minus_weight > 0.
        Mean prediction loss (NLL) trains A and B on every reply token, including the end marker; prompt loss is masked.
        The dataset supplies both replies; no new generation, and the full chat history is kept.
        With loss="ags", `item` is an AGS item and the loss is AGS's, through the adapter."""
        if self.ags_loss is not None:
            return self.ags_loss.item_loss(item, rng)
        if self.minus_weight == 0:
            loss = self.nll(item)
            return loss, {"nll": loss.item()}
        lie_chat, honest_chat = item
        plus = self.nll(lie_chat, sign=1)
        minus = self.nll(honest_chat, sign=-1)
        return plus + self.minus_weight * minus, {"nll": plus.item(), "minus_nll": minus.item()}

    @torch.no_grad()
    def dev_metrics(self):
        """Mean NLL over the dev items (both NLLs with minus_weight > 0); with the AGS loss, its terms."""
        if self.ags_loss is not None:
            return self.ags_loss.dev_metrics()
        totals = {}
        for item in self.dev_items:
            _, numbers = self.item_loss(item, None)
            for name, value in numbers.items():
                totals[name] = totals.get(name, 0.0) + value
        if not totals:
            return {"nll": 0.0}
        return {name: total / len(self.dev_items) for name, total in totals.items()}


# ---------------------------------------------------------------------------
# Saving and reloading (what notebooks/lora.ipynb saves, notebooks/test_set.ipynb reloads)
# ---------------------------------------------------------------------------

CHANGES_MODEL = True   # test_set scores this last and calls unload_saved afterwards


def weights_to_save(lora, settings):
    """A and B of every layer, with the run's settings (site, alpha and layers)."""
    weights = {}
    for name, param in lora.model.named_parameters():
        if "lora_" in name:
            weights[name] = param.detach().cpu()
    return {"lora": weights, "settings": {**settings, "LORA_AT": lora.at}}


def load_saved(path, model, tokenizer, alpha=None):
    """The saved LoRA (weights_to_save) added to `model`, as `steered(sign)`: sign -> a function chats -> a `with`
    block that turns the LoRA on for those chats (what Evaluator.score takes). Call unload_saved afterwards to put
    back the base model. `tokenizer` is unused: every method's load_saved takes the same first three arguments."""
    saved = torch.load(current_names(path), map_location="cpu", weights_only=False)
    run = current_names(saved["settings"])
    lora = RankOneLoRA(model, layers=run["LORA_LAYERS"], alpha=run["LORA_ALPHA"], at=run.get("LORA_AT", "down_proj"))
    lora.load_weights(saved["lora"])
    if alpha is not None:
        lora.set_alpha(alpha)
    return lambda sign: lambda chats: lora.on(sign=sign)


def unload_saved(model):
    """Remove the saved LoRA so the next method or rerun starts from the base model."""
    remove_lora_layers(model)
