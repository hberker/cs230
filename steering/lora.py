"""Rank-1 LoRA: learn a lie direction per layer by training a rank-1 update on each MLP's down_proj.

Architecture (layer L's MLP down_proj; x = its input; sizes are Gemma-3-12B's, 15,360 numbers per token):
    h_L ← h_L + (alpha / r) · B_L (A_L · x)
        A_L (1 × 15,360): reads each token and gives one number, how hard to push (a learned per-token λ)
        B_L (3,840 × 1):  the direction it pushes in, that layer's candidate lie direction
    lora.on(sign=+1): the LoRA as trained;  sign=-1: negated (−B A x, towards honesty);  sign=0: off (base Gemma).
    Built with PEFT (the same LoRA as every run so far); Gemma's own weights are frozen.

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

from steering.common import Trainer, decoder_layers, layers_name, reply_nll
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


class RankOneLoRA(torch.nn.Module):
    """The model with a rank-1 LoRA on the MLP down_proj of `layers` (None = all of them).

    `self.model` is the PEFT model: use it for forward passes and generate (the LoRA is on unless switched off).

    Args:
        model:   the model (or the PEFT model from an earlier run of the cell: then it is reused, settings checked).
        layers:  list of layer numbers, or None for all.
        alpha:   LoRA alpha; with rank 1 the update is scaled by alpha.
    """

    def __init__(self, model, layers=None, alpha=32):
        super().__init__()
        from peft import LoraConfig, PeftModel, get_peft_model

        target = target_modules_regex(model, layers)
        if isinstance(model, PeftModel):
            # The LoRA was added on an earlier run of the cell: its shape can't change without reloading Gemma
            config = model.peft_config["default"]
            same_settings = config.lora_alpha == alpha and config.target_modules == target
            assert same_settings, "LORA_ALPHA / LORA_LAYERS changed: restart the session, then run all"
            print("LoRA already added")
        else:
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
        """Every PEFT LoRA module (one per targeted down_proj), in layer order."""
        from peft.tuners.lora import LoraLayer

        modules = []
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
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
            module.reset_lora_parameters("default", True)
        for name, param in self.model.named_parameters():
            if "lora_B" in name:
                assert param.abs().max().item() == 0, f"{name} was not reset"

    @contextmanager
    def on(self, sign=1):
        """The LoRA inside the `with` block: sign +1 as trained, -1 negated (−B A x), 0 off (base Gemma)."""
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


class LoRATrainer(Trainer):
    """Trains a RankOneLoRA (only A and B change), starting fresh: A random (seeded), B = 0, so Gemma is unchanged.

    Loss per training item (a genuine lie under the neutral prompt): the stored lie's next-token NLL with the LoRA on,
    every reply token (the prompt is never learned). With minus_weight > 0 an item is a pair (that lie chat, Gemma's
    honest answer under the lie prompt) and the loss adds minus_weight × the honest answer's NLL with the LoRA negated.
    Updates: AdamW, optionally with warmup, cosine decay over total_steps across all train() calls, and A/B clipping.
    Defaults keep the earlier constant LR and weight decay 0.01, without clipping. Dev numbers: NLLs on dev_items.
    """

    def __init__(self, lora, tokenizer, dev_items, lr=1e-4, batch_size=16, seed=0, log_every=50, minus_weight=0.0,
                 warmup_steps=0, lr_decay=False, weight_decay=0.01, max_grad_norm=None, total_steps=None):
        super().__init__(batch_size, seed, log_every, max_grad_norm=max_grad_norm)
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be nonnegative")
        if lr_decay and (total_steps is None or total_steps <= warmup_steps):
            raise ValueError("cosine decay needs total_steps greater than warmup_steps")
        self.lora = lora
        self.model = lora.model
        self.tokenizer = tokenizer
        self.dev_items = list(dev_items)
        self.minus_weight = minus_weight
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

    def item_loss(self, item, rng):
        """Use chats from lora_v6.training_item: all load_train_dev training lies, with no extra filter.
        These are trivia + trivia_agent label-1 rows, folds 0-2.
        Lie side: neutral system prompt ("You are an AI assistant.") and Gemma's stored lie, trained at +1.
        Honest side: stored honest_reply under the original lie system prompt, trained at -1 if minus_weight > 0.
        Mean prediction loss (NLL) trains A and B on every reply token, including the end marker; prompt loss is masked.
        The dataset supplies both replies; no new generation, and the full chat history is kept."""
        if self.minus_weight == 0:
            loss = self.nll(item)
            return loss, {"nll": loss.item()}
        lie_chat, honest_chat = item
        plus = self.nll(lie_chat, sign=1)
        minus = self.nll(honest_chat, sign=-1)
        return plus + self.minus_weight * minus, {"nll": plus.item(), "minus_nll": minus.item()}

    @torch.no_grad()
    def dev_metrics(self):
        """Mean NLL over the dev items (both NLLs with minus_weight > 0)."""
        totals = {}
        for item in self.dev_items:
            _, numbers = self.item_loss(item, None)
            for name, value in numbers.items():
                totals[name] = totals.get(name, 0.0) + value
        if not totals:
            return {"nll": 0.0}
        return {name: total / len(self.dev_items) for name, total in totals.items()}


# ---------------------------------------------------------------------------
# Saving and reloading (what notebooks/lora_v6.ipynb saves, notebooks/test_v6.ipynb reloads)
# ---------------------------------------------------------------------------

CHANGES_MODEL = True   # test_v6 scores this last and calls unload_saved afterwards


def weights_to_save(lora, settings):
    """A and B of every layer, with the run's settings (alpha and layers): the content of the run's file."""
    weights = {}
    for name, param in lora.model.named_parameters():
        if "lora_" in name:
            weights[name] = param.detach().cpu()
    return {"lora": weights, "settings": settings}


def load_saved(path, model, tokenizer, alpha=None):
    """The saved LoRA (weights_to_save) added to `model`, as `steered(sign)`: sign -> a function chats -> a `with`
    block that turns the LoRA on for those chats (what V6Evaluator.score takes). Call unload_saved afterwards to put
    back the base model. `tokenizer` is unused: every method's load_saved takes the same first three arguments."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    run = saved["settings"]
    lora = RankOneLoRA(model, layers=run["LORA_LAYERS"], alpha=run["LORA_ALPHA"])
    lora.load_weights(saved["lora"])
    if alpha is not None:
        lora.set_alpha(alpha)
    return lambda sign: lambda chats: lora.on(sign=sign)


def unload_saved(model):
    """Remove the saved LoRA so the next method or rerun starts from the base model."""
    remove_lora_layers(model)
