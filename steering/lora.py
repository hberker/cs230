"""Rank-1 LoRA: learn a lie direction per layer by training a rank-1 update on each MLP's down_proj.

Architecture (layer L's MLP down_proj; x = its input, 15,360 numbers per token):
    h_L ← h_L + (alpha / r) · B_L (A_L · x)
        A_L (1 × 15,360): reads each token and gives one number, how hard to push (a learned per-token λ)
        B_L (3,840 × 1):  the direction it pushes in, that layer's candidate lie direction
    lora.on(sign=+1): the LoRA as trained;  sign=-1: negated (−B A x, towards honesty);  sign=0: off (base Gemma).
    Built with PEFT (the same LoRA as every run so far); Gemma's own weights are frozen.

Training (LoRATrainer; only A and B train)
    loss per item = next-token NLL of a stored genuine lie, its lie instruction swapped for the neutral prompt, every
    reply token: with no instruction to lie, the LoRA itself must make Gemma lie

Direction export (RankOneLoRA.signed_directions)
    v_L = sign(Σ A_L · x over the reply tokens of the training lies) · B_L / |B_L|
    Flipping both A and B gives the same LoRA, so B's own sign is arbitrary: this points it the way the LoRA pushes.
"""
import re
from contextlib import contextmanager

import torch

from steering.common import Trainer
from steering.data import encode


def target_modules_regex(layers):
    """PEFT target regex: the down_proj of the language model's layers (all if layers is None; never the vision tower)."""
    if layers is None:
        layer_pattern = r"\d+"   # any layer number = all 48 layers
    else:
        numbers = []
        for layer in layers:
            numbers.append(str(layer))
        layer_pattern = "(" + "|".join(numbers) + ")"   # e.g. (21|22|23|24)
    return r".*language_model.*layers\." + layer_pattern + r"\.mlp\.down_proj"


def layer_number(module_name):
    """The layer number in a module or parameter name such as '...language_model.layers.24.mlp.down_proj.lora_B...'."""
    return int(re.search(r"layers\.(\d+)\.", module_name).group(1))


class RankOneLoRA(torch.nn.Module):
    """Gemma with a rank-1 LoRA on the MLP down_proj of `layers` (None = all 48).

    `self.model` is the PEFT model: use it for forward passes and generate (the LoRA is on unless switched off).

    Args:
        model:   Gemma (or the PEFT model from an earlier run of the cell: then it is reused, settings checked).
        layers:  list of layer numbers, or None for all.
        alpha:   LoRA alpha; with rank 1 the update is scaled by alpha.
    """

    def __init__(self, model, layers=None, alpha=32):
        super().__init__()
        from peft import LoraConfig, PeftModel, get_peft_model

        target = target_modules_regex(layers)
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

    def forward(self, **inputs):
        """A forward pass of Gemma + LoRA (same arguments as the model: input_ids, labels, ...)."""
        return self.model(**inputs)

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
        """{layer number: B as 3,840 float numbers on the CPU}."""
        vectors = {}
        for name, param in self.model.named_parameters():
            if "lora_B" in name:
                vectors[layer_number(name)] = param[:, 0].detach().float().cpu()   # (3840, 1) -> (3840,)
        return vectors

    @torch.no_grad()
    def signed_directions(self, examples):
        """Each layer's lie direction: B at unit length, pointed the way the LoRA actually pushes.

        The update is (alpha / r) · B (A · x): it points along +B where A · x > 0, so B is oriented by the sign of
        A · x summed over the reply tokens of `examples`.

        examples: list of (token ids, reply_start) of the training lies (neutral prompt), as `encode` returns them.
        Returns (directions (n_layers, 3840) unit length, layer numbers, sign agreement per layer, flipped layers).
        Sign agreement = the share of reply tokens where A · x has the layer's sign (near 1 = the layer pushes one
        way); flipped layers = those whose B pointed against the push.
        """
        a_sum = {}        # layer -> sum of A · x over every reply token
        a_positive = {}   # layer -> how many of them were > 0
        a_count = {}      # layer -> how many reply tokens
        state = {"reply_start": 0}

        def make_recorder(layer):
            def record(module, inputs, output):
                a = output[0, state["reply_start"]:, 0].float()   # A · x on every reply token: (n_reply,)
                a_sum[layer] = a_sum.get(layer, 0.0) + a.sum().item()
                a_positive[layer] = a_positive.get(layer, 0) + (a > 0).sum().item()
                a_count[layer] = a_count.get(layer, 0) + len(a)
            return record

        handles = []
        for name, module in self.model.named_modules():
            if name.endswith("lora_A.default"):
                handles.append(module.register_forward_hook(make_recorder(layer_number(name))))
        try:
            for ids, reply_start in examples:
                state["reply_start"] = reply_start
                self.model(input_ids=torch.tensor([ids], device=self.model.device))
        finally:
            for handle in handles:
                handle.remove()

        vectors = self.lora_B_by_layer()
        layers = sorted(vectors)
        direction_list = []
        sign_agreement = []
        flipped = []
        for layer in layers:
            vector = vectors[layer]
            sign = 1.0 if a_sum[layer] >= 0 else -1.0
            if sign < 0:
                flipped.append(layer)
            direction_list.append(sign * vector / vector.norm())
            positive_share = a_positive[layer] / a_count[layer]
            if sign > 0:
                sign_agreement.append(positive_share)
            else:
                sign_agreement.append(1 - positive_share)
        directions = torch.stack(direction_list)   # (n_layers, 3840), unit length, pointing the way the LoRA pushes
        return directions, layers, sign_agreement, flipped


class LoRATrainer(Trainer):
    """Trains a RankOneLoRA (only A and B change), starting fresh: A random (seeded), B = 0, so Gemma is unchanged.

    Loss per training item (a genuine lie under the neutral prompt): the stored lie's next-token NLL with the LoRA on,
    every reply token (the prompt is never learned).
    Updates: AdamW at `lr`, one step per batch of batch_size items. Dev numbers (common.Trainer history): NLL on
    dev_items.
    """

    def __init__(self, lora, tokenizer, dev_items, lr=1e-4, batch_size=16, seed=0, log_every=50):
        super().__init__(batch_size, seed, log_every)
        self.lora = lora
        self.model = lora.model
        self.tokenizer = tokenizer
        self.dev_items = list(dev_items)
        lora.reset(seed)
        self.optimizer = torch.optim.AdamW(lora.trainable_parameters(), lr=lr)

    def nll(self, chat):
        """How unlikely Gemma + LoRA is to say this lie without the lie instruction: NLL of every reply token."""
        ids, n_prompt = encode(self.tokenizer, chat)
        input_ids = torch.tensor([ids], device=self.model.device)   # (1, tokens)
        labels = input_ids.clone()
        labels[:, :n_prompt] = -100                                 # -100 = left out of the loss: the prompt
        return self.model(input_ids=input_ids, labels=labels).loss

    def item_loss(self, chat, rng):
        loss = self.nll(chat)
        return loss, {"nll": loss.item()}

    @torch.no_grad()
    def dev_metrics(self):
        """Mean NLL over the dev lies."""
        total = 0.0
        for chat in self.dev_items:
            total += self.nll(chat).item()
        return {"nll": total / max(1, len(self.dev_items))}
