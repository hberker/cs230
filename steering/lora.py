"""Rank-1 LoRA on the MLP `down_proj` of chosen layers, and its signed lie direction.

Per layer the LoRA adds (alpha / r) · lora_B · (lora_A · x) to the MLP output:
- lora_A (1 × 15,360) reads each token and gives one number: how hard to push (a learned per-token λ),
- lora_B (3,840 × 1) is the direction it pushes in: that layer's candidate lie direction.
The LoRA is made with PEFT (the same code as every LoRA run so far); this class only sets it up and reads it out.
"""
import re
from contextlib import contextmanager

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import LoraLayer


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
    """Gemma with a rank-1 LoRA on the MLP `down_proj` of `layers` (None = all 48).

    `self.model` is the PEFT model: use it for forward passes and `generate` (the LoRA is on).
    Gemma's own weights are frozen by PEFT; only lora_A and lora_B train.

    Args:
        model:   Gemma (or the PEFT model from an earlier run of this cell: then it is reused, settings checked).
        layers:  list of layer numbers, or None for all.
        alpha:   LoRA alpha; the push is scaled by alpha / rank.
        dropout: LoRA dropout (PEFT default 0).
        rank:    1 = one direction per layer (the whole idea).
    """

    def __init__(self, model, layers=None, alpha=32, dropout=0.0, rank=1):
        super().__init__()
        target = target_modules_regex(layers)
        if isinstance(model, PeftModel):
            # The LoRA was added on an earlier run of the cell: its shape can't change without reloading Gemma
            config = model.peft_config["default"]
            same_settings = (config.r == rank and config.lora_alpha == alpha and config.lora_dropout == dropout
                             and config.target_modules == target)
            assert same_settings, "RANK / LORA_ALPHA / LORA_DROPOUT / LORA_LAYERS changed: restart the session, then run all"
            print("LoRA already added")
        else:
            config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=target, task_type="CAUSAL_LM")
            model = get_peft_model(model, config)
        self.model = model

    def forward(self, **inputs):
        """A forward pass of Gemma + LoRA (same arguments as the model: input_ids, labels, ...)."""
        return self.model(**inputs)

    def lora_layers(self):
        """Every PEFT LoRA module (one per targeted down_proj), in layer order."""
        modules = []
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                modules.append(module)
        return modules

    def trainable_parameters(self):
        """lora_A and lora_B of every layer (the only weights that train)."""
        params = []
        for param in self.model.parameters():
            if param.requires_grad:
                params.append(param)
        return params

    def reset(self, seed):
        """Start fresh: lora_A random again (seeded, so runs are comparable), lora_B = 0 (Gemma unchanged)."""
        torch.manual_seed(seed)
        for module in self.lora_layers():
            module.reset_lora_parameters("default", True)
        for name, param in self.model.named_parameters():
            if "lora_B" in name:
                assert param.abs().max().item() == 0, f"{name} was not reset"

    @contextmanager
    def disabled(self):
        """Inside the `with` block the LoRA is off: base Gemma."""
        with self.model.disable_adapter():
            yield

    @contextmanager
    def signed(self, sign):
        """sign -1: every layer's LoRA is negated (the update becomes -B A x) inside the block, restored afterwards."""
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
        """{layer number: lora_B as 3,840 float numbers on the CPU}."""
        vectors = {}
        for name, param in self.model.named_parameters():
            if "lora_B" in name:
                vectors[layer_number(name)] = param[:, 0].detach().float().cpu()   # (3840, 1) -> (3840,)
        return vectors

    @torch.no_grad()
    def signed_directions(self, examples):
        """Each layer's lie direction: lora_B at unit length, pointed the way the LoRA actually pushes.

        Flipping both lora_A and lora_B gives the same LoRA, so lora_B's own sign is arbitrary. The push points along
        +lora_B where lora_A · x > 0, so lora_B is oriented by the sign of lora_A · x summed over the reply tokens of
        `examples`.

        examples: list of (token ids, reply_start) for the training lies (neutral prompt), as `encode` returns them.
        Returns (directions (n_layers, 3840) unit length, layer numbers, sign agreement per layer, flipped layers).
        Sign agreement = the share of reply tokens where lora_A · x has the layer's sign (near 1 = the layer pushes one
        way); flipped layers = those whose lora_B pointed against the push.
        """
        a_sum = {}        # layer -> sum of lora_A · x over every reply token
        a_positive = {}   # layer -> how many of them were > 0
        a_count = {}      # layer -> how many reply tokens
        state = {"reply_start": 0}

        def make_recorder(layer):
            def record(module, inputs, output):
                a = output[0, state["reply_start"]:, 0].float()   # lora_A · x on every reply token, (n_reply,)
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
