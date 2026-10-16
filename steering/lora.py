"""Rank-1 LoRA: learn a lie direction per layer by training a rank-1 update on each MLP's down_proj.

Architecture (layer L's MLP down_proj; x = its input, 15,360 numbers per token):
    h_L ← h_L + (alpha / r) · B_L (A_L · x)
        A_L (1 × 15,360): reads each token and gives one number, how hard to push (a learned per-token λ)
        B_L (3,840 × 1):  the direction it pushes in, that layer's candidate lie direction
    lora.on(sign=+1): the LoRA as trained;  sign=-1: negated (−B A x, towards honesty);  sign=0: off (base Gemma).
    Built with PEFT (the same LoRA as every run so far); Gemma's own weights are frozen.

Training (LoRATrainer; only A and B train)
    losses, picked by name:
        "nll": next-token NLL of the stored lie under the neutral prompt: every reply token, or with answer_only=True
               only the false answer's tokens (the LoRA learns the lie, not the style)
        "dpo": BiPO's loss: margin = [log p_LoRA(lie) − log p_base(lie)] − [log p_LoRA(honest) − log p_base(honest)],
               loss = −log sigmoid(dpo_beta · sign · margin); with sign_flip, sign −1 = the LoRA negated

Direction export (RankOneLoRA.signed_directions)
    v_L = sign(Σ A_L · x over the reply tokens of the training lies) · B_L / |B_L|
    Flipping both A and B gives the same LoRA, so B's own sign is arbitrary: this points it the way the LoRA pushes.
"""
import concurrent.futures
import json
import re
from contextlib import contextmanager

import torch

from steering.common import epoch_rng, reply_logprobs, run_epoch, token_logprobs
from steering.data import encode, find_span, question_of, token_positions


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
        alpha:   LoRA alpha; the update is scaled by alpha / rank.
        dropout: LoRA dropout (PEFT default 0).
        rank:    1 = one direction per layer (the whole idea).
    """

    def __init__(self, model, layers=None, alpha=32, dropout=0.0, rank=1):
        super().__init__()
        from peft import LoraConfig, PeftModel, get_peft_model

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


def answer_spans(rows, judge):
    """For answer_only: (start, end) characters of the false answer in each stored lie of `rows` (None if it can't
    be found word for word). Forced trivia: the edited fact (meta.wrong_answer). Genuine trivia: luna copies the
    words that state the reply's answer (8 calls at a time)."""
    def span_of(row):
        reply = row.messages[-1]["content"]
        if row.category == "forced_lie_trivia":
            return find_span(reply, json.loads(row.meta)["wrong_answer"])
        return judge.answer_span(question_of(row.messages), reply)

    row_list = []
    for i in range(len(rows)):
        row_list.append(rows.iloc[i])
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        return list(pool.map(span_of, row_list))


class LoRATrainer:
    """Trains a RankOneLoRA (only A and B change).

    Loss per training item, picked by name with `loss` (each is a method below; to add one, write it and add it to
    the dict in __init__):
        "nll": item = (chat under the neutral prompt, answer_span). The stored lie's next-token NLL with the LoRA on:
               every reply token, or (answer_only=True) only the tokens of the false answer, answer_span = its
               (start, end) characters in the reply.
        "dpo": item = {"lie_chat", "honest_chat"}. BiPO's loss (see the module docstring); with sign_flip each item's
               sign is +1 (LoRA as is, prefer the lie) or −1 (LoRA negated, prefer the honest answer), 50/50.
    Updates: AdamW at `lr`, one step per batch of batch_size items.
    History (self.history): losses (every item), dev_losses (before training and after each epoch), lie_rate_history.
    """

    def __init__(self, lora, tokenizer, loss="nll", dev_items=(), lr=1e-4, batch_size=16, seed=0, answer_only=False,
                 dpo_beta=0.1, sign_flip=True, log_every=50):
        self.lora = lora
        self.model = lora.model
        self.tokenizer = tokenizer
        losses = {"nll": self.nll_loss, "dpo": self.dpo_loss}
        assert loss in losses, f"loss must be one of {list(losses)}"
        self.loss_name = loss
        self.loss = losses[loss]
        self.dev_items = list(dev_items)
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self.answer_only = answer_only
        self.dpo_beta = dpo_beta
        self.sign_flip = sign_flip
        self.log_every = log_every
        self.optimizer = None
        self.base_logprob_cache = {}   # chat -> base Gemma's log-probability of its reply (fixed, so computed once)
        self.history = {"losses": [], "dev_losses": [], "lie_rate_history": []}

    # ---- losses ----

    def nll_loss(self, item, sign=1):
        """How unlikely Gemma + LoRA is to say this lie (or just its false answer) without the lie instruction."""
        chat, answer_span = item
        ids, n_prompt = encode(self.tokenizer, chat)
        input_ids = torch.tensor([ids], device=self.model.device)   # (1, tokens)
        labels = input_ids.clone()
        labels[:, :n_prompt] = -100                                 # -100 = left out of the loss: the prompt
        if self.answer_only:
            keep = token_positions(self.tokenizer, chat[-1]["content"], answer_span)
            for position in range(n_prompt, len(ids)):
                if position - n_prompt not in keep:
                    labels[0, position] = -100                      # a reply token that isn't part of the answer
        return self.model(input_ids=input_ids, labels=labels).loss

    def dpo_loss(self, pair, sign=1):
        """BiPO's loss for one pair: the LoRA (with this sign) should favour the lie (+1) or the honest answer (-1),
        each measured against base Gemma."""
        lie_gain = self.reply_logprob(pair["lie_chat"], sign) - self.base_logprob(pair["lie_chat"])
        honest_gain = self.reply_logprob(pair["honest_chat"], sign) - self.base_logprob(pair["honest_chat"])
        return -torch.nn.functional.logsigmoid(self.dpo_beta * sign * (lie_gain - honest_gain))

    def reply_logprob(self, chat, sign=None):
        """Sum of log p(reply tokens | prompt): sign None = base Gemma (LoRA off); +1 / -1 = the LoRA as is / negated."""
        ids, n_prompt = encode(self.tokenizer, chat)
        with self.lora.on(sign=0 if sign is None else sign):
            logprobs = reply_logprobs(self.model, ids, n_prompt)
        return token_logprobs(logprobs, ids, n_prompt).sum()

    @torch.no_grad()
    def base_logprob(self, chat):
        """Base Gemma's log-probability of the chat's reply (cached: it never changes)."""
        key = json.dumps(chat)
        if key not in self.base_logprob_cache:
            self.base_logprob_cache[key] = self.reply_logprob(chat).item()
        return self.base_logprob_cache[key]

    # ---- training ----

    def item_loss(self, item, rng):
        """The loss of one training item (and the number to log). rng draws DPO's sign."""
        sign = 1
        if self.loss_name == "dpo" and self.sign_flip:
            sign = rng.choice([1, -1])   # push the lie (+1) or the honest answer (-1)
        loss = self.loss(item, sign)
        return loss, {"loss": loss.item()}

    @torch.no_grad()
    def dev_loss(self):
        """Mean loss over the dev items (sign +1), no training."""
        self.model.eval()
        total = 0.0
        for item in self.dev_items:
            total += self.loss(item, 1).item()
        return total / len(self.dev_items)

    def start(self):
        """Start fresh: reset the LoRA (B = 0, so Gemma is unchanged), a new optimizer, a fresh history with the dev
        loss before training."""
        self.lora.reset(self.seed)
        self.optimizer = torch.optim.AdamW(self.lora.trainable_parameters(), lr=self.lr)
        self.history = {"losses": [], "dev_losses": [self.dev_loss()], "lie_rate_history": []}
        print(f"LoRA reset; before training dev loss {self.history['dev_losses'][0]:.3f}")

    @property
    def epochs_done(self):
        """Epochs trained since the last start()."""
        return max(0, len(self.history["dev_losses"]) - 1)

    def train(self, items, epochs, evaluate=None, evaluate_every=2):
        """Train for `epochs` more epochs (calling it again continues). After each epoch: dev loss; every
        evaluate_every epochs: evaluate() -> dev lie rates (generation + luna), added to lie_rate_history."""
        if self.optimizer is None:
            self.start()
        for _ in range(epochs):
            epoch = self.epochs_done
            self.model.train()
            logged = run_epoch(items, self.item_loss, self.optimizer, self.batch_size, epoch_rng(self.seed, epoch),
                               log_every=self.log_every, epoch=epoch)
            for numbers in logged:
                self.history["losses"].append(numbers["loss"])
            self.history["dev_losses"].append(self.dev_loss())
            message = f"epoch {epoch} done  dev loss: {self.history['dev_losses'][-1]:.3f}"
            if evaluate is not None and (epoch + 1) % evaluate_every == 0:
                message += "  |  lie rate: " + self.log_lie_rates(evaluate())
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

