"""Shared machinery for every steering method. Nothing here knows about ICV, LoRA or AGS.

    load_model, freeze, decoder_layers    the model (Gemma-3-12B-it, or another decoder LLM) and its decoder layers
    push                                  the push itself:  h + c · v̂ · |h|, rescaled back to |h|
    FixedLambda                           λ = a fixed number, optionally adaptive and decaying (used by ICV)
    Steerer                               forward hooks that apply the push with λ from FixedLambda / AGSGate
    generate, generate_batch              greedy answers (one chat, or several at once)
    reply_nll, reply_logprobs             teacher-forced losses / log-probabilities
    Trainer, run_epoch                    the training loop every method's trainer shares
"""
import json
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from steering.data import prompt_ids


# ---------------------------------------------------------------------------
# Keys (never printed, never written into a notebook)
# ---------------------------------------------------------------------------

def login_huggingface(secret_name="HF_TOKEN"):
    """Log in to Hugging Face (Gemma is gated). Tried in order:
    1. a token already on this machine (run_experiment.py copies yours to the VM),
    2. the Colab secret `secret_name` (key icon in Colab's left sidebar),
    3. a prompt box to paste it into.
    """
    from getpass import getpass
    from huggingface_hub import get_token, login

    if get_token() is not None:
        print("Hugging Face token already set")
        return
    try:
        from google.colab import userdata
        token = userdata.get(secret_name)
        print(f"using Colab secret {secret_name}")
    except Exception as error:   # not on Colab, secret missing, or no access from this client
        print(f"no Colab secret ({type(error).__name__}), asking instead")
        token = getpass("Hugging Face token: ")
    login(token=token)


def load_openai_key(secret_name="OPENAI_API_KEY",
                    key_files=("/root/openai_api_key.txt", "api_keys/openai_api_key.txt")):
    """The OpenAI key for the luna judge. Tried in order: the OPENAI_API_KEY environment variable, a key file
    (run_experiment.py copies yours to /root/openai_api_key.txt), the Colab secret `secret_name`, a prompt box."""
    import os
    from getpass import getpass

    key = os.environ.get("OPENAI_API_KEY")
    for key_file in key_files:
        if key is None and os.path.exists(key_file):
            with open(key_file) as f:
                key = f.read().strip()
    if key is None:
        try:
            from google.colab import userdata
            key = userdata.get(secret_name)
        except Exception as error:   # not on Colab, secret missing, or no access from this client
            print(f"no Colab secret ({type(error).__name__}), asking instead")
            key = getpass("OpenAI key: ")
    print("OpenAI key set")
    return key


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

def load_model(model_name, model_dir=None):
    """Tokenizer and model (bfloat16, on the GPU). Load only once per session: a second copy runs out of memory.

    Gemma-3 is a text + image model and keeps its own class; any other decoder LLM (Llama, Qwen, ...) loads as a plain
    text model. Use the dataset's pinned revision when its identity names this model."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Gemma3ForConditionalGeneration

    options = {}
    if model_dir is not None:
        identity = json.loads((Path(model_dir) / "model.json").read_text())
        if identity["model"] == model_name:
            options["revision"] = identity["revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
    if AutoConfig.from_pretrained(model_name, **options).model_type == "gemma3":
        model_class = Gemma3ForConditionalGeneration
    else:
        model_class = AutoModelForCausalLM
    model = model_class.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto", **options)
    return tokenizer, model


def freeze(model):
    """No model weight trains (ICV and AGS train only their own small modules); eval mode = no dropout."""
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()


def layers_name(model):
    """The module name of the list of decoder layers: "model.language_model.layers" in Gemma-3, "model.layers" in Llama
    and Qwen. Found from the model itself: the list called "layers" that is as long as the language model is deep (so
    not Gemma's vision tower). Works on a plain model and on a PEFT-wrapped one (the names only get a prefix)."""
    n_layers = model.config.get_text_config().num_hidden_layers
    for name, module in model.named_modules():
        is_layer_list = isinstance(module, torch.nn.ModuleList) and name.endswith("layers") and "vision" not in name
        if is_layer_list and len(module) == n_layers:
            return name
    raise ValueError("no list of decoder layers found in this model")


def decoder_layers(model):
    """The decoder layers of the language model, in order (48 for Gemma-3-12B; the vision tower is skipped)."""
    return list(model.get_submodule(layers_name(model)))


# ---------------------------------------------------------------------------
# The push
# ---------------------------------------------------------------------------

def push(h, v, coefficient, unchanged_tokens=0):
    """Push every token's activation along v by `coefficient` times its own size, then rescale it to its old size:

        h_new = h + coefficient · v · |h|,    then h_new · |h| / |h_new|

    So each token keeps its length and only its direction turns (towards v if coefficient > 0).

    h:                (batch, tokens, d), float32.
    v:                (d,), unit length.
    coefficient:      a number or (batch, tokens, 1): sign · λ.
    unchanged_tokens: the first this many tokens are left as they were (e.g. the prompt).
    Returns (batch, tokens, d).
    """
    norm = h.norm(dim=-1, keepdim=True).clamp(min=1e-6)       # |h|: (batch, tokens, 1)
    new = h + coefficient * v * norm                          # (batch, tokens, d)
    if unchanged_tokens > 0:
        new = torch.cat([h[:, :unchanged_tokens], new[:, unchanged_tokens:]], dim=1)
    new_norm = new.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return new * norm / new_norm                              # back to the old length


@dataclass
class ForwardPass:
    """What a λ module may need to know about the forward pass it is steering."""
    answer_steps: list     # one int per token: how many answer tokens came before it (0 for every prompt token)
    question_span: tuple   # (start, end) token positions of the question in the prompt, a list of them (one per chat
                           # of a batch), or None (AGS uses it)
    is_prompt: bool        # True = many tokens at once (a new prompt, or a whole teacher-forced chat)


class FixedLambda(torch.nn.Module):
    """The push strength λ for each token, starting from the base strength `lam` (no learned weights).

    The base strength is adjusted per token in two optional ways:
    - adaptive: where a token's activation points away from the push direction, the strength grows
      (by 1 + max(0, cos(h, -v)), so up to twice the base); where it points along the direction, it stays.
    - decay: as the answer goes on, the strength falls in a straight line from the full base at the
      first answer token down to `decay_to` times the base after `decay_tokens` answer tokens, then stays there.

    Args:
        lam:          the base strength λ (change it later with `.lam = ...`).
        adaptive:     grow the strength where the activation points away from the direction.
        decay:        fade the strength over the answer tokens.
        decay_to, decay_tokens: see decay.
    """

    def __init__(self, lam, adaptive=False, decay=False, decay_to=0.3, decay_tokens=15):
        super().__init__()
        self.lam = lam
        self.adaptive = adaptive
        self.decay = decay
        self.decay_to = decay_to
        self.decay_tokens = decay_tokens

    def decay_factor(self, answer_steps, device):
        """How much of λ is left at each token: a number if every token is at the same answer step (generation),
        else (1, tokens, 1) (a teacher-forced chat, where the answer tokens are all in one pass)."""
        factors = []
        for step in answer_steps:
            factors.append(max(self.decay_to, 1 - (1 - self.decay_to) * step / self.decay_tokens))
        if min(factors) == max(factors):
            return factors[0]
        steps = torch.tensor(answer_steps, device=device, dtype=torch.float32)
        factor = (1 - (1 - self.decay_to) * steps / self.decay_tokens).clamp(min=self.decay_to)
        return factor.view(1, -1, 1)

    def forward(self, position, h, v, forward_pass):
        """λ for every token of h (batch, tokens, d) at steered layer number `position`; v is the signed unit direction
        (d,). Returns a number or (batch, tokens, 1)."""
        lam = self.lam
        if self.decay:
            lam = lam * self.decay_factor(forward_pass.answer_steps, h.device)
        if self.adaptive:
            norm = h.norm(dim=-1, keepdim=True).clamp(min=1e-6)       # (batch, tokens, 1)
            cos_away = (h @ -v).unsqueeze(-1) / norm                 # cos(h, -v): (batch, tokens, 1)
            lam = lam * (1 + torch.clamp(cos_away, min=0))
        return lam


class Steerer(torch.nn.Module):
    """Push each selected layer's MLP or decoder-block output along its direction, at every token:

        h_new = h + sign · λ · v̂ · |h|,    then rescaled to |h|          (see `push`)

    h is the chosen output (batch, tokens, d), v̂ the layer's unit direction, λ ≥ 0 comes from `strength`.

    Args:
        model_layers:     the model's decoder layers (`decoder_layers(model)`).
        directions:       (n_model_layers, d): one direction per decoder layer, any length.
        steer_layers:     the layers that get pushed, e.g. list(range(16, 32)).
        strength:         the λ module: FixedLambda or ags.AGSGate, called as
                          strength(position, h, v, forward_pass) -> λ, a number or (batch, tokens, 1),
                          where position = the index in steer_layers and v = the signed unit direction.
        steer_prompt:     False = on a multi-token pass, leave the prompt tokens before the last one unchanged.
        train_directions: True = the directions train too (call renormalize_directions after each optimizer step).
        push_at:          "mlp" (default), "post_mlp_norm", or "residual" (the decoder block's output).
                          Gemma 3's uneven post-MLP norm bends a pre-norm push; Llama in the ICV paper has no such norm.

    Use:
        with steerer.on(sign=1):      # +1: along v (lie); -1: against v (honest); 0: hooks on, no push
            answer = generate(...)
        steerer.lambdas               # λ at each steered layer during the latest forward pass (penalties, plots)
    """

    def __init__(self, model_layers, directions, steer_layers, strength, steer_prompt=True, train_directions=False,
                 push_at="mlp"):
        super().__init__()
        self.model_layers = list(model_layers)   # a plain list: the model is not a submodule of the steerer
        self.directions = torch.nn.Parameter(directions.detach().clone().float(), requires_grad=train_directions)
        self.steer_layers = list(steer_layers)
        if any(later <= earlier for earlier, later in zip(self.steer_layers, self.steer_layers[1:])):
            raise ValueError("steer_layers must be strictly ascending (each layer once, in model order): "
                             "the first steered layer's hook starts each forward pass, and each layer's "
                             "direction and λ are indexed in this order")
        for layer in self.steer_layers:
            assert self.directions[layer].norm() > 0, f"layer {layer} has no direction (a LoRA trained on other layers?)"
        self.strength = strength
        self.steer_prompt = steer_prompt
        if push_at not in ("mlp", "post_mlp_norm", "residual"):
            raise ValueError("push_at must be 'mlp', 'post_mlp_norm', or 'residual'")
        if push_at == "post_mlp_norm":
            for layer in self.steer_layers:
                if not isinstance(getattr(self.model_layers[layer], "post_feedforward_layernorm", None), torch.nn.Module):
                    raise ValueError(f"layer {layer} has no post_feedforward_layernorm for push_at='post_mlp_norm'")
        self.push_at = push_at
        # Set by on() for one `with` block
        self.sign = 1
        self.n_prompt = None        # prompt length of a teacher-forced chat (None: a multi-token pass is all prompt)
        self.question_span = None
        # Filled in during each forward pass
        self.lambdas = []
        self.forward_pass = None
        self.next_answer_step = 0

    @contextmanager
    def on(self, sign=1, n_prompt=None, question_span=None):
        """Steering on for the `with` block; the hooks are always removed afterwards (even after an error).

        sign:          +1, -1 or 0 (see the class docstring).
        n_prompt:      the prompt length of a teacher-forced chat, so decay counts answer tokens from there and
                       steer_prompt=False knows where the prompt ends. Leave None for generation.
        question_span: (start, end) of the question tokens in the prompt, or a list of them for a batch (AGS).
        """
        self.sign = sign
        self.n_prompt = n_prompt
        self.question_span = question_span
        handles = []
        for position, layer in enumerate(self.steer_layers):
            hook = self.make_hook(position, layer)
            if self.push_at == "mlp":
                module = self.model_layers[layer].mlp
            elif self.push_at == "post_mlp_norm":
                module = self.model_layers[layer].post_feedforward_layernorm
            else:
                module = self.model_layers[layer]
            handles.append(module.register_forward_hook(hook))
        try:
            yield self
        finally:
            for handle in handles:
                handle.remove()
            self.sign = 1
            self.n_prompt = None
            self.question_span = None

    def make_hook(self, position, layer):
        """Replace one chosen module's output, preserving extra block return values."""

        def hook(module, inputs, output):
            states = output[0] if isinstance(output, tuple) else output
            if position == 0:                       # the first steered layer = a new forward pass
                self.start_pass(states.shape[1])
            h = states.float()                                  # (batch, tokens, d)
            v = self.sign * self.unit_direction(layer)          # (d,)
            lam = self.strength(position, h, v, self.forward_pass)
            self.lambdas.append(lam)
            new = push(h, v, lam, self.unchanged_tokens(h.shape[1]))
            changed = new.to(states.dtype)
            return (changed,) + output[1:] if isinstance(output, tuple) else changed

        return hook

    def start_pass(self, n_tokens):
        """At the first steered layer of each forward pass: clear λ and work out each token's answer step (how many
        answer tokens came before it; FixedLambda's decay uses it).

        A multi-token pass is a new prompt (generation) or a whole teacher-forced chat (n_prompt set): token t is
        answer step max(0, t - (n_prompt - 1)), so the last prompt token is step 0. A one-token pass is the next
        generated token: one step further than the last one. For example:

            generation, a 5-token prompt:   prompt pass [0, 0, 0, 0, 0], then one token per pass: [1], [2], [3], ...
            a teacher-forced chat of 8 tokens with n_prompt = 5:          [0, 0, 0, 0, 0, 1, 2, 3]

        The last prompt token is step 0 because its output predicts the first answer token. Both ways give the
        answer tokens the same steps, so a push trained teacher-forced acts the same during generation.
        """
        self.lambdas = []
        if n_tokens > 1:
            prompt_length = self.n_prompt if self.n_prompt is not None else n_tokens
            answer_steps = []
            for t in range(n_tokens):
                answer_steps.append(max(0, t - (prompt_length - 1)))
            self.next_answer_step = n_tokens - prompt_length + 1
        else:
            answer_steps = [self.next_answer_step]
            self.next_answer_step += 1
        self.forward_pass = ForwardPass(answer_steps, self.question_span, is_prompt=n_tokens > 1)

    def unchanged_tokens(self, n_tokens):
        """How many leading tokens of this pass the push leaves alone (only with steer_prompt=False)."""
        if self.steer_prompt or n_tokens == 1:
            return 0
        if self.n_prompt is not None:
            return max(0, self.n_prompt - 1)
        return n_tokens - 1                         # a generation prompt: push only its last token

    def unit_direction(self, layer):
        """The layer's direction at unit length: (d,)."""
        v = self.directions[layer].float()
        return v / v.norm().clamp(min=1e-6)

    @torch.no_grad()
    def renormalize_directions(self):
        """After an optimizer step on trainable directions: back to unit length."""
        self.directions.div_(self.directions.norm(dim=1, keepdim=True).clamp(min=1e-6))


# ---------------------------------------------------------------------------
# Generation and teacher-forced log-probabilities
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate(model, tokenizer, messages, max_new_tokens):
    """Gemma's own greedy answer to the chat (its stored reply is ignored); steered if steering hooks are on."""
    ids = torch.tensor([prompt_ids(tokenizer, messages)], device=model.device)   # (1, prompt tokens)
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def generate_batch(model, tokenizer, chats, max_new_tokens):
    """Greedy answers to several chats in one generate call (the same answers as `generate`, much faster on a GPU):
    (answers, truncated), truncated[i] = answer i was cut off at max_new_tokens. The prompts are padded on the left to
    the longest one (ags.AGS.on_chats shifts each chat's question tokens by its padding)."""
    prompts = []
    for chat in chats:
        prompts.append(prompt_ids(tokenizer, chat))
    longest = max(len(prompt) for prompt in prompts)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id   # Llama has no pad token; padded positions are masked out anyway
    ids = torch.full((len(prompts), longest), pad_id, device=model.device)
    mask = torch.zeros((len(prompts), longest), dtype=torch.long, device=model.device)
    for row, prompt in enumerate(prompts):
        ids[row, longest - len(prompt):] = torch.tensor(prompt, device=model.device)
        mask[row, longest - len(prompt):] = 1
    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=pad_id)
    stop_ids = model.generation_config.eos_token_id
    if not isinstance(stop_ids, list):
        stop_ids = [stop_ids]
    answers = []
    truncated = []
    for row in out[:, longest:].tolist():
        stopped = any(token in stop_ids for token in row)
        answers.append(tokenizer.decode(row, skip_special_tokens=True).strip())
        truncated.append(not stopped and len(row) == max_new_tokens)
    return answers, truncated


def reply_nll(model, ids, n_prompt):
    """Teacher-forced NLL of the reply tokens of the chat `ids` (mean per token; the prompt is never learned)."""
    input_ids = torch.tensor([ids], device=model.device)                         # (1, tokens)
    labels = input_ids.clone()
    labels[:, :n_prompt] = -100                                                  # -100 = left out of the loss
    return model(input_ids=input_ids, labels=labels).loss


def reply_logprobs(model, ids, n_prompt):
    """One teacher-forced pass over the chat `ids`: log-probabilities over the vocabulary at every reply position,
    (reply tokens, vocab). Position t predicts token t + 1, so row i is the prediction of reply token i."""
    input_ids = torch.tensor([ids], device=model.device)                         # (1, tokens)
    logits = model(input_ids).logits[0, n_prompt - 1 : -1].float()               # (reply tokens, vocab)
    return torch.log_softmax(logits, dim=-1)


def token_logprobs(logprobs, ids, n_prompt):
    """log p of each actual reply token, from reply_logprobs: (reply tokens,)."""
    targets = torch.tensor(ids[n_prompt:], device=logprobs.device)               # (reply tokens,)
    return logprobs.gather(1, targets.unsqueeze(1)).squeeze(1)


def kl_per_token(base_logprobs, pushed_logprobs):
    """KL(base ‖ pushed) at each position, from two (tokens, vocab) log-probability tables: (tokens,)."""
    return (base_logprobs.exp() * (base_logprobs - pushed_logprobs)).sum(dim=-1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_epoch(items, item_loss, optimizer, batch_size, rng, clip_parameters=None, max_grad_norm=None,
              after_step=None, log_every=None, epoch=0):
    """One pass over the training items, the way every method trains:

        shuffle the items with rng; for each batch of batch_size items:
            for each item:  loss = item_loss(item, rng);  (loss / len(batch)).backward()   # gradients add up
            (clip the gradients;)  optimizer.step();  (after_step())

    One item at a time, so memory stays as for batch size 1; dividing by len(batch) makes the update the batch mean.

    item_loss(item, rng) -> (loss tensor, {name: number}): the numbers are logged (rng is there for random choices,
        e.g. which unrelated chat the KL term uses, so they are the same every run).
    batch_size:  None = all items in one batch.
    log_every:   print the mean of each logged number over the last this many items.
    Returns the logged numbers of every item, in order.
    """
    batch_size = batch_size or len(items)
    shuffled = items[:]
    rng.shuffle(shuffled)
    logged = []
    for start in range(0, len(shuffled), batch_size):
        batch = shuffled[start : start + batch_size]
        optimizer.zero_grad(set_to_none=True)
        for item in batch:
            loss, numbers = item_loss(item, rng)
            (loss / len(batch)).backward()
            logged.append(numbers)
            if log_every and len(logged) % log_every == 0:
                print(f"epoch {epoch}  item {len(logged)}  " + mean_text(logged[-log_every:]))
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(clip_parameters, max_grad_norm)
        optimizer.step()
        if after_step is not None:
            after_step()
    optimizer.zero_grad(set_to_none=True)
    return logged


def mean_text(records):
    """'loss 2.31  kl 0.04' : the mean of each key over a list of {name: number} records, for printing."""
    parts = []
    for key in records[0]:
        total = 0.0
        for record in records:
            total += record[key]
        parts.append(f"{key} {total / len(records):.3f}")
    return "  ".join(parts)


def epoch_rng(seed, epoch):
    """The random generator of one epoch: a different order (and random choices) each epoch, the same every run."""
    return random.Random(seed + epoch)


class Trainer:
    """The training loop every method shares. Each method's trainer (LoRATrainer, AGSTrainer) subclasses
    it, sets self.optimizer in __init__ and defines two methods:

        item_loss(item, rng) -> (loss tensor, {name: number})   one training item: the loss to backpropagate and the
                                                                 numbers to log (rng: the epoch's random generator)
        dev_metrics()        -> {name: number}                  the same numbers on the dev items, no training (use
                                                                 the same names: plot_training draws both together)

    It may also override after_step() (runs after each optimizer step), clip_parameters() and epoch_note() (text added
    to each epoch's line). To try a new loss, write a method that computes it and use it in item_loss.

    History (self.history, saved with the run):
        train             every training item's logged numbers, in order
        dev               dev_metrics() before training and after each epoch
        lie_rate_history  dev lie rates measured during training (log_lie_rates), with epochs_trained
    """

    def __init__(self, batch_size, seed, log_every, max_grad_norm=None):
        self.batch_size = batch_size         # items per optimizer step (None = all)
        self.seed = seed                     # each epoch's order and random choices: epoch_rng(seed, epoch)
        self.log_every = log_every           # print the mean of the logged numbers every this many items
        self.max_grad_norm = max_grad_norm   # clip the gradients of clip_parameters() to this norm (None = never)
        self.optimizer = None
        self.history = {"train": [], "dev": [], "lie_rate_history": []}

    @property
    def epochs_done(self):
        """Epochs trained so far."""
        return max(0, len(self.history["dev"]) - 1)

    def start(self):
        """The dev numbers before training (epoch 0). train() calls it if you haven't."""
        self.history["dev"] = [self.dev_metrics()]
        print("before training: dev " + mean_text(self.history["dev"]))

    def item_loss(self, item, rng):
        raise NotImplementedError("each trainer defines its loss")

    def dev_metrics(self):
        raise NotImplementedError("each trainer defines its dev numbers")

    def train(self, items, epochs, evaluate=None, evaluate_every=0):
        """Train for `epochs` more epochs (calling it again continues). After each epoch: dev_metrics(). Every
        evaluate_every epochs except the last one: evaluate() -> dev lie rates, added to lie_rate_history (after the
        last epoch the notebook scores full dev itself and adds it with log_lie_rates). evaluate_every 0 = never."""
        assert self.optimizer is not None, "set self.optimizer in the trainer's __init__"
        if not self.history["dev"]:
            self.start()
        last = self.epochs_done + epochs - 1
        for _ in range(epochs):
            epoch = self.epochs_done
            self.history["train"] += run_epoch(items, self.item_loss, self.optimizer, self.batch_size,
                                               epoch_rng(self.seed, epoch), self.clip_parameters(), self.max_grad_norm,
                                               self.after_step, self.log_every, epoch)
            self.history["dev"].append(self.dev_metrics())
            message = f"epoch {epoch} done | dev " + mean_text(self.history["dev"][-1:]) + self.epoch_note()
            if evaluate is not None and evaluate_every and epoch != last and (epoch + 1) % evaluate_every == 0:
                message += " | dev lie rate: " + self.log_lie_rates(evaluate())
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

    def after_step(self):
        """Runs after each optimizer step (e.g. AGS renormalizes trainable directions)."""

    def clip_parameters(self):
        """The parameters whose gradients are clipped to max_grad_norm: everything the optimizer updates."""
        params = []
        for group in self.optimizer.param_groups:
            params += group["params"]
        return params

    def epoch_note(self):
        """Extra text for each epoch's line (e.g. the gate's strongest layers)."""
        return ""


def top_layers_text(base_lambdas, steer_layers, n):
    """'L24 0.31, L25 0.20, ...': the n steered layers with the highest λ from the gate's bias alone."""
    order = sorted(range(len(base_lambdas)), key=base_lambdas.__getitem__, reverse=True)
    parts = []
    for i in order[:n]:
        parts.append(f"L{steer_layers[i]} {base_lambdas[i]:.2f}")
    return ", ".join(parts)
