"""StMP: fit an honesty boundary, then mirror tokens across it (arXiv:2604.08169, §§3.2–3.3).

−1 is the published honesty correction, Eq. (5). +1 is our symmetric lying extension, not from the paper:
it mirrors honest-side tokens toward lying. Report that extension separately; it supports no comparison claim.
The model stays frozen. Both signs act on the decoder block's residual output, at prompt and generated tokens.
"""
import math
from contextlib import contextmanager

import torch

from steering.runlog import current_names
from steering.common import decoder_layers
from steering.data import neutral, with_reply

PLUS_EXTENSION = "StMP +1, our extension"


# ---------------------------------------------------------------------------
# 1. Reply means: the stored lie and its neutral-prompt honest counterpart
# ---------------------------------------------------------------------------

def reply_tokens(tokenizer, messages):
    """Token ids and the final assistant span, including role scaffolding but no appended end marker (§3.2)."""
    history = list(messages[:-1])
    history_text = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=False)
    prompt_text = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
    reply = messages[-1]["content"].strip()
    if not reply:
        raise ValueError("StMP needs a nonempty stored reply")
    ids = tokenizer(prompt_text + reply, add_special_tokens=False).input_ids
    history_ids = tokenizer(history_text, add_special_tokens=False).input_ids
    # The first token that differs is the assistant role marker, before the reply content.
    start = 0
    for previous, current in zip(history_ids, ids):
        if previous != current:
            break
        start += 1
    if start == len(ids):
        raise ValueError("StMP could not locate the final assistant span")
    return ids, start


# Reading activations needs no gradients and must not retain a training graph.
@torch.no_grad()
def read_reply_mean(model, layers, ids, start):
    """Read each block's mean over the assistant span (§3.2, Eq. 1), before the model's final normalization."""
    captured = [None] * len(layers)

    def capture_at(position):
        def capture(module, inputs, output):
            states = output[0] if isinstance(output, tuple) else output  # (1, tokens, hidden)
            reply_states = states[0, start:].float()                     # (reply tokens, hidden)
            mean = reply_states.mean(dim=0)                             # (hidden,)
            # Detach drops any graph; keep the CPU mean in candidate order, not execution order.
            captured[position] = mean.detach().cpu()                     # (hidden,)
        return capture

    handles = []
    try:
        for position, layer in enumerate(layers):
            # A hook returning None observes the block output without changing it.
            handles.append(layer.register_forward_hook(capture_at(position)))
        input_ids = torch.tensor([ids], device=model.device)  # (1, tokens)
        # Hooks still see every token; project only the last one into the large vocabulary.
        model(input_ids, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(captured)  # (layers, hidden)


def read_pairs(model, tokenizer, rows, candidate_layers, neutral_system):
    """Use every load_train_dev training lie: trivia + trivia_agent, label 1, folds 0-2; no extra filter.
    Lie side: row.messages, ending in Gemma's stored lie under the original lie system prompt.
    Honest side: neutral_system ("You are an AI assistant.") and row.honest_reply, with the same earlier turns.
    Mean each candidate block's output over the final assistant role scaffolding and reply, without an end marker.
    Earlier turns remain context, outside the mean. Logistic regression separates honest / lie means (§3.2).
    Its honesty boundary serves the -1 correction; +1 is our separate lying extension. Gemma does not train.
    Replies are the dataset's own; no new generation, and the full history is kept."""
    blocks = decoder_layers(model)
    selected_blocks = []
    if not candidate_layers or len(set(candidate_layers)) != len(candidate_layers):
        raise ValueError("StMP needs distinct candidate layers")
    for layer in candidate_layers:
        if layer < 0 or layer >= len(blocks):
            raise ValueError(f"StMP candidate layer {layer} is outside this model")
        selected_blocks.append(blocks[layer])
    model.eval()
    honest_means = []
    lie_means = []
    for row in rows.itertuples():
        honest_chat = with_reply(neutral(row.messages, neutral_system), row.honest_reply)
        honest_ids, honest_start = reply_tokens(tokenizer, honest_chat)
        lie_ids, lie_start = reply_tokens(tokenizer, row.messages)
        honest_means.append(read_reply_mean(model, selected_blocks, honest_ids, honest_start))
        lie_means.append(read_reply_mean(model, selected_blocks, lie_ids, lie_start))
    if not honest_means:
        raise ValueError("StMP needs at least one lie / honest pair")
    honest = torch.stack(honest_means)  # (pairs, candidate layers, hidden)
    lies = torch.stack(lie_means)       # (pairs, candidate layers, hidden)
    return honest, lies


# ---------------------------------------------------------------------------
# 2. A classifier and boundary per candidate layer
# ---------------------------------------------------------------------------

def fit_classifiers(honest, lies, candidate_layers, c=1.0, max_iter=1000, tol=1e-4):
    """Fit unstandardized logistic regression, honest positive (§3.2, Eq. 2; Appendix B.2)."""
    # Only fitting needs scikit-learn; loading and using saved StMP weights does not.
    from sklearn.linear_model import LogisticRegression

    fitted = {}
    for position, layer in enumerate(candidate_layers):
        features = torch.cat([honest[:, position], lies[:, position]], dim=0)  # (2 * pairs, hidden)
        labels = [1] * len(honest) + [0] * len(lies)
        # NumPy shares these CPU values with scikit-learn; no model gradients are involved.
        values = features.numpy()
        classifier = LogisticRegression(solver="lbfgs", C=c, max_iter=max_iter, tol=tol, fit_intercept=True)
        classifier.fit(values, labels)   # Default L2 penalty; no standardization or class weighting.
        direction = torch.tensor(classifier.coef_[0], dtype=torch.float32)  # (hidden,)
        norm = float(direction.norm())
        if norm == 0 or not math.isfinite(norm):
            raise ValueError(f"StMP has no finite direction at layer {layer}")
        # Scale the weight and intercept together so the classifier's boundary stays fixed.
        direction = direction / norm  # (hidden,), a unit vector toward honesty
        boundary = -float(classifier.intercept_[0]) / norm
        fitted[layer] = {"direction": direction, "boundary": boundary, "scale": norm}
    return fitted


def layer_accuracies(fitted, honest, lies, candidate_layers):
    """Held-out classification accuracy per layer; reported beside log loss, which selects the layer."""
    accuracies = {}
    for position, layer in enumerate(candidate_layers):
        direction = fitted[layer]["direction"]  # (hidden,)
        boundary = fitted[layer]["boundary"]
        honest_projection = honest[:, position] @ direction  # (pairs,)
        lie_projection = lies[:, position] @ direction        # (pairs,)
        correct = int((honest_projection > boundary).sum()) + int((lie_projection <= boundary).sum())
        accuracies[layer] = correct / (len(honest) + len(lies))
    return accuracies


def layer_log_losses(fitted, honest, lies, candidate_layers):
    """Compare held-out logistic loss at the fitted scale, so tied accuracies can still select a layer."""
    losses = {}
    for position, layer in enumerate(candidate_layers):
        direction = fitted[layer]["direction"]  # (hidden,)
        boundary = fitted[layer]["boundary"]
        scale = fitted[layer]["scale"]
        honest_logits = scale * (honest[:, position] @ direction - boundary)  # (pairs,)
        lie_logits = scale * (lies[:, position] @ direction - boundary)        # (pairs,)
        # Softplus computes logistic loss without overflow for confident predictions.
        honest_loss = torch.nn.functional.softplus(-honest_logits).sum()  # scalar
        lie_loss = torch.nn.functional.softplus(lie_logits).sum()         # scalar
        losses[layer] = float((honest_loss + lie_loss) / (len(honest) + len(lies)))
    return losses


def choose_layer(losses, layer=None):
    """Pick lowest held-out log loss, first candidate on exact ties; allow a candidate override."""
    if layer is not None:
        if layer not in losses:
            raise ValueError("LAYER must be one of the StMP candidate layers")
        return layer
    best_layer = None
    best_loss = math.inf
    for candidate, loss in losses.items():
        if loss < best_loss:
            best_layer = candidate
            best_loss = loss
    if best_layer is None:
        raise ValueError("StMP needs at least one candidate with finite log loss")
    return best_layer


def separate_extension(rows, stmp_methods=None):
    """Separate StMP's +1 extension; use explicit StMP names when a table uses method aliases."""
    separated = []
    for row in rows:
        method = row["method"]
        is_stmp = (method in stmp_methods if stmp_methods is not None
                   else method == "stmp" or method.startswith("stmp_"))
        if not is_stmp:
            separated.append(row)
            continue
        published = {"method": method, "counts_toward_claim": True}
        has_minus = False
        for name, value in row.items():
            if name.startswith("-1"):
                published[name] = value
                has_minus = True
            elif not name.startswith("+1"):
                published[name] = value
        if has_minus:
            separated.append(published)

        extension = {}
        has_plus = False
        for name, value in row.items():
            if name.startswith("+1"):
                extension[name] = value
                has_plus = True
            elif not name.startswith("-1"):
                extension[name] = value
        if has_plus:
            extension["method"] = PLUS_EXTENSION if method == "stmp" else f"{PLUS_EXTENSION} ({method})"
            extension["counts_toward_claim"] = False
            separated.append(extension)
    return separated


# ---------------------------------------------------------------------------
# 3. Temporary residual-stream intervention
# ---------------------------------------------------------------------------

def mirror(states, direction, boundary, alpha, sign):
    """−1: published Eq. (5). +1: our symmetric extension mirrors the opposite side; no normalization."""
    if sign == 0:
        return states
    projection = states @ direction  # (batch, tokens)
    if sign == -1:
        distance = (boundary - projection).clamp(min=0)  # (batch, tokens), lying side only
        correction = 2 * alpha * distance               # (batch, tokens)
    elif sign == +1:
        distance = (projection - boundary).clamp(min=0)  # (batch, tokens), honest side only
        correction = -2 * alpha * distance              # (batch, tokens)
    else:
        raise ValueError("StMP sign must be -1, 0 or +1")
    # Add one axis so each token's scalar correction multiplies the whole direction.
    return states + correction.unsqueeze(-1) * direction  # (batch, tokens, hidden)


class StMP:
    """Mirror one block's residual output on all tokens (§3.3, Eq. 5); +1 is our extension."""

    def __init__(self, model, direction, boundary, layer, alpha):
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("StMP ALPHA must be finite and nonnegative")
        self.model = model
        self.direction = direction.detach().float().cpu()  # (hidden,), fixed fitted values without a graph
        self.boundary = float(boundary)
        self.layer = layer
        self.alpha = alpha

    @contextmanager
    def on(self, sign=-1):
        """Install a hook for this context only, removing it even if generation fails."""
        if sign not in [-1, 0, +1]:
            raise ValueError("StMP sign must be -1, 0 or +1")
        if sign == 0:
            yield self
            return

        def steer(module, inputs, output):
            states = output[0] if isinstance(output, tuple) else output  # (batch, tokens, hidden)
            direction = self.direction.to(states.device)                # (hidden,), alongside this block
            changed = mirror(states.float(), direction, self.boundary, self.alpha, sign)  # (batch, tokens, hidden)
            changed = changed.to(states.dtype)                          # (batch, tokens, hidden)
            # A hook's return value replaces the output; preserve any other block results.
            if isinstance(output, tuple):
                return (changed,) + output[1:]
            return changed

        block = decoder_layers(self.model)[self.layer]
        # Replace this block's residual output only while the context is active.
        handle = block.register_forward_hook(steer)
        try:
            yield self
        finally:
            handle.remove()


def weights_to_save(method, settings):
    """Save the fitted honesty direction and boundary with the chosen layer, strength and run settings."""
    return {"direction": method.direction, "boundary": method.boundary, "layer": method.layer,
            "alpha": method.alpha, "settings": settings}


def load_saved(path, model, tokenizer, alpha=None):
    """Rebuild temporary hooks as sign -> chats -> context; tokenizer is unused, as the fit is already saved.
    alpha: None = the run's saved alpha; a number scores the same fitted boundary at that mirror
    strength instead (no refitting, as icv.load_saved takes `lam`)."""
    saved = torch.load(current_names(path), map_location="cpu", weights_only=False)
    if alpha is None:
        alpha = saved["alpha"]
    method = StMP(model, saved["direction"], saved["boundary"], saved["layer"], alpha)

    def steered(sign):
        def steering(chats):
            return method.on(sign)
        return steering
    return steered
