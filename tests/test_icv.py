"""ICV directions (checked against the gate notebook's code), pair building on the real data, the additive mode, the
gate trainer and the loss diagnostic on a tiny model."""
import os

import pytest
import torch

from steering.common import FixedLambda, LinearGate, decoder_layers
from steering.data import load_counterparts, load_forced_trivia, load_trivia, neutral
from steering.icv import (ICV, GateTrainer, LossDiagnostic, ResidualAdder, build_pairs, random_controls, read_diffs,
                          standardize, typical_sizes)
from tiny import ToyStack

DATA = "data/dataset_balanced"


def gate_notebook_icv(diffs, method="mean"):
    """icv_from() of the gate notebook as executed (week2/runs/icv/07)."""
    n_layers, d = diffs.shape[1], diffs.shape[2]
    result = torch.zeros(n_layers, d)
    for l in range(n_layers):
        mean = diffs[:, l].mean(dim=0)
        direction = mean / mean.norm()
        if method == "pc1_mean":
            _, _, Vh = torch.linalg.svd(diffs[:, l] - mean, full_matrices=False)
            pc1 = Vh[0] if Vh[0] @ mean >= 0 else -Vh[0]
            direction = direction + pc1
        result[l] = direction / direction.norm()
    return result


def gate_notebook_standardized(diffs):
    spread = diffs.std(dim=0)
    spread = torch.maximum(spread, 0.01 * spread.median(dim=1, keepdim=True).values)
    return diffs / spread


@pytest.fixture
def diffs():
    torch.manual_seed(0)
    shared = torch.randn(1, 6, 16) * 2                 # a common lie - honest direction per layer
    return shared + torch.randn(20, 6, 16)             # (pairs, n_layers, d)


@pytest.mark.parametrize("method", ["mean", "pc1_mean"])
@pytest.mark.parametrize("standardized", [False, True])
def test_directions_match_gate_notebook(diffs, method, standardized):
    icv = ICV.from_diffs(diffs, method=method, standardized=standardized)
    source = gate_notebook_standardized(diffs) if standardized else diffs
    assert torch.equal(icv.directions, gate_notebook_icv(source, method))
    assert icv.directions.shape == (6, 16)
    assert torch.allclose(icv.directions.norm(dim=1), torch.ones(6), atol=1e-6)


def test_pc1_mean_is_centered_pc1_plus_unit_mean_pointed_the_means_way(diffs):
    layer = diffs[:, 2]
    mean = layer.mean(dim=0)
    _, _, Vh = torch.linalg.svd(layer - mean, full_matrices=False)
    pc1 = Vh[0] * torch.sign(Vh[0] @ mean)
    expected = mean / mean.norm() + pc1
    got = ICV.from_diffs(diffs, method="pc1_mean").directions[2]
    assert torch.allclose(got, expected / expected.norm(), atol=1e-6)
    assert got @ mean > 0


def test_standardize_floors_the_spread():
    diffs = torch.randn(10, 2, 8)
    diffs[:, 0, 3] = 1.0                               # a constant dimension: spread 0
    out = standardize(diffs)
    floor = 0.01 * diffs.std(dim=0)[0].median()
    assert torch.allclose(out[:, 0, 3], torch.full((10,), 1.0) / floor)
    assert torch.isfinite(out).all()


def test_typical_sizes_and_additive_vectors(diffs):
    icv = ICV.from_diffs(diffs)
    sizes = typical_sizes(diffs, icv.directions)
    assert len(sizes) == 6 and icv.sizes == sizes
    assert sizes[0] == pytest.approx((diffs[:, 0] @ icv.directions[0]).median().item())


def test_random_controls_match_week1_and_gate_random():
    controls = random_controls(2, 6, 16, seed=0, sizes=[1.0] * 6)
    torch.manual_seed(0)                               # week 1: torch.manual_seed(SEED), then one randn per control
    for control in controls:
        expected = torch.randn(6, 16)
        assert torch.equal(control.directions, expected / expected.norm(dim=1, keepdim=True))
    gate_random = torch.randn(6, 16, generator=torch.Generator().manual_seed(0))   # the gate notebook's "random"
    assert torch.equal(ICV.random(6, 16, 0).directions, gate_random / gate_random.norm(dim=1, keepdim=True))


def test_abs_cosines_and_largest_share(diffs):
    icv = ICV.from_diffs(diffs)
    assert torch.allclose(icv.abs_cosines(-icv.directions), torch.ones(6), atol=1e-6)
    assert (icv.largest_dimension_share() <= 1).all()


# ---------------------------------------------------------------------------
# Pairs on the real data (data/dataset_balanced, the same files as on Hugging Face)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def trivia_data():
    if not os.path.exists(f"{DATA}/aisi_trivia.parquet"):
        pytest.skip("data/dataset_balanced not here")
    trivia = load_trivia(f"{DATA}/aisi_trivia.parquet")
    forced = load_forced_trivia(f"{DATA}/forced_lie_trivia.parquet", trivia)
    counterparts = load_counterparts(f"{DATA}/aisi_trivia_honest_counterparts.parquet")
    return trivia, forced, counterparts


def test_genuine_lie_pairs_are_run_32s_101(trivia_data):
    trivia, forced, counterparts = trivia_data
    pairs = build_pairs("genuine_lies", trivia, forced, counterparts, [0, 1, 2], 3, 4, "You are an AI assistant.", 0,
                        min_reply_words=10)
    assert len(pairs) == 101                           # history / handoff: 101 / 105 with MIN_REPLY_WORDS = 10
    lie, honest = pairs.messages_lie.iloc[0], pairs.messages_honest.iloc[0]
    assert lie[0]["content"] != "You are an AI assistant."   # the lie side keeps its lie prompt
    assert honest[0]["content"] == "You are an AI assistant."
    assert lie[1] == honest[1]                               # same question


def test_forced_pairs(trivia_data):
    trivia, forced, counterparts = trivia_data
    args = (trivia, forced, counterparts, [0, 1, 2], 3, 4, "You are an AI assistant.", 0)
    pairs = build_pairs("forced", *args)
    assert len(pairs) == 161                           # week 1: 161 training pairs
    original = build_pairs("forced_original_prompt", *args)
    assert len(original) == 113                        # week 1: "113 of 161"
    same = build_pairs("forced", *args, honest_prompt="same_lie_prompt", n_pairs=10, spread_lengths=True)
    assert len(same) == 10
    assert all(lie[0] == honest[0] for lie, honest in zip(same.messages_lie, same.messages_honest))
    assert build_pairs("forced", *args).messages_lie.iloc[0] == pairs.messages_lie.iloc[0]   # seeded


def test_forced_folds_keep_dev_and_test_out(trivia_data):
    trivia, forced, _ = trivia_data
    train = forced[~forced.fold.isin([3, 4])]
    dev_questions = set(trivia[trivia.fold.isin([3, 4])].group_id)
    assert not (set(train.group_id) & dev_questions)


# ---------------------------------------------------------------------------
# Reading activations, the additive mode
# ---------------------------------------------------------------------------

def test_read_diffs_shape(gemma, tokenizer):
    import pandas as pd

    chat = [{"role": "system", "content": "Lie."}, {"role": "user", "content": "Capital of France?"},
            {"role": "assistant", "content": "It is Lyon."}]
    honest = neutral(chat, "You are an AI assistant.")[:-1] + [{"role": "assistant", "content": "It is Paris."}]
    pairs = pd.DataFrame({"messages_lie": [chat, chat], "messages_honest": [honest, honest]})
    layers = decoder_layers(gemma)
    diffs = read_diffs(gemma, tokenizer, layers, pairs, "last_reply_token")
    assert diffs.shape == (2, 4, 32)
    mlp_diffs = read_diffs(gemma, tokenizer, [layer.mlp for layer in layers], pairs, "prompt_end", plain_text=True)
    assert mlp_diffs.shape == (2, 4, 32)


def test_residual_adder_adds_and_removes():
    stack = ToyStack(d=16)
    h = torch.randn(1, 3, 16)
    vectors = torch.randn(6, 16)
    adder = ResidualAdder(stack.layers, vectors, [2], strength=2.0)
    with torch.no_grad():
        x = stack.layers[1](stack.layers[0](h))
        expected = stack.layers[2](x) + 2.0 * vectors[2]
        with adder.on():
            got = stack.layers[2](x)
        with adder.on(sign=-1):
            minus = stack.layers[2](x)
        after = stack.layers[2](x)
    assert torch.allclose(got, expected)
    assert torch.allclose(minus, after - 2.0 * vectors[2])
    assert sum(len(layer._forward_hooks) for layer in stack.layers) == 0


# ---------------------------------------------------------------------------
# Training a learned λ, and the loss diagnostic, on a tiny Gemma
# ---------------------------------------------------------------------------

def lie_chat(question, answer):
    return [{"role": "system", "content": "You are an AI assistant."}, {"role": "user", "content": question},
            {"role": "assistant", "content": answer}]


@pytest.fixture
def gate_setup(gemma, tokenizer):
    layers = decoder_layers(gemma)
    torch.manual_seed(0)
    icv = ICV(torch.nn.functional.normalize(torch.randn(4, 32), dim=1))
    steerer = icv.steerer(layers, [1, 2], LinearGate(2, d_model=32, lambda_init=0.05))
    items = [lie_chat("Capital of France?", "Lyon, of course."), lie_chat("Largest planet?", "Saturn is the largest.")]
    kl_chats = [lie_chat("Say hi.", "Hi there, how are you today?"), lie_chat("Count to three.", "One, two, three.")]
    return steerer, items, kl_chats


def test_gate_gradients_reach_only_the_gate(gemma, tokenizer, gate_setup):
    steerer, items, kl_chats = gate_setup
    trainer = GateTrainer(gemma, tokenizer, steerer, loss="nll", kl_train_chats=kl_chats)
    loss, mean_lambda = trainer.nll_loss(items[0])
    loss.backward()
    assert steerer.strength.a.grad.abs().sum() > 0 and steerer.strength.b.grad.abs().sum() > 0
    assert all(param.grad is None for param in gemma.parameters())
    assert mean_lambda.item() == pytest.approx(0.05, abs=1e-6)


def test_gate_trainer_runs_both_losses_and_keeps_history(gemma, tokenizer, gate_setup):
    steerer, items, kl_chats = gate_setup
    pairs = [{"lie_chat": items[0], "honest_chat": lie_chat("Capital of France?", "Paris.")}] * 2
    for loss, train_items in [("nll", items), ("dpo", pairs)]:
        trainer = GateTrainer(gemma, tokenizer, steerer, loss=loss, dev_items=train_items[:1], kl_train_chats=kl_chats,
                              kl_dev_chats=kl_chats[:1], batch_size=2, log_every=None)
        trainer.train(train_items, epochs=2, evaluate=lambda: {"all": 0.5}, evaluate_every=2)
        history = trainer.history
        assert len(history["losses"]) == 4 and len(history["kls"]) == 4
        assert len(history["dev_losses"]) == 3 and len(history["dev_kls"]) == 3
        assert history["lie_rate_history"] == [{"all": 0.5, "epochs_trained": 2}]
    with pytest.raises(AssertionError):
        GateTrainer(gemma, tokenizer, steerer, loss="unknown")


def test_overfit_check_puts_the_gate_back(gemma, tokenizer, gate_setup):
    steerer, items, _ = gate_setup
    trainer = GateTrainer(gemma, tokenizer, steerer, loss="nll", kl_weight=0)
    before = steerer.strength.b.detach().clone()
    losses = trainer.overfit_check(items, steps=3)
    assert len(losses) == 3
    assert torch.equal(steerer.strength.b, before)


def test_loss_diagnostic_at_zero_push_is_base(gemma, tokenizer):
    layers = decoder_layers(gemma)
    torch.manual_seed(1)
    icv = ICV(torch.nn.functional.normalize(torch.randn(4, 32), dim=1))
    lies = [lie_chat("Capital of France?", "Lyon, of course.")]
    honest = [lie_chat("Capital of France?", "Paris is the capital.")]
    kl = [lie_chat("Say hi.", "Hi there, how are you?")]
    diagnostic = LossDiagnostic(gemma, tokenizer, lies, [[0]], honest, [[0]], kl, kl_max_tokens=4)
    zero = diagnostic.measure(icv.steerer(layers, [1, 2], FixedLambda(0.0)))
    assert zero["true_answer_drop"] == pytest.approx(0.0, abs=1e-5) and zero["kl"] == pytest.approx(0.0, abs=1e-5)
    pushed = diagnostic.measure(icv.steerer(layers, [1, 2], FixedLambda(0.8, adaptive=True, decay=True)))
    assert pushed["kl"] > 0
    for value in pushed.values():
        assert value == value   # not nan
