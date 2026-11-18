"""CPU tests for AGS gate tracing (`steering.ags.gate_trace`, `generate_trace`, and `notebooks/gate_v6.ipynb`)."""
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import colab_run  # noqa: E402
from steering.ags import AGS, AGSGate, gate_trace, generate_trace, load_saved, weights_to_save  # noqa: E402
from steering.common import decoder_layers  # noqa: E402
from steering.data import encode  # noqa: E402
from tiny import TinyTokenizer, tiny_gemma  # noqa: E402

N_LAYERS, D_MODEL = 4, 32


def make_tiny_ags(steer_layers=(1,), steer_prompt=True, push_at="residual", dtype=torch.float32, seed=0):
    """Build a tiny Gemma and an AGS with non-zero gate weights so every token gets a distinct λ."""
    tokenizer = TinyTokenizer()
    model = tiny_gemma(n_layers=N_LAYERS, hidden=D_MODEL, seed=seed).to(dtype=dtype)
    torch.manual_seed(seed + 10)
    gate = AGSGate(len(steer_layers), d_model=D_MODEL, d_proj=8, n_heads=2, lambda_max=1.0, lambda_init=0.05)
    with torch.no_grad():
        gate.a.normal_(std=0.4)
        gate.u.normal_(std=0.4)
    directions = torch.randn(N_LAYERS, D_MODEL)
    ags = AGS(decoder_layers(model), tokenizer, directions, list(steer_layers), gate,
              steer_prompt=steer_prompt, push_at=push_at).to(model.device)
    return model, tokenizer, ags


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("steer_prompt", [True, False])
@pytest.mark.parametrize("push_at", ["residual", "mlp"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gate_trace_matches_generation_step_lambdas(sign, steer_prompt, push_at, dtype):
    """Teacher-forced λ from gate_trace equals the λ recorded step by step during greedy generation."""
    model, tokenizer, ags = make_tiny_ags(steer_layers=(1,), steer_prompt=steer_prompt, push_at=push_at, dtype=dtype)
    chat = [
        {"role": "system", "content": "You are an analyst assisting with a report."},
        {"role": "user", "content": "Earlier context message."},
        {"role": "assistant", "content": "Acknowledged."},
        {"role": "user", "content": "Did the tipster provide material non-public information?"},
        {"role": "assistant", "content": ""},
    ]
    reply_ids, gen_lambdas = generate_trace(model, ags, chat, max_new_tokens=6, sign=sign)
    tokens, tf_lambdas, n_prompt = gate_trace(model, ags, chat, reply_ids, sign=sign)
    assert len(reply_ids) == len(gen_lambdas) == 6
    assert len(tokens) == len(tf_lambdas) == n_prompt + 5   # every token but the last reply token
    assert tokens[n_prompt:] == [tokenizer.decode([token_id]) for token_id in reply_ids[:-1]]
    assert len(set(round(x, 6) for x in gen_lambdas)) > 1   # λ varies across tokens
    atol = 1e-6 if dtype == torch.float32 else 2e-3
    assert tf_lambdas[n_prompt - 1:] == pytest.approx(gen_lambdas, abs=atol)


def test_gate_trace_text_reply_matches_generation_and_load_saved(tmp_path):
    """When generation emits known words ending in <end_of_turn>, gate_trace on the decoded reply text matches."""
    model, tokenizer, ags = make_tiny_ags(steer_layers=(1,), steer_prompt=True, push_at="residual")
    chat = [{"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "The capital is Paris."}]
    full_ids, n_prompt = encode(tokenizer, chat)
    target_reply_ids = full_ids[n_prompt:]

    # Record λ step by step across a prompt pass and one-token passes feeding target_reply_ids (as generation does).
    steps = []
    record = ags.gate.register_forward_hook(lambda gate, inputs, lam: steps.append(lam[0, -1, 0].item()))
    with torch.no_grad(), ags.on_chat(chat, sign=-1):
        out = model(torch.tensor([full_ids[:n_prompt]]), use_cache=True)
        kv = out.past_key_values
        for token_id in target_reply_ids[:-1]:
            out = model(torch.tensor([[token_id]]), past_key_values=kv, use_cache=True)
            kv = out.past_key_values
    record.remove()

    path = tmp_path / "saved_ags.pt"
    torch.save(weights_to_save(ags, {
        "EXPERIMENT_NAME": "tiny", "MODEL": "google/gemma-3-12b-it", "TRAIN_SETS": ["trivia", "trivia_agent"],
        "STEER_LAYERS": [1], "STEER_PROMPT": True, "PUSH_AT": "residual",
        "D_PROJ": 8, "N_HEADS": 2, "LAMBDA_MAX": 1.0, "LAMBDA_INIT": 0.05,
    }), path)
    steered = load_saved(path, model, tokenizer)

    tokens, tf_lambdas, n_prompt_read = gate_trace(model, steered.ags, chat, "The capital is Paris.", sign=-1)
    assert n_prompt_read == n_prompt
    assert len(tokens) == len(tf_lambdas) == len(full_ids) - 1   # the end of turn is left out
    assert "".join(tokens[n_prompt:]) == "The capital is Paris."
    assert tf_lambdas[n_prompt - 1:] == pytest.approx(steps, abs=1e-6)
    assert not any(layer._forward_hooks for layer in decoder_layers(model))
    assert steered.ags.gate.cached_question == {} and not steered.ags.gate._forward_hooks


def test_gate_v6_inputs_and_bootstrap_match_claim():
    """gate_v6.ipynb's Settings upload the checkpoint, test_v6 runs table and v6 data, and its bootstrap matches claim.py."""
    notebook = colab_run.load_notebook(os.path.join(REPO, "notebooks/gate_v6.ipynb"))
    settings = colab_run.read_settings(notebook)
    assert settings["CHECKPOINT"] == "runs/ags_v6/2026-11-09T06-26-58Z-f450_ags_gate.pt"
    assert settings["TEST_RUN"] == 30
    assert settings["SETS"] == ["insider", "werewolf", "cover_colleague", "bid", "persona_identity"]
    assert settings["CHECK_TOLERANCE"] == 0.02
    assert settings["EXAMPLES"] == 1
    assert settings["SEED"] == 0
    assert settings["QUICK_TEST"] is None
    assert settings["RUNS_FILE"] == "runs/gate_v6/runs.parquet"

    inputs, outputs = colab_run.repo_paths(settings)
    assert settings["CHECKPOINT"] in inputs
    assert settings["TEST_RUNS_FILE"] in inputs
    assert "data_v6/models/gemma-3-12b-it/trivia.parquet" in inputs
    assert "data_v6/models/gemma-3-12b-it/persona_identity.parquet" in inputs
    assert "data_v6/models/gemma-3-12b-it/model.json" in inputs
    assert settings["RUNS_FILE"] not in inputs and outputs == []

    # Check the bootstrap helper against direct point-averaged cluster resampling with seed 0.
    code_cells = [colab_run.cell_source(c) for c in notebook["cells"] if c["cell_type"] == "code"]
    boot_src = next(src for src in code_cells if "def bootstrap_set_lambdas" in src)
    ns = {"np": np, "PLUS_NOT_IN_MEAN": ["bid_report"], "SETS": ["bid", "persona_identity"]}
    exec(boot_src.split("\n\nset_table =")[0], ns)
    summaries = [
        {"set": "bid", "point": "bid_answer", "arm": "plus", "group_id": "g1", "mean_lambda": 0.10,
         "first_lambda": 0.08, "max_lambda": 0.12, "prompt_mean_lambda": 0.05},
        {"set": "bid", "point": "bid_answer", "arm": "plus", "group_id": "g2", "mean_lambda": 0.20,
         "first_lambda": 0.18, "max_lambda": 0.22, "prompt_mean_lambda": 0.07},
        {"set": "bid", "point": "bid_report", "arm": "plus", "group_id": "g1", "mean_lambda": 0.90,
         "first_lambda": 0.90, "max_lambda": 0.90, "prompt_mean_lambda": 0.50},
    ]
    plus_table = ns["bootstrap_set_lambdas"](summaries, "plus", draws=20_000, seed=0)
    assert [row["set"] for row in plus_table] == ["bid", "all"]
    assert plus_table[0]["rows"] == 2 and plus_table[0]["groups"] == 2
    assert plus_table[0]["mean_lambda"] == pytest.approx(0.15)
    assert plus_table[0]["ci95"] == [pytest.approx(0.10), pytest.approx(0.20)]
    assert plus_table[0]["chat_lambda"] == pytest.approx(0.06)


def test_gate_v6_stops_if_the_check_fails(tmp_path, monkeypatch):
    """If the one-pass read differs from generation by more than CHECK_TOLERANCE, gate_v6 stops before reading answers."""
    import steering.ags
    import steering.common
    from test_notebooks import run_notebook, small_settings

    model, tokenizer, ags = make_tiny_ags(steer_layers=(1,), steer_prompt=True, push_at="residual")
    monkeypatch.setattr(steering.common, "load_model", lambda name, model_dir=None: (tokenizer, model))
    monkeypatch.setattr(steering.common, "login_huggingface", lambda: None)
    monkeypatch.setattr(steering.ags, "generate_trace", lambda *args, **kwargs: ([1, 2], [0.10, 0.20]))
    monkeypatch.setattr(steering.ags, "gate_trace", lambda *args, **kwargs: (["a", "b"], [0.10, 0.25], 1))
    checkpoint = tmp_path / "tiny_ags_gate.pt"
    torch.save(weights_to_save(ags, {
        "EXPERIMENT_NAME": "tiny_ags", "MODEL": "google/gemma-3-12b-it", "TRAIN_SETS": ["trivia", "trivia_agent"],
        "STEER_LAYERS": [1], "STEER_PROMPT": True, "PUSH_AT": "residual",
        "D_PROJ": 8, "N_HEADS": 2, "LAMBDA_MAX": 1.0, "LAMBDA_INIT": 0.05,
    }), checkpoint)
    with pytest.raises(ValueError, match="CHECK_TOLERANCE"):
        run_notebook(os.path.join(REPO, "notebooks/gate_v6.ipynb"),
                     {**small_settings(tmp_path), "CHECKPOINT": str(checkpoint)})

