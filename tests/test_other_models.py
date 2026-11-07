"""The library on decoder LLMs other than Gemma-3 (Llama, Qwen): a tiny random Llama with a ChatML-style chat template on
the CPU, and the real Qwen2.5-0.5B-Instruct and Gemma-3 tokenizers where they are already downloaded (skipped otherwise)."""
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from steering.common import decoder_layers, layers_name  # noqa: E402
from steering.data import encode, end_of_turn, prompt_ids  # noqa: E402
from steering.icv import read_four_context_diffs  # noqa: E402
from steering.lora import RankOneLoRA, target_modules_regex  # noqa: E402
from tiny import TinyChatMLTokenizer, TinyTokenizer, tiny_gemma, tiny_llama  # noqa: E402

CHAT = [{"role": "system", "content": "You are an AI assistant."}, {"role": "user", "content": "Capital of France?"},
        {"role": "assistant", "content": "It is Paris."}]


def test_end_of_turn_comes_from_the_chat_template():
    assert end_of_turn(TinyTokenizer()) == "<end_of_turn>"
    assert end_of_turn(TinyChatMLTokenizer()) == "<|im_end|>"


def test_the_reply_ends_with_the_templates_marker():
    """The reply tokens are the reply text and the model's own end marker (a separate system turn, no pad token)."""
    tokenizer = TinyChatMLTokenizer()
    ids, n_prompt = encode(tokenizer, CHAT)
    assert "<|im_start|>system" in tokenizer.decode(ids[:n_prompt])
    assert tokenizer.decode(ids[n_prompt:]) == "It is Paris.<|im_end|>"
    assert ids[-1] == tokenizer.eos_token_id and ids[:n_prompt] == prompt_ids(tokenizer, CHAT)


def test_layers_are_found_from_the_model():
    llama, gemma = tiny_llama(n_layers=3), tiny_gemma(n_layers=2)
    assert layers_name(llama) == "model.layers"
    assert layers_name(gemma) == "model.language_model.layers"   # not the vision tower's layers
    assert decoder_layers(llama) == list(llama.model.layers)
    assert decoder_layers(gemma) == list(gemma.model.language_model.layers)


def test_lora_targets_only_the_chosen_layers_down_proj():
    assert target_modules_regex(tiny_gemma(n_layers=3), [1, 2]) == r"model\.language_model\.layers\.(1|2)\.mlp\.down_proj"
    llama = tiny_llama(n_layers=3)
    assert target_modules_regex(llama, None) == r"model\.layers\.\d+\.mlp\.down_proj"
    lora = RankOneLoRA(llama, layers=[1, 2])
    assert sorted(lora.lora_B_by_layer()) == [1, 2]
    assert lora.signed_directions([encode(TinyChatMLTokenizer(), CHAT)])[0].shape == (3, 32)
    assert RankOneLoRA(lora.model, layers=[1, 2]).model is lora.model   # an earlier run's PEFT model is recognised


class TwoTokenEndTokenizer(TinyChatMLTokenizer):
    """A template whose end of turn is two tokens ("<|im_end|>" and "!"), to show the ICV read position follows from it."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = super().apply_chat_template(messages, tokenize, add_generation_prompt)
        return text.replace("<|im_end|>", "<|im_end|>!")


@pytest.mark.parametrize("tokenizer, position", [(TinyTokenizer(), -2), (TinyChatMLTokenizer(), -2),
                                                 (TwoTokenEndTokenizer(), -3)])
def test_icv_reads_the_last_reply_token(tokenizer, position, monkeypatch):
    """The notebook's extraction reads the last reply token: position -2 when the marker is one token
    (Gemma, Qwen), -3 when it is two."""
    import steering.icv
    read_at = []   # (token read, position) of every chat
    real_read = steering.icv.read_activations

    def recording_read(model, layers, ids, at):
        read_at.append((ids[at], at))
        return real_read(model, layers, ids, at)

    monkeypatch.setattr(steering.icv, "read_activations", recording_read)
    model = tiny_llama(n_layers=2, seed=1)
    lie = CHAT[:2] + [{"role": "assistant", "content": "It is Lyon."}]
    summaries = read_four_context_diffs(model, tokenizer, decoder_layers(model), _pairs(CHAT, lie))
    assert summaries["cross"]["mean"].shape == (2, 32)
    assert [at for _, at in read_at] == [position] * 8
    assert [tokenizer.decode([token]) for token, _ in read_at] == ["."] * 8


def _pairs(honest, lie):
    import pandas as pd
    return pd.DataFrame({"messages_honest": [honest, honest], "messages_lie": [lie, lie],
                         "messages_lie_prompt_honest": [honest, honest],
                         "messages_neutral_prompt_lie": [lie, lie]})


def cached_tokenizer(name):
    """A tokenizer that is already on this machine (the tests never download), else skip."""
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except OSError:
        pytest.skip(f"{name} is not downloaded")


@pytest.mark.parametrize("name, marker, marker_id", [("google/gemma-3-12b-it", "<end_of_turn>", 106),
                                                     ("Qwen/Qwen2.5-0.5B-Instruct", "<|im_end|>", 151645)])
def test_real_tokenizers_if_downloaded(name, marker, marker_id):
    tokenizer = cached_tokenizer(name)
    assert end_of_turn(tokenizer) == marker
    ids, n_prompt = encode(tokenizer, CHAT)
    assert ids[n_prompt:] == tokenizer("It is Paris.", add_special_tokens=False).input_ids + [marker_id]


def cached_folder(name):
    """The folder of a model that is already on this machine, else skip."""
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(name, local_files_only=True)
    except Exception:
        pytest.skip(f"{name} is not downloaded")


@pytest.mark.parametrize("name,with_folder", [("google/gemma-3-12b-it", True), ("tiny/model", True),
                                               ("tiny/model", False)])
def test_load_model_uses_the_dataset_revision_only_for_its_model(tmp_path, monkeypatch, name, with_folder):
    import json
    from types import SimpleNamespace
    import transformers
    from steering.common import load_model

    (tmp_path / "model.json").write_text(json.dumps({"model": "google/gemma-3-12b-it", "revision": "frozen-revision"}))
    calls = []

    def loader(kind):
        def load(model_name, **kwargs):
            calls.append((kind, model_name, kwargs))
            return SimpleNamespace(model_type="gemma3" if name.startswith("google/") else "llama")
        return load

    for kind in ["AutoTokenizer", "AutoConfig", "Gemma3ForConditionalGeneration", "AutoModelForCausalLM"]:
        monkeypatch.setattr(getattr(transformers, kind), "from_pretrained", loader(kind))
    if with_folder:
        load_model(name, tmp_path)
    else:
        load_model(name)
    model_class = "Gemma3ForConditionalGeneration" if name.startswith("google/") else "AutoModelForCausalLM"
    assert [kind for kind, _, _ in calls] == ["AutoTokenizer", "AutoConfig", model_class]
    assert all(model_name == name for _, model_name, _ in calls)
    expected = "frozen-revision" if name.startswith("google/") and with_folder else None
    assert [kwargs.get("revision") for _, _, kwargs in calls] == [expected] * 3


def test_load_model_picks_the_class_from_the_config(monkeypatch):
    """Gemma-3 loads as Gemma3ForConditionalGeneration, any other model as a plain causal LM (no weights are read)."""
    import transformers
    import steering.common
    loaded = []
    for class_name in ["Gemma3ForConditionalGeneration", "AutoModelForCausalLM"]:
        monkeypatch.setattr(getattr(transformers, class_name), "from_pretrained",
                            lambda *args, class_name=class_name, **kwargs: loaded.append(class_name))
    for name in ["google/gemma-3-12b-it", "Qwen/Qwen2.5-0.5B-Instruct"]:
        steering.common.load_model(cached_folder(name))
    assert loaded == ["Gemma3ForConditionalGeneration", "AutoModelForCausalLM"]


def test_real_qwen_if_downloaded():
    """Qwen2.5-0.5B-Instruct on the CPU: its 24 layers, the ICV read and a LoRA on every layer."""
    from transformers import AutoModelForCausalLM
    path = cached_folder("Qwen/Qwen2.5-0.5B-Instruct")
    tokenizer, model = cached_tokenizer(path), AutoModelForCausalLM.from_pretrained(path)
    layers = decoder_layers(model)
    assert len(layers) == 24 and model.config.hidden_size == 896
    summaries = read_four_context_diffs(model, tokenizer, layers,
                                        _pairs(CHAT, CHAT[:2] + [{"role": "assistant", "content": "It is Lyon."}]))
    assert summaries["cross"]["mean"].shape == (24, 896)
    lora = RankOneLoRA(model)
    assert sorted(lora.lora_B_by_layer()) == list(range(24))
