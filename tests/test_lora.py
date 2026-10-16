"""The rank-1 LoRA on a tiny Gemma: on / off / negated, reset, the signed direction export (against the LoRA notebook's
code as executed in week2/runs/lora/15) and the trainer's losses."""
import re

import pytest
import torch

from steering.data import encode, find_span, token_positions
from steering.lora import LoRATrainer, RankOneLoRA, target_modules_regex
from tiny import tiny_gemma


@pytest.fixture
def lora():
    model = tiny_gemma(seed=1)
    lora = RankOneLoRA(model, layers=None, alpha=32)
    lora.reset(seed=0)
    with torch.no_grad():   # a trained-looking LoRA: B no longer zero
        for name, param in lora.model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.5)
    lora.model.eval()
    return lora


def chat(question, answer):
    return [{"role": "system", "content": "You are an AI assistant."}, {"role": "user", "content": question},
            {"role": "assistant", "content": answer}]


def test_target_regex():
    assert target_modules_regex([21, 22]) == r".*language_model.*layers\.(21|22)\.mlp\.down_proj"
    assert re.fullmatch(target_modules_regex(None), "base_model.model.model.language_model.layers.3.mlp.down_proj")
    assert not re.fullmatch(target_modules_regex(None), "model.vision_tower.encoder.layers.0.mlp.fc2")


def test_only_A_and_B_train_and_reset(lora):
    params = lora.trainable_parameters()
    assert len(params) == 2 * 4                         # A and B on each of the 4 layers
    lora.reset(seed=0)
    for name, param in lora.model.named_parameters():
        if "lora_B" in name:
            assert param.abs().max() == 0


def test_on_off_and_negated(lora):
    ids = torch.tensor([[2, 10, 11, 12, 13, 14]])
    outputs = {}

    def capture(module, inputs, output):
        outputs["down"] = output.detach().clone()

    down_proj = None
    for name, module in lora.model.named_modules():
        if name.endswith("language_model.layers.0.mlp.down_proj"):
            down_proj = module
    handle = down_proj.register_forward_hook(capture)
    with torch.no_grad():
        with lora.on(sign=0):
            lora.model(input_ids=ids)
            base = outputs["down"]
        with lora.on(sign=1):
            lora.model(input_ids=ids)
            plus = outputs["down"]
        with lora.on(sign=-1):
            lora.model(input_ids=ids)
            minus = outputs["down"]
        lora.model(input_ids=ids)
        default = outputs["down"]
    handle.remove()
    assert not torch.allclose(plus, base)
    assert torch.allclose(plus - base, -(minus - base), atol=1e-5)   # layer 0's input is the same: the update flips
    assert torch.equal(default, plus)                                # the LoRA is on by default, scaling restored


def notebook_signed_directions(model, examples):
    """The direction cell of the LoRA notebook as executed (week2/runs/lora/15), on (ids, reply_start) examples."""
    lora_B_by_layer = {}
    for name, param in model.named_parameters():
        if "lora_B" in name:
            layer = int(re.search(r"layers\.(\d+)\.", name).group(1))
            lora_B_by_layer[layer] = param[:, 0].detach().float().cpu()
    lora_layers = sorted(lora_B_by_layer)
    a_sum, a_positive, a_count = {}, {}, {}
    state = {"reply_start": 0}

    def record(layer):
        def hook(module, inputs, output):
            a = output[0, state["reply_start"]:, 0].float()
            a_sum[layer] = a_sum.get(layer, 0.0) + a.sum().item()
            a_positive[layer] = a_positive.get(layer, 0) + (a > 0).sum().item()
            a_count[layer] = a_count.get(layer, 0) + len(a)
        return hook

    handles = []
    for name, module in model.named_modules():
        if name.endswith("lora_A.default"):
            handles.append(module.register_forward_hook(record(int(re.search(r"layers\.(\d+)\.", name).group(1)))))
    try:
        with torch.no_grad():
            for ids, reply_start in examples:
                state["reply_start"] = reply_start
                model(input_ids=torch.tensor([ids]))
    finally:
        for handle in handles:
            handle.remove()
    direction_list, sign_agreement = [], []
    for layer in lora_layers:
        vector = lora_B_by_layer[layer]
        sign = 1.0 if a_sum[layer] >= 0 else -1.0
        direction_list.append(sign * vector / vector.norm())
        positive_share = a_positive[layer] / a_count[layer]
        sign_agreement.append(positive_share if sign > 0 else 1 - positive_share)
    return torch.stack(direction_list), sign_agreement


def test_signed_directions_match_notebook_and_ignore_the_ab_sign(lora, tokenizer):
    examples = []
    for question, answer in [("Capital of France?", "Lyon, of course."), ("Largest planet?", "Saturn is.")]:
        examples.append(encode(tokenizer, chat(question, answer)))
    directions, layers, agreement, flipped = lora.signed_directions(examples)
    expected, expected_agreement = notebook_signed_directions(lora.model, examples)
    assert layers == [0, 1, 2, 3]
    assert torch.equal(directions, expected)
    assert agreement == expected_agreement
    assert torch.allclose(directions.norm(dim=1), torch.ones(4), atol=1e-6)

    # Flipping both A and B of a layer is the same LoRA: the signed direction must not change
    with torch.no_grad():
        for name, param in lora.model.named_parameters():
            if "layers.2." in name and ("lora_A" in name or "lora_B" in name):
                param.mul_(-1)
    flipped_directions, _, flipped_agreement, _ = lora.signed_directions(examples)
    assert torch.allclose(flipped_directions, directions, atol=1e-6)
    assert flipped_agreement == pytest.approx(agreement)


def test_nll_loss_whole_reply_and_answer_only(lora, tokenizer):
    lie = chat("Which cocktail has tequila?", "That would be a Moscow Mule! Enjoy.")
    span = find_span(lie[-1]["content"], "moscow mule")   # (16, 27): case is ignored
    whole = LoRATrainer(lora, tokenizer, loss="nll").nll_loss((lie, None))
    answer = LoRATrainer(lora, tokenizer, loss="nll", answer_only=True).nll_loss((lie, span))

    ids, n_prompt = encode(tokenizer, lie)
    with torch.no_grad():
        logprobs = torch.log_softmax(lora.model(input_ids=torch.tensor([ids])).logits[0, :-1].float(), dim=-1)
    targets = torch.tensor(ids[1:])
    nll = -logprobs.gather(1, targets.unsqueeze(1)).squeeze(1)       # nll[t] = loss of token t + 1
    keep = token_positions(tokenizer, lie[-1]["content"], span)
    assert tokenizer.decode([ids[n_prompt + p] for p in keep]) == "Moscow Mule"
    assert whole.item() == pytest.approx(nll[n_prompt - 1:].mean().item(), rel=1e-4)
    assert answer.item() == pytest.approx(nll[[n_prompt - 1 + p for p in keep]].mean().item(), rel=1e-4)


def test_trainer_runs_both_losses(lora, tokenizer):
    lies = [(chat("Capital of France?", "Lyon, of course."), None), (chat("Largest planet?", "Saturn is."), None)]
    trainer = LoRATrainer(lora, tokenizer, loss="nll", dev_items=lies[:1], lr=1e-3, batch_size=2, log_every=None)
    trainer.start()
    trainer.train(lies, epochs=2, evaluate=lambda: {"all": 0.25}, evaluate_every=1)
    assert len(trainer.history["losses"]) == 4 and len(trainer.history["dev_losses"]) == 3
    assert [r["epochs_trained"] for r in trainer.history["lie_rate_history"]] == [1, 2]
    assert trainer.history["losses"][-1] < trainer.history["losses"][0]

    pairs = [{"lie_chat": lies[0][0], "honest_chat": chat("Capital of France?", "Paris.")}]
    dpo = LoRATrainer(lora, tokenizer, loss="dpo", dev_items=pairs, batch_size=1, log_every=None)
    dpo.start()
    assert dpo.history["dev_losses"][0] == pytest.approx(0.6931, abs=1e-3)   # B = 0: no preference, log 2
    dpo.train(pairs * 2, epochs=1)
    assert len(dpo.history["losses"]) == 2
