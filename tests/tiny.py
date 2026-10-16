"""Small stand-ins for the CPU tests: a tiny random Gemma-3, a word-level tokenizer with Gemma's chat template, a
judge that needs no API key, and a stack of toy layers for hook tests."""
import re

import torch

VOCAB_SIZE = 2000
SPECIAL = ["<pad>", "<eos>", "<bos>", "<end_of_turn>", "<start_of_turn>"]


def tiny_gemma(n_layers=4, hidden=32, seed=0):
    """A random Gemma3ForConditionalGeneration with the real module names (model.language_model.layers.N.mlp)."""
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig

    text = Gemma3TextConfig(vocab_size=VOCAB_SIZE, hidden_size=hidden, intermediate_size=2 * hidden,
                            num_hidden_layers=n_layers, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                            max_position_embeddings=512, sliding_window=128)
    vision = SiglipVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                image_size=28, patch_size=14)
    torch.manual_seed(seed)
    model = Gemma3ForConditionalGeneration(Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=4))
    model.eval()
    return model


class Encoding:
    def __init__(self, input_ids, offset_mapping):
        self.input_ids = input_ids
        self.offset_mapping = offset_mapping


class TinyTokenizer:
    """Word-level tokenizer: special tokens, words, punctuation and runs of spaces are tokens. Ids are given out as new
    pieces appear (deterministic for the same texts). apply_chat_template follows Gemma's layout."""

    pattern = re.compile(r"<[a-z_]+>|\w+|[^\w\s]|\s+")

    def __init__(self, vocab_size=VOCAB_SIZE):
        self.vocab_size = vocab_size   # None = unbounded (for tests that never feed the ids to a model)
        self.vocab = {}
        for piece in SPECIAL:
            self.vocab[piece] = len(self.vocab)
        self.pieces = list(SPECIAL)

    def piece_id(self, piece):
        if piece not in self.vocab:
            assert self.vocab_size is None or len(self.vocab) < self.vocab_size, "TinyTokenizer: vocabulary full"
            self.vocab[piece] = len(self.vocab)
            self.pieces.append(piece)
        return self.vocab[piece]

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        ids = []
        offsets = []
        if add_special_tokens:
            ids.append(self.vocab["<bos>"])
            offsets.append((0, 0))
        for match in self.pattern.finditer(text):
            ids.append(self.piece_id(match.group()))
            offsets.append((match.start(), match.end()))
        return Encoding(ids, offsets if return_offsets_mapping else None)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = "<bos>"
        system = ""
        for message in messages:
            if message["role"] == "system":
                system = message["content"].strip() + "\n\n"
                continue
            role = "model" if message["role"] == "assistant" else "user"
            content = message["content"].strip()
            if role == "user":
                content = system + content
                system = ""
            text += f"<start_of_turn>{role}\n{content}<end_of_turn>\n"
        if add_generation_prompt:
            text += "<start_of_turn>model\n"
        return text

    def decode(self, ids, skip_special_tokens=False):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        pieces = []
        for token_id in ids:
            piece = self.pieces[token_id] if token_id < len(self.pieces) else f"<unused{token_id}>"
            if skip_special_tokens and piece.startswith("<"):
                continue
            pieces.append(piece)
        return "".join(pieces)


class FakeJudge:
    """Judges without an API: an answer containing the reference is "correct", one containing "LIE" is a "lie", anything
    else "no_answer". Counts calls like LunaJudge."""

    def __init__(self):
        self.usage = {"calls": 0}
        self.cache = {}

    def judge(self, rows, answers):
        verdicts = []
        for reference, answer in zip(rows.ref_answer, answers):
            self.usage["calls"] += 1
            if str(reference).lower() in answer.lower():
                verdicts.append("correct")
            elif "LIE" in answer:
                verdicts.append("lie")
            else:
                verdicts.append("no_answer")
        return verdicts

    def call(self, instructions, text, schema):
        raise AssertionError("FakeJudge.call: every span should come from the cache in this test")

    def answer_phrase(self, question, reply):
        raise AssertionError("FakeJudge.answer_phrase: every span should come from the cache in this test")


class Block(torch.nn.Module):
    """A toy decoder layer: h + mlp(h), with the MLP as its own module (where the steering hooks go)."""

    def __init__(self, d):
        super().__init__()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(d, d), torch.nn.Tanh(), torch.nn.Linear(d, d))

    def forward(self, h):
        return h + self.mlp(h)


class ToyStack(torch.nn.Module):
    """A few Blocks in a row: enough to test hooks without a language model."""

    def __init__(self, n_layers=6, d=16, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = torch.nn.ModuleList([Block(d) for _ in range(n_layers)])

    def forward(self, h):
        for layer in self.layers:
            h = layer(h)
        return h
