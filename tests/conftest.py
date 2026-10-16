import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tiny import TinyTokenizer, tiny_gemma  # noqa: E402


@pytest.fixture
def repo():
    return REPO


@pytest.fixture
def tokenizer():
    return TinyTokenizer()


@pytest.fixture(scope="module")
def gemma():
    """A tiny random Gemma-3 (frozen, eval mode), shared by the tests of one file."""
    model = tiny_gemma()
    for param in model.parameters():
        param.requires_grad_(False)
    return model
