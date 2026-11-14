"""Unsteered greedy control for test_v6.

Situational arms are picked by a stored base reply sampled at temperature 1 while the test decodes greedily,
so an unsteered greedy row on the same rows is the reference for every method.
"""


def load_saved(path, model, tokenizer):
    """Ignore path and return sign -> None, so V6Evaluator generates with Gemma as it is (greedy)."""
    return lambda sign: None
