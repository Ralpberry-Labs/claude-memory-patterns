"""Rough token counting.

Real tokenizers differ by model. For budgeting memory, a conservative estimate
is usually enough: about 4 characters per token for English text. Swap in a
real tokenizer by passing your own `counter` to the classes that accept one.
"""
import math


def count_tokens(text: str) -> int:
    """Estimate tokens as ceil(chars / 4), with a minimum of 1 for non-empty text."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))
