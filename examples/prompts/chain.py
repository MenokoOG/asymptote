"""Sample with a known answer: one model call per item, so O(k) calls."""
from __future__ import annotations

from collections.abc import Callable

PROMPT = "Translate the following sentence into French:\n{sentence}"


def translate_all(items: list[str], call_model: Callable[[str], str]) -> list[str]:
    results = []
    for item in items:
        results.append(call_model(PROMPT.format(sentence=item)))
    return results
