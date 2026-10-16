"""Jev (TypeSafe System One): ask one question with a fixed set of answers.

    from jev import classify_many
    res = asyncio.run(classify_many(texts, question, answers))   # res[i].answer

Key: TYPESAFE_API_KEY, else pipeline/lib/.jev_key.txt (gitignored; never printed).
"""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from typesafe_sdk import AsyncTypeSafeClient, Choice

HERE = Path(__file__).resolve().parent
MODEL = "jev-latest"


def load_api_key(path: Path = HERE / ".jev_key.txt") -> None:
    """Set TYPESAFE_API_KEY from the key file unless it is already in the environment."""
    if not os.environ.get("TYPESAFE_API_KEY"):
        os.environ["TYPESAFE_API_KEY"] = path.read_text().strip()


Answers = list[str] | dict[str, str | None]  # answer names, or answer -> description


@dataclass
class Classification:
    answer: str                       # most likely answer
    probabilities: dict[str, float]   # every answer's probability
    confidence: float                 # 0-1, how concentrated the distribution is


async def classify_many(
    states: list[Any], question: str | dict, answers: Answers,
    concurrency: int = 16, model: str = MODEL,
) -> list[Classification]:
    """Ask `question` about each state (text or JSON) and return Jev's answer for each, in order."""
    criteria = answers if isinstance(answers, dict) else {a: None for a in answers}
    load_api_key()
    sem = asyncio.Semaphore(concurrency)

    async with AsyncTypeSafeClient(model=model) as client:
        async def one(state: Any) -> Classification:
            async with sem:
                r = await client.system_one(state, {"q": Choice(instructions=question, criteria=criteria)})
            a = r.choices["q"]
            return Classification(a.choice, dict(a.probabilities), a.confidence)

        return await asyncio.gather(*(one(s) for s in states))


def classify(state: Any, question: str | dict, answers: Answers, model: str = MODEL) -> Classification:
    """Single-item convenience wrapper around `classify_many`."""
    return asyncio.run(classify_many([state], question, answers, model=model))[0]
