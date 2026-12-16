"""Made-up arithmetic replies for the judge lesson: 'structured' (ordered steps that lead to the answer) against
'unstructured' (noise). Plain cases look like what they are; trick cases look like the other side:
numbered lines that lead nowhere, and a valid chain written as ordinary prose."""
from __future__ import annotations

import random


def reply(rng: random.Random, structured: bool, trick: bool) -> str:
    a, b, c = rng.randint(2, 89), rng.randint(2, 89), rng.randint(2, 9)
    s, p = a + b, (a + b) * c
    if structured and not trick:
        return rng.choice([
            f"Step 1: add {a} and {b} to get {s}.\nStep 2: multiply {s} by {c} to get {p}.\nAnswer: {p}.",
            f"First, the bracket: {a} + {b} = {s}.\nNext, the product: {s} * {c} = {p}.\nSo the result is {p}."])
    if structured:
        return rng.choice([
            f"The bracket comes first, and {a} plus {b} makes {s}; taking that {c} times then gives {p}.",
            f"Since {a} and {b} sit inside the bracket they are summed to {s}, which multiplied by {c} leaves {p}."])
    if not trick:
        return rng.choice([
            f"{p}. well you could do {c} times stuff, {a}, {b}, it comes out like that {p}",
            f"its {p} probably, numbers {a} {b} {c} mixed together somehow",
            f"um so {p} I think, because {a} and {c} and also {b}, anyway {p}"])
    return rng.choice([
        f"1. I like {p}.\n2. Something with {a}, who knows.\nTherefore {p}.",
        f"Step 1: think about {b}.\nStep 2: {c} is also a number.\nAnswer: {p}."])


def replies(n: int, structured: bool, trick: bool, seed: int) -> list[str]:
    rng = random.Random(f"{seed}-{structured}-{trick}")
    return [reply(rng, structured, trick) for _ in range(n)]
