"""Spec 0021: the arithmetic generator is always right and never asks bench1000's own questions."""
import random
import re

from cerbeto.train import arith

W = {w: i for i, w in enumerate(arith.ONES)} | {w: 10 * i for i, w in enumerate(arith.TENS) if w}


def value(tok: str) -> int:
    if tok.isdigit():
        return int(tok)
    parts = tok.lower().split("-")
    return sum(W[p] for p in parts)


def test_words():
    assert arith.words(0) == "zero" and arith.words(21) == "twenty-one" and arith.words(40) == "forty"
    assert arith.words(305) == "three hundred and five" and arith.words(910) == "nine hundred and ten"


def test_table_answers_are_right():
    rng = random.Random(0)
    num = r"(\d+|[a-z]+(?:-[a-z]+)?)"
    checked = 0
    for _ in range(3000):
        q, a = arith.table(rng)
        m = re.search(rf"{num} (plus|minus|times) {num} (?:is|makes) {num}\.", a.lower())
        if m:                                        # "The answer is r." alone carries no sum to check
            x, op, y, r = value(m.group(1)), m.group(2), value(m.group(3)), value(m.group(4))
            assert r == {"plus": x + y, "minus": x - y, "times": x * y}[op], (q, a)
            checked += 1
    assert checked > 2000


def test_steps_end_right():
    rng = random.Random(1)
    for _ in range(2000):
        q, a = arith.steps(rng)
        x, op, y, r = re.search(r"So (\d+) (plus|minus|times) (\d+) is (\d+)\.$", a).groups()
        x, y, r = int(x), int(y), int(r)
        assert r == {"plus": x + y, "minus": x - y, "times": x * y}[op], a
        assert f"{x}" in q and f"{y}" in q


def test_never_a_bench_question():
    banned = arith.bench_questions()
    assert len(banned) == 100
    rng = random.Random(2)
    assert not any(arith.problem(rng)[0].lower() in banned for _ in range(50_000))
