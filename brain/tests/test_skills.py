"""Spec 0021: the skills generator (logic, time, form) is right and never asks bench1000's own questions."""
import random
import re

from cerbeto.train import skills


def test_orders_and_rules_answer_consistently():
    rng = random.Random(0)
    for _ in range(3000):
        q, a = skills.order(rng)
        facts = re.findall(r"(\w+) is (\w+) than (\w+)\.", q.split("?")[0])
        rel = facts[0][1]
        above = {x: y for x, _, y in facts}                    # x is directly more than y
        rank, x = {}, (set(above) - set(above.values())).pop()
        while x:
            rank[x] = len(rank); x = above.get(x)
        m = re.search(rf"Is (\w+) {rel} than (\w+)\?$", q)
        if m:
            a1, b1 = m.groups()
            assert a.startswith("Yes" if rank[a1] < rank[b1] else "No"), (q, a)
        elif "Who is the" in q:
            who = re.search(r"so (\w+) is the", a).group(1)
            assert who in rank and (rank[who] == 0 or rank[who] == len(rank) - 1), (q, a)
    for _ in range(1000):
        q, a = skills.rule(rng)
        assert a.split(".")[0] in ("Yes", "No", "We do not know")


def test_time_and_units():
    rng = random.Random(1)
    for _ in range(2000):
        q, a = skills.units(rng)
        m = re.search(r"are (\d+) times (\d+), which is (\d+)", a)
        if m:
            assert int(m.group(1)) * int(m.group(2)) == int(m.group(3))
    for _ in range(2000):
        q, a = skills.calendar(rng)
        m = re.match(r"(?:Which|What is the|Name the) day (?:is )?(after|before) (\w+)", q)
        if m:
            i = skills.DAYS.index(m.group(2).rstrip("?."))
            assert skills.DAYS[(i + (1 if m.group(1) == "after" else -1)) % 7] in a


def test_never_a_bench_question():
    banned = skills.bench_questions()
    assert len(banned) > 900
    rng = random.Random(2)
    assert not any(skills.problem(rng)[0].lower() in banned for _ in range(50_000))
