"""Held-out reasoning tasks for the SmolLM2 goal: kinds of problems no round trains on (never in rsi_round.py's kinds),
so a gain here is reasoning that carries over, not a learnt template. Each maker returns (question, reference); the
reference ends with the result `rsi_tasks.right` compares (the last number, name or day; yes/no by the first word)."""
import random

from cerbeto.train.arith import NAMES, THINGS, words
from cerbeto.train.skills import DAYS


def ages(rng: random.Random) -> tuple[str, str]:
    """Three ages linked by older/younger."""
    a, b, c = rng.sample(NAMES, 3)
    x, d1, d2 = rng.randint(4, 12), rng.randint(1, 6), rng.randint(1, 6)
    y = x + d1
    if rng.random() < 0.5:
        return (f"{a} is {x} years old. {b} is {d1} years older than {a}. {c} is {d2} years older than {b}. How old is {c}?",
                f"{b} is {x} plus {d1}, which is {y}, and {c} is {y} plus {d2}, which is {y + d2}.")
    d2 = min(d2, y - 1)
    return (f"{a} is {x} years old. {b} is {d1} years older than {a}. {c} is {d2} years younger than {b}. How old is {c}?",
            f"{b} is {x} plus {d1}, which is {y}, and {c} is {y} minus {d2}, which is {y - d2}.")


def coins(rng: random.Random) -> tuple[str, str]:
    """Money from coins of two values."""
    who = rng.choice(NAMES)
    v1, v2 = rng.sample([1, 2, 5, 10], 2)
    n1, n2 = rng.randint(2, 6), rng.randint(2, 6)
    return (f"{who} has {n1} coins worth {v1} each and {n2} coins worth {v2} each. How much money does {who} have?",
            f"{n1} times {v1} is {n1 * v1}, {n2} times {v2} is {n2 * v2}, together {n1 * v1 + n2 * v2}.")


def heights(rng: random.Random) -> tuple[str, str]:
    """Who is tallest or shortest, from numbers."""
    people = rng.sample(NAMES, 3)
    hs = rng.sample(range(110, 160), 3)
    facts = " ".join(f"{p} is {h} centimetres tall." for p, h in zip(people, hs))
    if rng.random() < 0.5:
        return f"{facts} Who is the tallest?", f"The biggest number is {max(hs)}, so the tallest is {people[hs.index(max(hs))]}."
    return f"{facts} Who is the shortest?", f"The smallest number is {min(hs)}, so the shortest is {people[hs.index(min(hs))]}."


def day_shift(rng: random.Random) -> tuple[str, str]:
    """Today from yesterday, tomorrow or the day after tomorrow."""
    d = rng.randrange(7)
    word, off = rng.choice([("yesterday was", -1), ("tomorrow is", 1), ("the day after tomorrow is", 2),
                            ("the day before yesterday was", -2)])
    return (f"If {word} {DAYS[(d + off) % 7]}, what day is it today?", f"Moving back from {DAYS[(d + off) % 7]} gives {DAYS[d]}.")


def evens(rng: random.Random) -> tuple[str, str]:
    """How many even (or odd) numbers in a list."""
    xs = [rng.randint(1, 20) for _ in range(rng.randint(5, 7))]
    kind = rng.choice(["even", "odd"])
    n = sum((x % 2 == 0) == (kind == "even") for x in xs)
    return f"How many {kind} numbers are there in {', '.join(map(str, xs))}?", f"The {kind} numbers are counted, that is {n}."


def seats(rng: random.Random) -> tuple[str, str]:
    """Three in a row, left of each other; who is in the middle, or at an end."""
    a, b, c = rng.sample(NAMES, 3)                       # a, b, c from left to right
    facts = [f"{a} sits to the left of {b}.", f"{b} sits to the left of {c}."]
    rng.shuffle(facts)
    k = rng.randrange(3)
    q, who = [("Who sits in the middle?", b), ("Who sits on the far left?", a), ("Who sits on the far right?", c)][k]
    return f"{' '.join(facts)} {q}", f"From left to right they are {a}, {b}, {c}, so it is {who}."


def share_left(rng: random.Random) -> tuple[str, str]:
    """Share equally, then some are eaten or lost."""
    who, thing = rng.choice(NAMES), rng.choice(THINGS)
    n, each = rng.randint(2, 4), rng.randint(3, 6)
    lost = rng.randint(1, each - 1)
    return (f"{n * each} {thing} are shared equally among {words(n)} children. Then {who} loses {lost} of them. "
            f"How many {thing} does {who} have now?",
            f"{n * each} divided by {n} is {each}, and {each} minus {lost} is {each - lost}.")


MAKERS = [ages, coins, heights, day_shift, evens, seats, share_left]
