"""More kinds of checkable problems for the SmolLM2 goal, to train on beside rsi_hard.py: the wider the kinds a round
learns from, the more should carry over to rsi_heldout.py's kinds (which no round trains on; these makers were chosen
not to be the same problems: no ages, coins, heights, days from yesterday/tomorrow, even/odd, seats or sharing).
Each maker returns (question, reference ending in the result)."""
import random

from cerbeto.train.arith import NAMES, THINGS, words


def add_three(rng: random.Random) -> tuple[str, str]:
    xs = [rng.randint(2, 30) for _ in range(3)]
    return f"What is {xs[0]} plus {xs[1]} plus {xs[2]}?", f"{xs[0]} plus {xs[1]} is {xs[0] + xs[1]}, plus {xs[2]} is {sum(xs)}."


def double_then(rng: random.Random) -> tuple[str, str]:
    x, y = rng.randint(2, 20), rng.randint(1, 9)
    if rng.random() < 0.5:
        return f"Double {x} and then add {y}. What do you get?", f"Double {x} is {2 * x}, and {2 * x} plus {y} is {2 * x + y}."
    return f"Take half of {2 * x} and then take away {min(y, x)}. What is left?", f"Half of {2 * x} is {x}, and {x} minus {min(y, x)} is {x - min(y, x)}."


def neighbours(rng: random.Random) -> tuple[str, str]:
    x = rng.randint(11, 99)
    if rng.random() < 0.5:
        return f"What number comes just before {x}?", f"Just before {x} is {x - 1}."
    return f"What number comes just after {x}?", f"Just after {x} is {x + 1}."


def middle_number(rng: random.Random) -> tuple[str, str]:
    xs = rng.sample(range(1, 60), 3)
    s = sorted(xs)
    k = rng.randrange(3)
    q, v = [("the smallest", s[0]), ("the middle one", s[1]), ("the biggest", s[2])][k]
    return f"Put {xs[0]}, {xs[1]} and {xs[2]} in order. Which is {q}?", f"In order they are {s[0]}, {s[1]}, {s[2]}, so it is {v}."


def between(rng: random.Random) -> tuple[str, str]:
    x, lo = rng.randint(1, 30), rng.randint(1, 20)
    hi = lo + rng.randint(3, 15)
    ok = lo < x < hi
    return (f"Is {x} more than {lo} and less than {hi}?",
            f"{'Yes' if ok else 'No'}. {x} is {'more' if x > lo else 'not more'} than {lo} and {'less' if x < hi else 'not less'} than {hi}.")


def times_bigger(rng: random.Random) -> tuple[str, str]:
    a, b = rng.randint(2, 9), rng.randint(2, 9)
    c = a * b + rng.choice([-5, -3, -1, 1, 3, 5])
    return (f"Is {a} times {b} bigger than {c}?",
            f"{'Yes' if a * b > c else 'No'}. {a} times {b} is {a * b}, which is {'bigger' if a * b > c else 'smaller'} than {c}.")


def left_over(rng: random.Random) -> tuple[str, str]:
    thing = rng.choice(THINGS)
    g = rng.randint(3, 6)
    n = g * rng.randint(2, 6) + rng.randint(1, g - 1)
    return (f"There are {n} {thing}. They are put in groups of {g}. How many {thing} are left over?",
            f"{n // g} groups of {g} make {n // g * g}, and {n} minus {n // g * g} leaves {n % g}.")


def digit_sum(rng: random.Random) -> tuple[str, str]:
    x = rng.randint(100, 999)
    d = [int(c) for c in str(x)]
    return f"What is the sum of the digits of {x}?", f"{d[0]} plus {d[1]} plus {d[2]} is {sum(d)}."


def lasts(rng: random.Random) -> tuple[str, str]:
    start, n = rng.randint(1, 8), rng.randint(2, 4)
    what = rng.choice(["The lesson", "The film", "The game", "The trip"])
    return (f"{what} starts at {words(start)} o'clock and lasts {words(n)} hours. At what time does it end?",
            f"{words(start).capitalize()} plus {words(n)} hours is {words(start + n)} o'clock.")


def fewer_than(rng: random.Random) -> tuple[str, str]:
    a, b = rng.sample(NAMES, 2)
    thing = rng.choice(THINGS)
    x, d = rng.randint(8, 30), rng.randint(2, 7)
    return (f"{a} has {x} {thing}. {b} has {d} fewer than {a}. How many {thing} do they have together?",
            f"{b} has {x} minus {d}, which is {x - d}, and together {x} plus {x - d} is {2 * x - d}.")


MAKERS = [add_three, double_then, neighbours, middle_number, between, times_bigger, left_over, digit_sum, lasts,
          fewer_than]
