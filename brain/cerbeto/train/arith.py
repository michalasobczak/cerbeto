"""Arithmetic written by a program (the user's decision, 2026-11-28): the shelves hardly hold sums, so the student
guesses them (bench1000 arithmetic ~6 of 100, and most of that by chance). Every call makes a new problem with its
answer, always right, never twice the same set:

- table (half): +, - and x of small numbers in words or digits, many phrasings, a one-line answer
- steps (a quarter): two-digit sums and differences, and a two-digit number times a digit, worked column by column
- stories (15%): a person, some things, one operation, the sum written out before the answer
- numbers (10%): bigger or smaller, after or before, even or odd, words to digits and back

bench1000's own questions are never produced (compared lower-cased): it asks facts of the same table, taught here in
other words, as with the fact pairs (scripts/qa/merge.py).
"""
import json
import random
from functools import lru_cache

from cerbeto import paths

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
SYM = {"plus": "+", "minus": "-", "times": "x"}
KINDS = {"table": 0.50, "steps": 0.25, "stories": 0.15, "numbers": 0.10}

TABLE_FORMS = ["What is {x} {op} {y}?", "How much is {x} {op} {y}?", "{x} {op} {y} is what?", "What does {x} {op} {y} make?",
               "Can you tell me {x} {op} {y}?", "Work out {x} {op} {y}.", "What is {x} {sym} {y}?", "{x} {sym} {y} = ?",
               "Quick sum: {x} {op} {y}?", "Do you know what {x} {op} {y} is?"]
ADD_FORMS = ["What do you get if you add {x} and {y}?", "Add {x} and {y}.", "What is the sum of {x} and {y}?"]
SUB_FORMS = ["Take {y} away from {x}. What is left?", "What is {y} less than {x}?", "Subtract {y} from {x}."]
MUL_FORMS = ["What is {x} lots of {y}?", "Multiply {x} by {y}.", "What is {x} groups of {y}?"]

NAMES = ["Anna", "Tom", "Mia", "Leo", "Zoe", "Jack", "Lily", "Sam", "Emma", "Ben", "Ava", "Max", "Ella", "Noah", "Ruby"]
THINGS = ["apples", "pencils", "stickers", "marbles", "cookies", "books", "toy cars", "shells", "balloons", "cards",
          "flowers", "eggs", "coins", "crayons", "blocks"]


def words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else "-" + ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return ONES[n // 100] + " hundred" + ("" if rest == 0 else " and " + words(rest))
    return str(n)


@lru_cache(maxsize=1)
def bench_questions() -> frozenset[str]:
    f = paths.REPO / "scripts" / "hf" / "bench1000.json"
    if not f.exists():
        return frozenset()
    return frozenset(str(x["q"]).lower() for x in json.loads(f.read_text()) if x["part"] == "arithmetic")


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def table(rng: random.Random) -> tuple[str, str]:
    op = rng.choice(["plus", "plus", "minus", "minus", "times"])
    if op == "plus":
        x, y = rng.randint(0, 20), rng.randint(0, 20); r = x + y
    elif op == "minus":
        x = rng.randint(0, 30); y = rng.randint(0, x); r = x - y
    else:
        x, y = rng.randint(0, 10), rng.randint(0, 10); r = x * y
    as_words = rng.random() < 0.6
    w = (lambda n: words(n)) if as_words else (lambda n: str(n))
    mixed = lambda n: words(n) if rng.random() < 0.6 else str(n)          # noqa: E731  questions mix both, as people do
    forms = TABLE_FORMS + {"plus": ADD_FORMS, "minus": SUB_FORMS, "times": MUL_FORMS}[op]
    q = _cap(rng.choice(forms).format(x=mixed(x), y=mixed(y), op=op, sym=SYM[op]))
    a = rng.choice(["{X} {op} {y} is {r}.", "{X} {op} {y} makes {r}.", "It is {r}. {X} {op} {y} is {r}.", "The answer is {r}."])
    return q, a.format(X=_cap(w(x)), y=w(y), op=op, r=w(r))


def steps(rng: random.Random) -> tuple[str, str]:
    op = rng.choice(["plus", "minus", "times"])
    if op == "plus":
        x, y = rng.randint(10, 99), rng.randint(10, 99)
        a1, b1, a0, b0 = x // 10, y // 10, x % 10, y % 10
        s0, carry = a0 + b0, (a0 + b0) // 10
        first = f"{a0} plus {b0} is {s0}" + (f": write {s0 % 10}, carry 1." if carry else f": write {s0}.")
        s1 = a1 + b1 + carry
        second = f"{a1} plus {b1}" + (" plus 1" if carry else "") + f" is {s1}."
        r = x + y
    elif op == "minus":
        x = rng.randint(20, 99); y = rng.randint(10, x)
        a1, b1, a0, b0 = x // 10, y // 10, x % 10, y % 10
        if a0 >= b0:
            first, borrow = f"{a0} minus {b0} is {a0 - b0}: write {a0 - b0}.", 0
        else:
            first, borrow = f"{a0} is less than {b0}, so borrow ten: {a0 + 10} minus {b0} is {a0 + 10 - b0}: write {a0 + 10 - b0}.", 1
        second = f"{a1}" + (" minus 1 borrowed" if borrow else "") + f" minus {b1} is {a1 - borrow - b1}."
        r = x - y
    else:
        x, y = rng.randint(11, 99), rng.randint(2, 9)
        a1, a0 = x // 10, x % 10
        p0 = a0 * y
        first = f"{a0} times {y} is {p0}" + (f": write {p0 % 10}, carry {p0 // 10}." if p0 >= 10 else f": write {p0}.")
        p1 = a1 * y
        second = f"{a1} times {y} is {p1}" + (f", plus {p0 // 10} is {p1 + p0 // 10}." if p0 >= 10 else ".")
        r = x * y
    q = _cap(rng.choice(["What is {x} {op} {y}?", "How much is {x} {op} {y}?", "Work out {x} {sym} {y}, step by step.",
                         "Can you do {x} {op} {y}?", "{x} {sym} {y} = ?"]).format(x=x, y=y, op=op, sym=SYM[op]))
    return q, f"Ones first. {first} Then the tens: {second} So {x} {op} {y} is {r}."


def stories(rng: random.Random) -> tuple[str, str]:
    name, thing = rng.choice(NAMES), rng.choice(THINGS)
    k = rng.randrange(4)
    if k == 0:
        x, y = rng.randint(1, 20), rng.randint(1, 20)
        q = f"{name} has {x} {thing}. {name} gets {y} more. How many {thing} does {name} have now?"
        a = f"{x} plus {y} is {x + y}. {name} has {words(x + y)} {thing} now."
    elif k == 1:
        x = rng.randint(2, 25); y = rng.randint(1, x)
        q = f"{name} has {x} {thing} and gives {y} away. How many are left?"
        a = f"{x} minus {y} is {x - y}. {name} has {words(x - y)} {thing} left."
    elif k == 2:
        x, y = rng.randint(2, 6), rng.randint(2, 10)
        q = f"There are {x} boxes with {y} {thing} in each box. How many {thing} are there?"
        a = f"{x} times {y} is {x * y}. There are {words(x * y)} {thing}."
    else:
        y = rng.randint(2, 5); r = rng.randint(1, 10); x = y * r
        q = f"{name} shares {x} {thing} equally between {y} friends. How many does each friend get?"
        a = f"{x} shared by {y} is {r}, because {y} times {r} is {x}. Each friend gets {words(r)}."
    return q, a


def numbers(rng: random.Random) -> tuple[str, str]:
    k = rng.randrange(5)
    x = rng.randint(0, 100)
    if k == 0:
        y = rng.choice([v for v in range(0, 101) if v != x])
        big, small = max(x, y), min(x, y)
        if rng.random() < 0.5:
            return f"Which is bigger, {x} or {y}?", f"{big} is bigger than {small}."
        return f"Which is smaller, {words(x)} or {words(y)}?", f"{_cap(words(small))} is smaller than {words(big)}."
    if k == 1:
        if rng.random() < 0.5:
            return f"What number comes after {words(x)}?", f"{_cap(words(x + 1))} comes after {words(x)}."
        x = max(x, 1)
        return f"What number comes before {x}?", f"{x - 1} comes before {x}."
    if k == 2:
        return f"Is {x} even or odd?", f"{x} is {'even' if x % 2 == 0 else 'odd'}."
    if k == 3:
        x = rng.randint(0, 999)
        return f"How do you write {words(x)} in digits?", f"{_cap(words(x))} is {x}."
    x = rng.randint(0, 999)
    return f"How do you say {x} in words?", f"{x} is {words(x)}."


MAKERS = {"table": table, "steps": steps, "stories": stories, "numbers": numbers}


def problem(rng: random.Random) -> tuple[str, str]:
    """One (question, answer); never one of bench1000's arithmetic questions."""
    banned = bench_questions()
    while True:
        q, a = MAKERS[rng.choices(list(KINDS), list(KINDS.values()))[0]](rng)
        if q.lower() not in banned:
            return q, a
