"""Small skills written by a program (the user's decision, 2026-11-28), beside `arith.py`. Every call makes a new problem
with its answer, always right:

- logic (40%): orders (taller, older, ...) over three or four people, all/no rules over made-up kinds, counting things
  of a kind in a list, number patterns; the answer says the steps before the result
- time (35%): days and months before, after and some days on, seasons, hours on a clock, units of time, length and mass
- form (25%): instructions about the shape of the answer: one word, yes or no, true or false, a list of three, repeat,
  spell, put in order

None of bench1000's own questions is produced (any part, compared lower-cased); the calendar facts it asks are taught
here in other words, as with the fact pairs and arith.py.
"""
import json
import random
from functools import lru_cache

from cerbeto import paths
from cerbeto.train.arith import NAMES, words

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]
SEASONS = ["spring", "summer", "autumn", "winter"]
SEASON_MONTHS = {"spring": "March, April and May", "summer": "June, July and August",
                 "autumn": "September, October and November", "winter": "December, January and February"}
COMPARE = [("taller", "tallest", "shorter", "shortest"), ("older", "oldest", "younger", "youngest"),
           ("faster", "fastest", "slower", "slowest"), ("heavier", "heaviest", "lighter", "lightest")]
MADE_UP = ["blick", "zorp", "flim", "tove", "glim", "snarf", "wug", "dax", "fep", "lorp", "mib", "quan"]
PROPS = [("are green", "is green", "Is {x} green?"), ("can swim", "can swim", "Can {x} swim?"),
         ("have six legs", "has six legs", "Does {x} have six legs?"), ("live in caves", "lives in caves", "Does {x} live in caves?"),
         ("eat leaves", "eats leaves", "Does {x} eat leaves?"), ("can sing", "can sing", "Can {x} sing?")]
THINGS = [("ball", "toy"), ("car", "toy"), ("doll", "toy"), ("kite", "toy"), ("apple", "fruit"), ("banana", "fruit"),
          ("pear", "fruit"), ("orange", "fruit"), ("dog", "animal"), ("cat", "animal"), ("horse", "animal"), ("duck", "animal"),
          ("carrot", "vegetable"), ("potato", "vegetable"), ("onion", "vegetable")]
COLOURS = ["red", "blue", "green", "yellow", "white", "black"]
WORDS = ["cat", "sun", "tree", "book", "milk", "fish", "bird", "door", "hand", "rain", "star", "boat", "cake", "moon"]
KINDS = {"logic": 0.40, "time": 0.35, "form": 0.25}


@lru_cache(maxsize=1)
def bench_questions() -> frozenset[str]:
    f = paths.REPO / "scripts" / "hf" / "bench1000.json"
    if not f.exists():
        return frozenset()
    return frozenset(str(x["q"]).lower() for x in json.loads(f.read_text()))


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def _list(xs: list[str]) -> str:
    return ", ".join(xs[:-1]) + " and " + xs[-1] if len(xs) > 1 else xs[0]


# --- logic ----------------------------------------------------------------------------------------------------------
def order(rng: random.Random) -> tuple[str, str]:
    more, most, less, least = rng.choice(COMPARE)
    people = rng.sample(NAMES, rng.choice([3, 3, 4]))           # people[0] is the most
    facts = [f"{people[i]} is {more} than {people[i + 1]}." for i in range(len(people) - 1)]
    rng.shuffle(facts)
    told = " ".join(facts)
    k = rng.randrange(3)
    if k == 0:
        return f"{told} Who is the {most}?", f"{people[0]} is {more} than everyone else, so {people[0]} is the {most}."
    if k == 1:
        return f"{told} Who is the {least}?", f"Everyone is {more} than {people[-1]}, so {people[-1]} is the {least}."
    i, j = sorted(rng.sample(range(len(people)), 2))
    if rng.random() < 0.5:
        a, b, ans = people[i], people[j], "Yes"
        if j == i + 1:
            return f"{told} Is {a} {more} than {b}?", f"{ans}. We are told that {a} is {more} than {b}."
        why = " and ".join(f"{people[t]} is {more} than {people[t + 1]}" for t in range(i, j))
        return f"{told} Is {a} {more} than {b}?", f"{ans}. {why}, so {a} is {more} than {b}."
    a, b = people[j], people[i]
    return f"{told} Is {a} {more} than {b}?", f"No. {b} is {more} than {a}, so {a} is {less} than {b}."


def rule(rng: random.Random) -> tuple[str, str]:
    kind = rng.choice(MADE_UP)
    plural, single, ask = rng.choice(PROPS)
    name = rng.choice(NAMES)
    who = rng.choice([name, f"{name}'s pet", "this animal"])
    if rng.random() < 0.6:
        q = f"All {kind}s {plural}. {_cap(who)} is a {kind}. {ask.format(x=who)}"
        return q, f"Yes. All {kind}s {plural}, and {who} is a {kind}, so {who} {single}."
    if rng.random() < 0.5:
        q = f"No {kind}s {plural}. {_cap(who)} is a {kind}. {ask.format(x=who)}"
        neg = single.replace("is ", "is not ").replace("can ", "cannot ").replace("has ", "does not have ").replace(
            "lives", "does not live").replace("eats", "does not eat")
        return q, f"No. No {kind}s {plural}, and {who} is a {kind}, so {who} {neg}."
    other = rng.choice([m for m in MADE_UP if m != kind])
    q = f"All {kind}s {plural}. {_cap(who)} is a {other}. {ask.format(x=who)}"
    return q, f"We do not know. We are only told about {kind}s, and {who} is a {other}."


def count(rng: random.Random) -> tuple[str, str]:
    group = rng.choice(["toy", "fruit", "animal", "vegetable"])
    picks = rng.sample(THINGS, rng.randint(3, 6))
    items = [f"a {rng.choice(COLOURS if g == 'toy' else ['big', 'small', 'little'])} {t}" for t, g in picks]
    mine = [t for t, g in picks if g == group]
    n = len(mine)
    q = f"I have {_list(items)}. How many {'fruits' if group == 'fruit' else group + 's'} do I have?"
    if n == 0:
        return q, f"None. There is no {group} in the list."
    return q, f"The {'ones' if n > 1 else 'one'} that {'are' if n > 1 else 'is'} {'a ' if n == 1 else ''}{group}{'s' if n > 1 else ''}: {_list(mine)}. That is {words(n)}."


def pattern(rng: random.Random) -> tuple[str, str]:
    start, step = rng.randint(0, 20), rng.choice([1, 2, 3, 5, 10])
    if rng.random() < 0.3:
        start, step = start + 5 * step, -step
    xs = [start + i * step for i in range(5)]
    q = rng.choice(["What comes next: {s}, ...?", "{s}, what number comes next?", "Continue the pattern: {s}."]).format(
        s=", ".join(map(str, xs[:4])))
    return q, f"It goes {'up' if step > 0 else 'down'} by {abs(step)} each time, so next is {xs[4]}."


# --- time and units -------------------------------------------------------------------------------------------------
def calendar(rng: random.Random) -> tuple[str, str]:
    k = rng.randrange(6)
    if k == 0:
        i = rng.randrange(7)
        rel, d = rng.choice([("tomorrow", 1), ("yesterday", -1), ("the day after tomorrow", 2), ("the day before yesterday", -2)])
        verb = "is" if d > 0 else "was"
        return (f"If today is {DAYS[i]}, what day {verb} {rel}?",
                f"{_cap(rel)} {verb} {DAYS[(i + d) % 7]}.")
    if k == 1:
        i, n = rng.randrange(7), rng.randint(3, 10)
        return (f"Today is {DAYS[i]}. What day will it be in {words(n)} days?",
                f"{words(n).capitalize()} days after {DAYS[i]} is {DAYS[(i + n) % 7]}." if n % 7 else
                f"Seven days is a whole week, so it will be {DAYS[i]} again.")
    if k == 2:
        i = rng.randrange(7); after = rng.random() < 0.5
        q = rng.choice(["Which day is {w} {d}?", "Name the day {w} {d}.", "What is the day {w} {d}?"]).format(
            w="after" if after else "before", d=DAYS[i])
        return q, f"The day {'after' if after else 'before'} {DAYS[i]} is {DAYS[(i + (1 if after else -1)) % 7]}."
    if k == 3:
        i = rng.randrange(12); after = rng.random() < 0.5
        q = rng.choice(["Which month is {w} {m}?", "Name the month {w} {m}.", "What is the month {w} {m}?"]).format(
            w="after" if after else "before", m=MONTHS[i])
        return q, f"The month {'after' if after else 'before'} {MONTHS[i]} is {MONTHS[(i + (1 if after else -1)) % 12]}."
    if k == 4:
        s = rng.choice(SEASONS)
        if rng.random() < 0.5:
            return f"Which months are in {s}?", f"In places like Britain, {s} is {SEASON_MONTHS[s]}."
        i = SEASONS.index(s)
        return f"Which season is after {s}?", f"After {s} comes {SEASONS[(i + 1) % 4]}."
    i = rng.randrange(12)
    return f"In which season is {MONTHS[i]}?", next(f"{MONTHS[i]} is in {s}." for s, m in SEASON_MONTHS.items() if MONTHS[i] in m)


def clock(rng: random.Random) -> tuple[str, str]:
    h, n = rng.randint(1, 12), rng.randint(1, 8)
    if rng.random() < 0.6:
        r = (h + n - 1) % 12 + 1
        return (f"It is {words(h)} o'clock. What time will it be in {words(n)} hours?",
                f"{_cap(words(h))} plus {words(n)} hours is {words(r)} o'clock." if h + n <= 12 else
                f"After twelve the clock starts again, so it will be {words(r)} o'clock.")
    r = (h - n - 1) % 12 + 1
    return f"It is {words(h)} o'clock now. What time was it {words(n)} hours ago?", f"{words(n).capitalize()} hours before {words(h)} o'clock it was {words(r)} o'clock."


UNITS = [("minutes", "hour", 60), ("seconds", "minute", 60), ("hours", "day", 24), ("days", "week", 7),
         ("months", "year", 12), ("centimetres", "metre", 100), ("metres", "kilometre", 1000), ("grams", "kilogram", 1000)]


def units(rng: random.Random) -> tuple[str, str]:
    small, big, f = rng.choice(UNITS)
    n = rng.choice([1, 1, 2, 3, 4, 5])
    if n == 1:
        q = rng.choice(["How many {s} make one {b}?", "One {b} is how many {s}?"]).format(s=small, b=big)
        return q, f"One {big} is {words(f)} {small}."
    return (f"How many {small} are in {words(n)} {big}s?",
            f"One {big} is {f} {small}, so {words(n)} {big}s are {n} times {f}, which is {n * f} {small}.")


# --- form -----------------------------------------------------------------------------------------------------------
def form(rng: random.Random) -> tuple[str, str]:
    k = rng.randrange(8)
    x, y = rng.sample(range(1, 50), 2)
    if k == 0:
        return f"Answer with one word: which is bigger, {words(x)} or {words(y)}?", f"{_cap(words(max(x, y)))}."
    if k == 1:
        return f"Answer yes or no: is {x} bigger than {y}?", "Yes." if x > y else "No."
    if k == 2:
        i = rng.randrange(7); j = (i + rng.choice([1, 1, 2, 3])) % 7
        true = j == (i + 1) % 7
        return f"True or false: {DAYS[j]} comes right after {DAYS[i]}.", "True." if true else f"False. {DAYS[(i + 1) % 7]} comes right after {DAYS[i]}."
    if k == 3:
        what, xs = rng.choice([("days of the week", DAYS), ("months", MONTHS), ("colours", COLOURS),
                               ("animals", ["dog", "cat", "horse", "duck", "cow", "sheep"]),
                               ("fruits", ["apple", "banana", "pear", "orange", "grape", "plum"])])
        three = rng.sample(xs, 3) if what not in ("days of the week", "months") else xs[(s := rng.randrange(len(xs) - 2)):s + 3]
        return f"Name three {what}.", f"{_cap(_list(three))}."
    if k == 4:
        phrase = " ".join(rng.sample(WORDS, rng.randint(2, 4)))
        return f"Repeat after me: {phrase}.", f"{_cap(phrase)}."
    if k == 5:
        w = rng.choice(WORDS)
        return f"How do you spell {w}?", f"{_cap(w)} is spelled {'-'.join(w.upper())}."
    if k == 6:
        xs = rng.sample(range(1, 30), rng.randint(3, 5))
        up = rng.random() < 0.5
        return (f"Put these in order from {'smallest to biggest' if up else 'biggest to smallest'}: {', '.join(map(str, xs))}.",
                f"{', '.join(map(str, sorted(xs, reverse=not up)))}.")
    w, n = rng.choice(WORDS), rng.randint(2, 4)
    return f"Say the word {w} {words(n)} times.", ", ".join([_cap(w)] + [w] * (n - 1)) + "."


MAKERS = {"logic": [order, order, rule, count, pattern], "time": [calendar, calendar, clock, units], "form": [form]}


def problem(rng: random.Random) -> tuple[str, str]:
    """One (question, answer); never one of bench1000's questions."""
    banned = bench_questions()
    while True:
        q, a = rng.choice(MAKERS[rng.choices(list(KINDS), list(KINDS.values()))[0]])(rng)
        if q.lower() not in banned:
            return q, a
