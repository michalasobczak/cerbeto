"""Harder reasoning tasks for spec 0022: several steps each, so the student gets them right sometimes, not always
(skills.py's one-step problems are right 8 of 8). Each maker returns (question, reference); the reference ends with
the result, which `rsi_tasks.right` compares (the last number, name, day or month; yes/no by the first word).
The references are only for checking: a round trains on the student's own right answers."""
import random

from cerbeto.train.arith import NAMES, THINGS, words
from cerbeto.train.skills import COMPARE, DAYS, MADE_UP, MONTHS, PROPS, THINGS as KINDS_OF


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def order_long(rng: random.Random) -> tuple[str, str]:
    """Five or six people, comparisons shuffled; who is the most, the least, or in a given place."""
    more, most, less, least = rng.choice(COMPARE)
    people = rng.sample(NAMES, rng.choice([5, 6]))           # people[0] is the most
    facts = [f"{people[i]} is {more} than {people[i + 1]}." for i in range(len(people) - 1)]
    rng.shuffle(facts)
    k = rng.randrange(3)
    if k == 0:
        return f"{' '.join(facts)} Who is the {most}?", f"The order is {', '.join(people)}, so the {most} is {people[0]}."
    if k == 1:
        return f"{' '.join(facts)} Who is the {least}?", f"The order is {', '.join(people)}, so the {least} is {people[-1]}."
    i = rng.randrange(1, len(people) - 1)
    place = ["first", "second", "third", "fourth", "fifth"][i]
    return (f"{' '.join(facts)} Who is the {place} {most}?",
            f"The order is {', '.join(people)}, so the {place} {most} is {people[i]}.")


def order_far(rng: random.Random) -> tuple[str, str]:
    """Is A more than B, three or four links apart in a shuffled chain."""
    more, most, less, least = rng.choice(COMPARE)
    people = rng.sample(NAMES, rng.choice([5, 6]))
    facts = [f"{people[i]} is {more} than {people[i + 1]}." for i in range(len(people) - 1)]
    rng.shuffle(facts)
    i = rng.randrange(0, len(people) - 3)
    j = rng.randrange(i + 3, len(people))
    if rng.random() < 0.5:
        return (f"{' '.join(facts)} Is {people[i]} {more} than {people[j]}?",
                f"Yes. Going down the chain from {people[i]} we reach {people[j]}, so {people[i]} is {more}.")
    return (f"{' '.join(facts)} Is {people[j]} {more} than {people[i]}?",
            f"No. {people[i]} is {more} than {people[j]}, so {people[j]} is {less}.")


def rule_chain(rng: random.Random) -> tuple[str, str]:
    """Two rules chained: all A are B, all B have P; x is an A."""
    a, b = rng.sample(MADE_UP, 2)
    plural, single, ask = rng.choice(PROPS)
    who = rng.choice(NAMES)
    if rng.random() < 0.6:
        return (f"All {a}s are {b}s. All {b}s {plural}. {who} is a {a}. {ask.format(x=who)}",
                f"Yes. {who} is a {a}, all {a}s are {b}s, and all {b}s {plural}, so {who} {single}.")
    return (f"All {a}s are {b}s. No {b}s {plural}. {who} is a {a}. {ask.format(x=who)}",
            f"No. {who} is a {a}, so {who} is a {b}, and no {b}s {plural}.")


def days_far(rng: random.Random) -> tuple[str, str]:
    """A day more than a week away, forward or back."""
    d, n = rng.randrange(7), rng.randint(8, 20)
    if rng.random() < 0.5:
        return (f"Today is {DAYS[d]}. What day will it be in {words(n)} days?",
                f"{words(n).capitalize()} days is {n // 7} week{'s' if n // 7 > 1 else ''} and {n % 7} days, "
                f"so it will be {DAYS[(d + n) % 7]}.")
    return (f"Today is {DAYS[d]}. What day was it {words(n)} days ago?",
            f"{words(n).capitalize()} days back is {n // 7} week{'s' if n // 7 > 1 else ''} and {n % 7} days, "
            f"so it was {DAYS[(d - n) % 7]}.")


def months_wrap(rng: random.Random) -> tuple[str, str]:
    """A month some months on or back, across the new year."""
    m, n = rng.randrange(12), rng.randint(3, 11)
    if rng.random() < 0.5:
        return f"What month is {words(n)} months after {MONTHS[m]}?", f"Counting on {n} months from {MONTHS[m]} gives {MONTHS[(m + n) % 12]}."
    return f"What month was it {words(n)} months before {MONTHS[m]}?", f"Counting back {n} months from {MONTHS[m]} gives {MONTHS[(m - n) % 12]}."


def clock_wrap(rng: random.Random) -> tuple[str, str]:
    """Hours on a twelve-hour clock, more than twelve on or some back."""
    h = rng.randint(1, 12)
    if rng.random() < 0.5:
        n = rng.randint(13, 23)
        end = (h + n - 1) % 12 + 1
        return (f"It is {words(h)} o'clock. What time will it be in {words(n)} hours?",
                f"Twelve hours brings the clock back to {words(h)}, and {n - 12} more makes {words(end)} o'clock.")
    n = rng.randint(3, 11)
    end = (h - n - 1) % 12 + 1
    return (f"It is {words(h)} o'clock. What time was it {words(n)} hours ago?",
            f"Going back {n} hours from {words(h)} gives {words(end)} o'clock.")


def units_times(rng: random.Random) -> tuple[str, str]:
    """A unit times a number, beyond the table of one."""
    unit, per, small = rng.choice([("hours", 60, "minutes"), ("minutes", 60, "seconds"), ("days", 24, "hours"),
                                   ("weeks", 7, "days"), ("years", 12, "months"), ("metres", 100, "centimetres")])
    n = rng.randint(2, 9)
    return f"How many {small} are in {words(n)} {unit}?", f"One {unit[:-1]} is {per} {small}, so {n} {unit} are {n} times {per}, which is {n * per}."


def story_two(rng: random.Random) -> tuple[str, str]:
    """Two operations in a row: get and give, groups and some lost, share after getting."""
    who, other, thing = rng.choice(NAMES), rng.choice(NAMES), rng.choice(THINGS)
    k = rng.randrange(3)
    if k == 0:
        a, b = rng.randint(10, 30), rng.randint(2, 9)
        c = rng.randint(2, a - b + 8)
        b, c = b, min(c, a + b - 1)
        return (f"{who} has {a} {thing}. {who} gets {b} more and then gives {c} to {other}. How many {thing} does {who} have now?",
                f"{a} plus {b} is {a + b}, and {a + b} minus {c} is {a + b - c}. {who} has {a + b - c} {thing}.")
    if k == 1:
        g, e = rng.randint(3, 9), rng.randint(3, 9)
        lost = rng.randint(1, g * e - 1)
        return (f"There are {g} boxes with {e} {thing} in each box. {lost} {thing} are lost. How many {thing} are left?",
                f"{g} times {e} is {g * e}, and {g * e} minus {lost} is {g * e - lost}. There are {g * e - lost} {thing} left.")
    n, each = rng.randint(2, 5), rng.randint(2, 8)
    have = rng.randint(1, n * each - 1)
    return (f"{who} has {have} {thing} and gets {n * each - have} more. {who} shares them equally among {n} friends. "
            f"How many {thing} does each friend get?",
            f"{have} plus {n * each - have} is {n * each}, and {n * each} divided by {n} is {each}. Each friend gets {each}.")


def count_two(rng: random.Random) -> tuple[str, str]:
    """Count the things of two kinds together in a longer list."""
    groups = rng.sample(["toy", "fruit", "animal", "vegetable"], 2)
    picks = rng.sample(KINDS_OF, rng.randint(5, 8))
    items = [f"{'an' if t[0] in 'aeiou' else 'a'} {t}" for t, g in picks]
    n = sum(g in groups for _, g in picks)
    plural = {"toy": "toys", "fruit": "fruits", "animal": "animals", "vegetable": "vegetables"}
    q = f"I have {', '.join(items[:-1])} and {items[-1]}. How many {plural[groups[0]]} and {plural[groups[1]]} do I have together?"
    mine = [t for t, g in picks if g in groups]
    return q, (f"The {plural[groups[0]]} and {plural[groups[1]]} are: {', '.join(mine)}. That is {n}." if n else
               f"None. There are no {plural[groups[0]]} or {plural[groups[1]]}. That is 0.")


def pattern_hard(rng: random.Random) -> tuple[str, str]:
    """Doubling, a growing step, or two steps taking turns."""
    k = rng.randrange(3)
    if k == 0:
        a, r = rng.randint(1, 5), rng.choice([2, 3])
        xs = [a * r ** i for i in range(5)]
        why = f"each number is {words(r)} times the one before"
    elif k == 1:
        a, d = rng.randint(1, 10), rng.randint(1, 3)
        xs = [a]
        for i in range(4):
            xs.append(xs[-1] + d + i)
        why = "the step grows by one each time"
    else:
        a, p, q = rng.randint(1, 10), rng.randint(1, 5), rng.randint(6, 10)
        xs = [a]
        for i in range(4):
            xs.append(xs[-1] + (p if i % 2 == 0 else q))
        why = f"it goes up by {p}, then by {q}, taking turns"
    return f"What comes next: {', '.join(map(str, xs[:4]))}, ...?", f"Here {why}, so next is {xs[4]}."


MAKERS = [order_long, order_far, rule_chain, days_far, months_wrap, clock_wrap, units_times, story_two, count_two,
          pattern_hard]
