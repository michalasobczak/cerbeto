"""Tasks with an answer a program can check, for learning from the student's own right answers (spec 0022).

Each task is {"kind", "q", "ref"} and `right(task, answer)` says whether an answer is right, by program only:

- facts: held-out fact pairs (data/talk/qa_facts_valid.jsonl, passages never trained on, already kept off bench1000 by
  scripts/qa/merge.py). Yes/no questions: the first word must match. Other questions: the answer must hold every
  content word of the reference answer that is not in the question (lower-cased, plural -s and -es dropped).
- reasoning: skills.py's logic and time problems and arith.py's word problems, new for every seed (none of bench1000's).
  Right when the last result in the answer (a number, a name, a day, a month or a season) is the reference's last one;
  for yes/no rules, the first word.

- hard: rsi_hard.py's multi-step problems, checked as reasoning.
- wide: rsi_wide.py's further kinds to train on, checked as reasoning.
- heldout: rsi_heldout.py's problems of kinds no round trains on, checked as reasoning (the SmolLM2 goal).

Not yet here (0022 lists them): form instructions, completing and memory.
"""
import json
import random
import re
from functools import lru_cache

from cerbeto import paths
from cerbeto.train import arith, rsi_hard, rsi_heldout, rsi_wide, skills

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being it its this that these
those as into than then so such there their they them he she his her we our you your i me my what which who whom whose
when where why how do does did done can could will would should may might must has have had not no yes also very more
most many much some any all each other one called name known used use make makes made""".split())
WORD = re.compile(r"[a-z0-9]+")


def _stem(w: str) -> str:
    for suf in ("es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _content(text: str) -> set[str]:
    return {_stem(w) for w in WORD.findall(text.lower()) if w not in STOP}


@lru_cache(maxsize=1)
def _numbers() -> re.Pattern:
    phrases = sorted((arith.words(n) for n in range(1000)), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(p) for p in phrases) + r")\b")


@lru_cache(maxsize=1)
def _word_value() -> dict[str, int]:
    return {arith.words(n): n for n in range(1000)}


RESULT_WORDS = {w.lower() for w in [*skills.NAMES, *arith.NAMES, *skills.DAYS, *skills.MONTHS, *skills.SEASONS]}


def results(text: str) -> list[str]:
    """Numbers (as digits), names, days, months and seasons in the order they appear; 'none' counts as 0."""
    t = _numbers().sub(lambda m: str(_word_value()[m.group(1)]), text.lower())
    out = []
    for w in WORD.findall(t):
        if w.isdigit():
            out.append(str(int(w)))
        elif w == "none":
            out.append("0")
        elif w in RESULT_WORDS:
            out.append(w)
    return out


def _yes_no(text: str) -> str | None:
    w = WORD.findall(text.lower())[:1]
    return w[0] if w and w[0] in ("yes", "no") else None


def right(task: dict, answer: str) -> bool:
    if task["kind"] == "facts":
        if _yes_no(task["ref"]):
            return _yes_no(answer) == _yes_no(task["ref"])
        need = _content(task["ref"]) - _content(task["q"])
        return bool(need) and need <= _content(answer)
    if _yes_no(task["ref"]):
        return _yes_no(answer) == _yes_no(task["ref"])
    ref, got = results(task["ref"]), results(answer)
    return bool(ref) and bool(got) and got[-1] == ref[-1]


REASONING = [skills.order, skills.rule, skills.count, skills.pattern, skills.calendar, skills.clock, skills.units,
             arith.stories]


def facts(n: int, seed: int) -> list[dict]:
    rows = [json.loads(line) for line in (paths.DATA / "talk" / "qa_facts_valid.jsonl").open()]
    random.Random(seed).shuffle(rows)
    out = []
    for r in rows:
        t = {"kind": "facts", "q": r["q"], "ref": r["a"]}
        if _yes_no(r["a"]) or _content(r["a"]) - _content(r["q"]):
            out.append(t)
        if len(out) == n:
            break
    return out


def reasoning(n: int, seed: int) -> list[dict]:
    rng, seen, out = random.Random(seed), set(), []
    banned = skills.bench_questions() | arith.bench_questions()
    while len(out) < n:
        q, a = rng.choice(REASONING)(rng)
        if q.lower() in banned or q in seen or not (results(a) or _yes_no(a)):
            continue
        seen.add(q)
        out.append({"kind": "reasoning", "q": q, "ref": a})
    return out


def _made(n: int, seed: int, kind: str, makers: list) -> list[dict]:
    """n different problems from the makers; the maker's name is kept for the per-maker counts."""
    rng, seen, out = random.Random(seed), set(), []
    while len(out) < n:
        make = rng.choice(makers)
        q, a = make(rng)
        if q in seen:
            continue
        seen.add(q)
        out.append({"kind": kind, "maker": make.__name__, "q": q, "ref": a})
    return out


def hard(n: int, seed: int) -> list[dict]:
    return _made(n, seed, "hard", rsi_hard.MAKERS)


def wide(n: int, seed: int) -> list[dict]:
    return _made(n, seed, "wide", rsi_wide.MAKERS)


def heldout(n: int, seed: int) -> list[dict]:
    return _made(n, seed, "heldout", rsi_heldout.MAKERS)


KINDS = {"facts": facts, "reasoning": reasoning, "hard": hard, "wide": wide, "heldout": heldout}


def tasks(n: int, seed: int, kinds: tuple[str, ...] = ("facts", "reasoning")) -> list[dict]:
    """Equal shares of the given kinds, shuffled."""
    out = []
    for i, kind in enumerate(kinds):
        out += KINDS[kind](n // len(kinds) + (i < n % len(kinds)), seed)
    random.Random(seed).shuffle(out)
    return out
