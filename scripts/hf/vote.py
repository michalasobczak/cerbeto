"""Majority vote over a probe's 8 samples (rsi_g0.py's /tmp/rsi/g0_*.json): the most common final result wins, ties go
to the greedy answer's result. Prints greedy pass@1 and vote pass@1 per maker and in all, for the SmolLM2 goal (0023).
Usage: vote.py g0_file.json [...]"""
import json, sys
from collections import Counter

from cerbeto.train.rsi_tasks import _yes_no, results, right


def final(answer: str, yes_no: bool) -> str | None:
    if yes_no:
        return _yes_no(answer)
    r = results(answer)
    return r[-1] if r else None


rows = [r for f in sys.argv[1:] for r in json.load(open(f))]
by = {}
for t in rows:
    yn = bool(_yes_no(t["ref"]))
    votes = Counter(v for v in (final(a, yn) for a in t["samples"]) if v is not None)
    g = final(t["greedy"], yn)
    if votes:
        top = max(votes.values())
        pick = g if g is not None and votes.get(g) == top else votes.most_common(1)[0][0]
    else:
        pick = g
    ok = pick is not None and pick == final(t["ref"], yn)
    for k in (t["maker"], "ALL"):
        s = by.setdefault(k, [0, 0, 0])
        s[0] += 1; s[1] += right(t, t["greedy"]); s[2] += ok
print(f"{'':12} {'greedy':>7} {'vote':>7} {'n':>5}")
for k, (n, g, v) in sorted(by.items(), key=lambda kv: kv[0] == "ALL"):
    print(f"{k:12} {100 * g / n:7.1f} {100 * v / n:7.1f} {n:5}")
