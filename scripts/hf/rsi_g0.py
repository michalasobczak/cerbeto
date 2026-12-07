"""Spec 0022's G0: is there room to learn from the student's own right answers? On fresh checkable tasks
(cerbeto.train.rsi_tasks) one greedy answer (pass@1) and K sampled ones (pass@K: right if any is). G0 passes when
pass@K is above pass@1 by at least 10 points. Also counts the tasks right 1..K-1 times of K (the ones a round keeps).
Answers go to /tmp/rsi/g0_<model>_<seed>.json for G1's hand check.

    CUDA_VISIBLE_DEVICES=0 BENCH_DEVICE=cuda BENCH_K=2 uv run --with huggingface_hub python ../scripts/hf/rsi_g0.py checkpoints/final/big/final [N] [K] [T] [seed] [kinds, e.g. facts,reasoning,hard]
"""
import importlib.util, json, os, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.argv, args = sys.argv[:1], sys.argv[1:]          # bench1000 runs its loop on import: give it no models
spec = importlib.util.spec_from_file_location("bench1000", HERE / "bench1000.py")
b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
from cerbeto.train import rsi_sample, rsi_tasks

name = args[0]
N, K = (int(args[1]) if len(args) > 1 else 1000), (int(args[2]) if len(args) > 2 else 8)
T, seed = (float(args[3]) if len(args) > 3 else 0.8), (int(args[4]) if len(args) > 4 else 22001)
kinds = tuple(args[5].split(",")) if len(args) > 5 else ("facts", "reasoning")
dev = os.environ.get("BENCH_DEVICE", "cpu")
torch.manual_seed(seed)
src = b.paths.REPO / name                            # a final folder is loaded in place (no shared copy in /tmp)
t = b.Talker(b.checkpoint.load(src if src.is_dir() else b.fetch(name), dev), torch.device(dev), k=b.BENCH_K,
             temperature=0, max_new_tokens=60)
out = Path("/tmp/rsi"); out.mkdir(exist_ok=True)
t0, rows, tasks = time.time(), [], rsi_tasks.tasks(N, seed, kinds)
BLOCK = 64                                           # tasks per batch round: 64 greedy, then 64 x K sampled
for start in range(0, N, BLOCK):
    block = tasks[start:start + BLOCK]
    qs = [x["q"] for x in block]
    greedy = [a[0] for a in rsi_sample.answers(t, qs, 1, 0.0)]
    sampled = rsi_sample.answers(t, qs, K, T)
    for task, g, s in zip(block, greedy, sampled):
        rows.append({**task, "greedy": g, "greedy_ok": rsi_tasks.right(task, g), "samples": s,
                     "ok": [rsi_tasks.right(task, a) for a in s]})
    print(f"{len(rows)} / {N} in {time.time() - t0:.0f} s", flush=True)
(out / f"g0_{name.replace('/', '_')}_{seed}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))

print(f"\n{name}: N={N}, K={K}, T={T}, seed={seed}, {time.time() - t0:.0f} s")
print(f"{'':11}{'pass@1':>8}{f'pass@{K}':>8}{'gap':>6}{f'1..{K - 1}':>7}{'of':>6}   (per cent, kept tasks as a count)")
by = defaultdict(list)
for r in rows:
    by[r["kind"]].append(r); by["ALL"].append(r)
    if "maker" in r:
        by["  " + r["maker"]].append(r)
for kind, rs in by.items():
    p1 = 100 * sum(r["greedy_ok"] for r in rs) / len(rs)
    pk = 100 * sum(any(r["ok"]) for r in rs) / len(rs)
    kept = sum(0 < sum(r["ok"]) < K for r in rs)
    print(f"{kind:11}{p1:>8.1f}{pk:>8.1f}{pk - p1:>6.1f}{kept:>7}{len(rs):>6}")
print("right of K:", dict(sorted(Counter(sum(r["ok"]) for r in rows).items())))
gap = 100 * (sum(any(r["ok"]) for r in rows) - sum(r["greedy_ok"] for r in rows)) / len(rows)
print(f"G0 {'passes' if gap >= 10 else 'fails'}: gap {gap:.1f} points (needs 10)")
