"""Spec 0022, one shard of a round's data: fresh checkable tasks (cerbeto.train.rsi_tasks), K sampled answers each
(batched, cerbeto.train.rsi_sample); a task right 1..K-1 times of K keeps at most two different right answers.
Writes <out> as JSON lines {"q", "a", "kind", "maker"}, the pairs of `final_test.py train rsi --rsi <file>`.

    CUDA_VISIBLE_DEVICES=0 BENCH_K=2 uv run python ../scripts/hf/rsi_round.py checkpoints/final/big/final out.jsonl N seed [kinds] [K] [T]
"""
import json, os, sys, time
from collections import Counter
from pathlib import Path

import torch

from cerbeto import paths
from cerbeto.model import checkpoint
from cerbeto.talk import Talker
from cerbeto.train import rsi_sample, rsi_tasks

name, out, N, seed = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
kinds = tuple(sys.argv[5].split(",")) if len(sys.argv) > 5 else ("hard",)
K, T = (int(sys.argv[6]) if len(sys.argv) > 6 else 8), (float(sys.argv[7]) if len(sys.argv) > 7 else 0.8)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(seed)
t = Talker(checkpoint.load(paths.REPO / name, dev), torch.device(dev), k=int(os.environ.get("BENCH_K", "2")),
           temperature=T, max_new_tokens=60)
tasks = rsi_tasks.tasks(N, seed, kinds)
t0, kept, hist, by = time.time(), 0, Counter(), Counter()
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w") as f:
    for start in range(0, N, 256):
        block = tasks[start:start + 256]
        for task, answers in zip(block, rsi_sample.answers(t, [x["q"] for x in block], K, T)):
            good = [a for a in answers if rsi_tasks.right(task, a)]
            hist[len(good)] += 1
            if 0 < len(good) < K:
                kept += 1
                by[task.get("maker", task["kind"])] += 1
                for a in list(dict.fromkeys(good))[:2]:
                    f.write(json.dumps({"q": task["q"], "a": a, "kind": task["kind"], "maker": task.get("maker", "")}) + "\n")
        f.flush()
        print(f"{min(start + 256, N)} / {N} in {time.time() - t0:.0f} s, kept {kept}", flush=True)
print(f"done: {name} N={N} seed={seed} kinds={','.join(kinds)} K={K} T={T}: kept {kept} tasks, {time.time() - t0:.0f} s")
print("right of K:", dict(sorted(hist.items())))
print("kept by maker:", dict(by.most_common()))
