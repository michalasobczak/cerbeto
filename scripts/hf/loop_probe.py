"""Does the looped core help? For K = 0..6 passes of the loop blocks: loss on the reference answers of held-out and
hard tasks (teacher forced, answer tokens only) and greedy pass@1 on 200 held-out tasks. K = 0 skips the loop.
Usage: loop_probe.py checkpoints/final/<name>/final"""
import os, sys, time
import torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
name, sys.argv = sys.argv[1], sys.argv[:1]          # bench1000 runs its loop on import: give it no models
import bench1000 as b
from cerbeto.train import rsi_tasks

dev = torch.device(b.DEV)
model = b.checkpoint.load(b.fetch(name), b.DEV).eval()
tok = b.Talker(model, dev, k=2, temperature=0, max_new_tokens=60)
print("n_loop", model.cfg.n_loop, "core", len(model.core), flush=True)


def ans_loss(tasks, k):
    tot, n = 0.0, 0
    with torch.no_grad():
        for t in tasks:
            p = [tok.eos] + tok.tok.encode(f"<|human|> {t['q']}\n<|student|>").ids
            a = tok.tok.encode(" " + t["ref"]).ids + [tok.eos]
            ids = torch.tensor([p + a], device=dev)
            logits = model(ids[:, :-1], k)[0, len(p) - 1:].float()
            tot += F.cross_entropy(logits, ids[0, len(p):], reduction="sum").item(); n += len(a)
    return tot / n


held, hard = rsi_tasks.heldout(300, 33001), rsi_tasks.hard(300, 33001)
for k in range(7):
    tok.k = k
    t0 = time.time()
    ok = sum(rsi_tasks.right(t, tok.reply(t["q"])) for t in held[:200])
    print(f"K={k} loss held {ans_loss(held, k):.3f} hard {ans_loss(hard, k):.3f}  held pass@1 {ok / 2:.1f}%  ({time.time() - t0:.0f}s)", flush=True)
