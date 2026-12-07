"""bench1000 with batched greedy generation: the same questions, prompts, answers and scoring as bench1000.py, but the
questions whose prompts have the same token length go through the model together (memory conversations turn by turn),
so a CUDA card is busy instead of waiting for one question at a time. fp32 as bench1000.py; answers should match it
(compare the JSON files in /tmp/bench1000).

    BENCH_DEVICE=cuda BENCH_K=2 uv run --with huggingface_hub python ../scripts/hf/bench1000_fast.py checkpoints/final/big/final
"""
import importlib.util, json, re, sys, time
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.argv, names = sys.argv[:1], sys.argv[1:]          # bench1000 runs its loop on import: give it no models
spec = importlib.util.spec_from_file_location("bench1000", HERE / "bench1000.py")
b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)


@torch.no_grad()
def continue_all(t, texts: list[str], max_new: int, stops: set[int], rows: int = 64) -> list[str]:
    """Talker._continue(text, greedy) for many texts: the raw continuation up to the first stop token."""
    prompts = [[t.eos] + t.tok.encode(x).ids for x in texts]
    by_len = defaultdict(list)
    for i, p in enumerate(prompts):
        by_len[len(p)].append(i)
    out = [""] * len(texts)
    stop_t = torch.tensor(sorted(stops), device=t.device)
    for length, idxs in by_len.items():
        for s in range(0, len(idxs), rows):
            chunk = idxs[s:s + rows]
            idx = torch.tensor([prompts[i] for i in chunk], device=t.device)
            done = torch.zeros(len(chunk), dtype=torch.bool, device=t.device)
            for _ in range(max_new):
                logits = t.model(idx[:, -t.model.cfg.max_seq_len:], t.k)[:, -1, :].float()
                nxt = logits.argmax(-1, keepdim=True)
                idx = torch.cat((idx, nxt), dim=1)
                done |= torch.isin(nxt[:, 0], stop_t)
                if bool(done.all()):
                    break
            for i, row in zip(chunk, idx[:, length:].tolist()):
                cut = next((p for p, tok in enumerate(row) if tok in stops), len(row))
                out[i] = t.tok.decode(row[:cut], skip_special_tokens=False)
    return out


def answers(t, qs: list[dict]) -> list[str]:
    a = [""] * len(qs)
    chat = [i for i, q in enumerate(qs) if q["kind"] == "chat"]
    for i, raw in zip(chat, continue_all(t, [f"<|human|> {qs[i]['q']}\n<|student|>" for i in chat], 40, t.stops)):
        a[i] = t.parts(raw)[1]
    comp = [i for i, q in enumerate(qs) if q["kind"] == "complete"]
    for i, raw in zip(comp, continue_all(t, ["<|eos|>" + qs[i]["q"] for i in comp], 12, {t.eos})):
        a[i] = re.sub(r"<\|[^|]*\|>", "", raw).strip().split(".")[0]
    mem = [i for i, q in enumerate(qs) if q["kind"] == "memory"]
    hist = {i: "" for i in mem}
    for turn in range(max(len(qs[i]["q"]) for i in mem)):
        live = [i for i in mem if turn < len(qs[i]["q"])]
        ctx = [hist[i] + f"<|human|> {qs[i]['q'][turn]}\n<|student|>" for i in live]
        for i, c, raw in zip(live, ctx, continue_all(t, ctx, 40, t.stops)):
            hist[i] = f"{c}{raw.rstrip()}<|eos|>"
            if turn == len(qs[i]["q"]) - 1:
                a[i] = t.parts(raw)[1]
    return a


res = {}
for name in names:
    t0 = time.time()
    t = b.Talker(b.checkpoint.load(b.fetch(name), b.DEV), torch.device(b.DEV), k=b.BENCH_K, temperature=0, max_new_tokens=40)
    rows = [{"part": q["part"], "core": q.get("core", False), "q": q["q"], "a": a, "ok": b.right(q, a)}
            for q, a in zip(b.QS, answers(t, b.QS))]
    res[name] = rows
    (b.OUT / (name.replace("/", "_") + ".fast.json")).write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(f"{name} done {sum(r['ok'] for r in rows)} / {len(rows)} in {time.time() - t0:.0f} s", flush=True)

print()
print(f"{'':11}" + "".join(f"{n[-22:]:>24}" for n in names))
for part in [*b.PARTS, "core 100", "ALL"]:
    pick = lambda r: part == "ALL" or (part == "core 100" and r["core"]) or r["part"] == part
    print(f"{part:11}" + "".join(f"{sum(r['ok'] for r in res[n] if pick(r)):>18} / {sum(1 for r in res[n] if pick(r)):<4}" for n in names))
