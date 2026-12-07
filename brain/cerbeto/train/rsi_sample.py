"""Many answers at once for spec 0022: questions with prompts of the same token length go together in one batch
(no padding needed), each repeated n times, so a card works on ~100 sequences instead of one. Same sampling as
`Talker.reply` (greedy at temperature 0, else top-40), the same prompt form, bf16 on CUDA."""
from collections import defaultdict
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from cerbeto.talk import Talker


@torch.no_grad()
def answers(t: Talker, questions: list[str], n: int, temperature: float, max_new_tokens: int = 60,
            rows: int = 128) -> list[list[str]]:
    """n answers to every question (as Talker.reply(q, remember=False) would give them, one by one)."""
    prompts = [[t.eos] + t.tok.encode(f"<|human|> {q}\n<|student|>").ids for q in questions]
    by_len = defaultdict(list)
    for i, p in enumerate(prompts):
        by_len[len(p)].append(i)
    jobs = [(i, j) for idxs in by_len.values() for i in idxs for j in range(n)]   # same length next to each other
    out: list[list[str]] = [[""] * n for _ in questions]
    stops = torch.tensor(sorted(t.stops), device=t.device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if t.device.type == "cuda" else nullcontext()
    start = 0
    while start < len(jobs):
        length = len(prompts[jobs[start][0]])
        chunk = []
        while start < len(jobs) and len(chunk) < rows and len(prompts[jobs[start][0]]) == length:
            chunk.append(jobs[start]); start += 1
        idx = torch.tensor([prompts[i] for i, _ in chunk], device=t.device)
        done = torch.zeros(len(chunk), dtype=torch.bool, device=t.device)
        for _ in range(max_new_tokens):
            with amp:
                logits = t.model(idx[:, -t.model.cfg.max_seq_len:], t.k)[:, -1, :].float()
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                kth = torch.topk(logits, min(40, logits.size(-1))).values[:, -1:]
                nxt = torch.multinomial(F.softmax(logits.masked_fill(logits < kth, float("-inf")), -1), 1)
            idx = torch.cat((idx, nxt), dim=1)
            done |= torch.isin(nxt[:, 0], stops)
            if bool(done.all()):
                break
        for (i, j), row in zip(chunk, idx[:, length:].tolist()):
            cut = next((p for p, tok in enumerate(row) if tok in t.stops), len(row))
            out[i][j] = Talker.parts(t.tok.decode(row[:cut], skip_special_tokens=False))[1]
    return out
