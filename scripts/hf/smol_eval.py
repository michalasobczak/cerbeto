"""The SmolLM2 goal's yardstick: a Hugging Face chat model (SmolLM2-*-Instruct) on the same checkable tasks as
rsi_g0.py (cerbeto.train.rsi_tasks, same N and seeds), greedy, its own chat template, up to 256 new tokens (128 cut its step-by-step answers), checked by
rsi_tasks.right (the last result in the answer). Prints pass@1 per kind and per maker; writes /tmp/rsi/smol_<model>_<seed>.json.

    CUDA_VISIBLE_DEVICES=0 uv run --with transformers --with accelerate python ../scripts/hf/smol_eval.py HuggingFaceTB/SmolLM2-135M-Instruct 500 33001 hard,heldout
"""
import json, sys, time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cerbeto.train import rsi_tasks

name, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
kinds = sys.argv[4].split(",") if len(sys.argv) > 4 else ["hard", "heldout"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
rows, t0 = [], time.time()
for kind in kinds:
    tasks = rsi_tasks.tasks(N, seed, (kind,))
    for s in range(0, len(tasks), 64):
        block = tasks[s:s + 64]
        prompts = [tok.apply_chat_template([{"role": "user", "content": t["q"]}], tokenize=False, add_generation_prompt=True)
                   for t in block]
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for t, o in zip(block, out[:, enc["input_ids"].shape[1]:]):
            a = tok.decode(o, skip_special_tokens=True).strip()
            rows.append({"kind": kind, "maker": t.get("maker", ""), "q": t["q"], "a": a, "ok": rsi_tasks.right(t, a)})
    print(f"{kind} done in {time.time() - t0:.0f} s", flush=True)
out = Path("/tmp/rsi"); out.mkdir(exist_ok=True)
(out / f"smol_{name.split('/')[-1]}_{seed}.json").write_text(json.dumps(rows, indent=1))
by = defaultdict(list)
for r in rows:
    by[r["kind"]].append(r["ok"]); by["  " + r["maker"]].append(r["ok"])
print(f"{'':16}pass@1   of   ({name}, seed {seed})")
for k in kinds:
    print(f"{k:16}{100 * sum(by[k]) / len(by[k]):6.1f} {len(by[k]):5}")
    for m in sorted({r['maker'] for r in rows if r['kind'] == k}):
        print(f"{'  ' + m:16}{100 * sum(by['  ' + m]) / len(by['  ' + m]):6.1f} {len(by['  ' + m]):5}")
print(f"ALL {100 * sum(r['ok'] for r in rows) / len(rows):.1f}")
