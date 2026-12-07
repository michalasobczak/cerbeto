"""Final test (2026-11-06): does a larger student, or data in the request → reply form, make it usable in a talk?

Two arms start from the school's best version (v0017, 34.6M) and train on the same stream for the same tokens:
`control` keeps its size, `grown` is grown function-preservingly to ~99M (d 512 → 896, 28 heads, MLP 3072).
The stream alternates nursery shelf windows (language, all tokens learned) with request → reply pairs (only the
student's turn learned): a story told on request, preschool lessons (never an exam prompt) and who the student is.
Both arms and v0017 are then measured the same way: shelf validation loss, stories on request (held-out
phrasings, graded by the teacher), the nursery conversation probe and the preschool exam.

    python -m cerbeto.train.final_test train control --tokens 80e6
    python -m cerbeto.train.final_test eval control
"""
import argparse
import contextlib
import json
import os
import math
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from cerbeto import paths
from cerbeto.train import arith, skills
from cerbeto.curriculum import training_stream
from cerbeto.exams import conversation
from cerbeto.exams import school as school_exam
from cerbeto.exams.school import exam_hashes
from cerbeto.model import checkpoint, growth
from cerbeto.model.student import pick_device
from cerbeto.school.smoke import IGNORE, encode_dialogues, lesson_text, release
from cerbeto.teachers import chat
from cerbeto.tokenizer import load as load_tokenizer
from cerbeto.train import conversations, talk_data
from cerbeto.train.data import ShelfStream, bin_name

START = paths.REPO / "checkpoints" / "school" / "v0017"
CKPT = paths.REPO / "checkpoints" / "final"
RUN = paths.REPO / "runs" / "final"
SHELF_MIX = {"s0_stories": 0.40, "s0_speech": 0.30, "s1_books": 0.18, "s3_edu": 0.09, "s2_world": 0.03}
PAIR_MIX = {"story": 0.55, "lesson": 0.40, "self": 0.05}
CFG = {"seq_len": 512, "windows": 8, "pairs": 8, "pair_every": 3, "lr": 3e-4, "warmup": 300, "min_lr": 0.1,
       "weight_decay": 0.1, "k_min": 1, "k_max": 6, "k_eval": 4, "save_minutes": 30, "max_story_tokens": 400}
# passes of the core per arm: the deep arm has no loop (its core is unrolled), so K = 1 in training and evaluation
ARM_K = {"deep": {"k_min": 1, "k_max": 1, "k_eval": 1}, "mid": {"k_min": 1, "k_max": 1, "k_eval": 1}}
# request → reply mix per arm; `mid` adds conversations of several turns (the 283M student, trained on single pairs
# only, went on with a story when asked "who are you?" after it — 2026-11-06) and more about itself
ARM_PAIR_MIX = {"mid": {"story": 0.30, "lesson": 0.25, "self": 0.15, "dialogue": 0.30},
                # spec 0010: half of the pairs are conversations (2–8 turns), plus two-step relations
                "bil": {"story": 0.15, "lesson": 0.20, "self": 0.10, "relation": 0.10, "dialogue": 0.45}}
# spec 0010 (`bil`): 1B tokens from the 0009 student; new shelves widen vocabulary and knowledge (measured
# 2026-11-07 on one shard each); no shelf is repeated more than MAX_PASSES times
ARM_SHELF_MIX = {"bil": {"s3_edu_plus": 0.32, "s2_textbooks": 0.22, "s0_dialogue": 0.15, "s0_stories": 0.15,
                         "s0_speech": 0.08, "s1_books": 0.05, "s2_wiki_plus": 0.03}}
ARM_START = {"bil": CKPT / "mid" / "final"}
ARM_K["bil"] = {"k_min": 1, "k_max": 1, "k_eval": 1}
ARM_VALID = {"bil": ("s0_speech", "s0_stories", "s3_edu_plus", "s2_textbooks", "s0_dialogue")}
ARM_TURNS = {"bil": (2, 8)}                 # turns per conversation (0009: 2–5)
BY_TOKENS = {"bil"}                         # the run ends at its token target (0009 counted steps and fell short)
# spec 0011 (`talk`): conversation tuning from the 1B student. Three of four steps are request → reply (only the
# student's turns learned): questions about the world with short direct answers (written by the teacher), several
# facts kept in a conversation, "I don't know" about made-up words, feelings; the 0010 kinds stay so nothing is
# forgotten. The fourth step reads the 0010 shelves (~25% of tokens) for the same reason. Lower learning rate.
ARM_START["talk"] = CKPT / "bil" / "final"
ARM_K["talk"] = ARM_K["bil"]
ARM_SHELF_MIX["talk"] = ARM_SHELF_MIX["bil"]
ARM_VALID["talk"] = ARM_VALID["bil"]
ARM_TURNS["talk"] = (2, 8)
ARM_PAIR_MIX["talk"] = {"qa": 0.30, "memory": 0.20, "dialogue": 0.20, "lesson": 0.10, "story": 0.08, "self": 0.04,
                        "relation": 0.04, "unknown": 0.02, "feeling": 0.02}
ARM_PAIR_STEPS = {"talk": (3, 4)}           # (pairs steps, of every n steps); others: one of CFG["pair_every"]
ARM_LR = {"talk": (1e-4, 100)}              # (peak, warm-up steps); cosine to CFG["min_lr"] of the peak
BY_TOKENS.add("talk")
# `talk2` (2026-11-11): `talk` at 1e-4 lifted shelf validation by 0.2-0.3 within 3M tokens (the 1B run ended at 3e-5, the
# jump knocked it out of its minimum). Same data from the same start, at the learning rate the 1B run ended with and with
# every other step on the shelves (~50% of tokens).
for _d in (ARM_START, ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_PAIR_MIX):
    _d["talk2"] = _d["talk"]
ARM_PAIR_STEPS["talk2"] = (1, 2)
ARM_LR["talk2"] = (3e-5, 100)
BY_TOKENS.add("talk2")
# spec 0012 (`v16k`): v6 (talk2/final) moved to the 16,384-token vocabulary (tokenizer_16384.json): every new token's
# embedding starts as the mean of the 8k pieces it is made of (the head is tied, so the output too). The first 5M tokens
# train only the embedding at 10x the learning rate, then everything; the stream is talk2's (every other step the 1B
# shelves, re-tokenized), so the student keeps its knowledge and its way of talking while it learns the new words.
ARM_VOCAB = {"v16k": 16384}
for _d in (ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_PAIR_MIX, ARM_PAIR_STEPS, ARM_LR):
    _d["v16k"] = _d["talk2"]
ARM_TRANSFER = {"v16k": CKPT / "talk2" / "final"}
ARM_EMBED_FIRST = {"v16k": (5e6, 10.0)}        # (tokens with only the embedding learning, learning-rate factor)
BY_TOKENS.add("v16k")
# spec 0012 (`vext`): v6 with the 8k vocabulary *extended* (tokenizer_<8192+n>.json, `vocab extend`): the 8,192 old
# tokens keep their ids and rows, only the n most frequent new merges are added (v16k lost on its 8k new, rare words:
# `vocab where`). The first 5M tokens only the new rows learn (10x); then everything at talk2's schedule while the new
# rows keep learning 10x faster (their Adam update is scaled after each step; the old rows are not touched).
VEXT_VOCAB = 12288
ARM_VOCAB["vext"] = VEXT_VOCAB
for _d in (ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_PAIR_MIX, ARM_PAIR_STEPS, ARM_LR):
    _d["vext"] = _d["talk2"]
ARM_TRANSFER["vext"] = CKPT / "talk2" / "final"
ARM_EMBED_FIRST["vext"] = (5e6, 10.0)
ARM_NEW_ROWS = {"vext": (8192, 10.0)}           # (first new row, factor on the new rows' update after the first phase)
BY_TOKENS.add("vext")
# spec 0014 (`bil2`): a second billion tokens from v16k/final (v6 on the 16k vocabulary; the new words learn here). Mostly
# text the first billion did not reach: the new s3_edu_8 (FineWeb-Edu paragraphs of grade 7-8, ~470M tokens) and the
# unread rest of edu, stories and dialogue. Three of four steps the shelves, the fourth talk2's conversations so the
# student keeps answering. Learning rate warmed up again to 1e-4 (1,000 steps), cosine to 1e-5.
ARM_START["bil2"] = CKPT / "v16k" / "final"
ARM_K["bil2"] = ARM_K["bil"]
ARM_SHELF_MIX["bil2"] = {"s3_edu_8": 0.30, "s3_edu_plus": 0.22, "s2_textbooks": 0.12, "s0_dialogue": 0.12,
                         "s0_stories": 0.10, "s0_speech": 0.06, "s1_books": 0.05, "s2_wiki_plus": 0.03}
ARM_VALID["bil2"] = (*ARM_VALID["bil"], "s3_edu_8")
ARM_TURNS["bil2"] = ARM_TURNS["talk"]
ARM_PAIR_MIX["bil2"] = ARM_PAIR_MIX["talk"]
ARM_PAIR_STEPS["bil2"] = (1, 4)
ARM_LR["bil2"] = (1e-4, 1000)
BY_TOKENS.add("bil2")
# spec 0013 (`honest`): from v16k, the same stream, but the teacher questions are probed on the student: the ones it
# knows keep their answers, the ones it does not get "I don't know." (`honest.build` -> data/talk/qa_honest.jsonl)
ARM_QA = {"honest": paths.DATA / "talk" / "qa_honest.jsonl"}
for _d in (ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_PAIR_MIX, ARM_PAIR_STEPS, ARM_LR):
    _d["honest"] = _d["v16k"]
ARM_START["honest"] = CKPT / "v16k" / "final"
BY_TOKENS.add("honest")
# spec 0016 (`bil10`): ten billion tokens from bil2-avg/final (the second billion, trained by DiLoCo). Most of it new: the
# grade 8-12 paragraphs of FineWeb-Edu (s4_edu_12), Cosmopedia's stories for older audiences (s4_stories) and its
# textbooks (s4_textbooks). Shares follow the built shelves' sizes (2026-11-15: edu 12 2.41B, stories 1.12B, textbooks
# 0.88B, the earlier ones 1.87B), so every shelf is read ~1.25 times in the ~7.5B shelf tokens; the young children's
# stories less. Conversations every fourth step as in bil2; 1e-4 after 2,000 steps, cosine to 1e-5.
ARM_START["bil10"] = CKPT / "bil2-avg" / "final"
ARM_K["bil10"] = ARM_K["bil"]
ARM_SHELF_MIX["bil10"] = {"s4_edu_12": 0.40, "s4_textbooks": 0.15, "s4_stories": 0.19, "s3_edu_8": 0.06,
                          "s3_edu_plus": 0.08, "s2_textbooks": 0.03, "s0_dialogue": 0.03, "s0_stories": 0.04,
                          "s0_speech": 0.012, "s1_books": 0.006, "s2_wiki_plus": 0.002}
ARM_VALID["bil10"] = (*ARM_VALID["bil2"], "s4_edu_12", "s4_textbooks", "s4_stories")
ARM_TURNS["bil10"] = ARM_TURNS["talk"]
ARM_PAIR_MIX["bil10"] = ARM_PAIR_MIX["talk"]
ARM_PAIR_STEPS["bil10"] = (1, 4)
ARM_LR["bil10"] = (1e-4, 2000)
BY_TOKENS.add("bil10")
# spec 0017 (`talk10`): conversation tuning of the bil10 result, talk2's recipe (the one that made v6): every other step
# request -> reply (the talk mix: teacher questions, memory, unknown words, feelings), the other the bil10 shelves in
# bil10's shares so the new knowledge is not forgotten; 3e-5 after 100 steps, cosine to 3e-6. Validation as bil10.
for _d in (ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS):
    _d["talk10"] = _d["bil10"]
ARM_START["talk10"] = CKPT / "bil10" / "final"
ARM_PAIR_MIX["talk10"] = ARM_PAIR_MIX["talk2"]
ARM_PAIR_STEPS["talk10"] = ARM_PAIR_STEPS["talk2"]
ARM_LR["talk10"] = ARM_LR["talk2"]
BY_TOKENS.add("talk10")
# `talk10b` (2026-11-20): talk10 at 3e-5 lifted validation on every shelf by 0.07-0.15 (+0.2 within 3M tokens; bil10
# ended at 1e-5 and the optimizer starts fresh). Same stream, at the learning rate bil10 ended with.
for _d in (ARM_START, ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_PAIR_MIX, ARM_PAIR_STEPS):
    _d["talk10b"] = _d["talk10"]
ARM_LR["talk10b"] = (1e-5, 100)
BY_TOKENS.add("talk10b")
# spec 0018 (`bil20`, 2026-11-20): twenty billion more tokens from bil10/final on the same shelves in bil10's shares
# (bil10 read each ~1.25 times; 20B more is ~2.5 passes, ~3.75 in all, below the ~4 where repetition starts to cost).
# Only the length changes: conversations every fourth step, 1e-4 after 2,000 steps (re-warmed), cosine to 1e-5.
for _d in (ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_PAIR_MIX, ARM_PAIR_STEPS, ARM_LR):
    _d["bil20"] = _d["bil10"]
ARM_START["bil20"] = CKPT / "bil10" / "final"
BY_TOKENS.add("bil20")
# spec 0020 (`facts`, 2026-11-21): fact questions written from the shelf passages by a local teacher and checked closed
# book (data/talk/qa_facts.jsonl, `scripts/qa/merge.py`). From bil10/final at the rate it ended with (1e-5): three of
# four steps conversations, two thirds of them the fact questions (1-4 in a row, answer the last), one third talk2's mix;
# the fourth step bil10's shelves so nothing is forgotten. About half fact questions, a quarter talk2, a quarter shelves.
ARM_FACTS = {"facts": paths.DATA / "talk" / "qa_facts.jsonl"}
for _d in (ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS):
    _d["facts"] = _d["bil10"]
ARM_START["facts"] = CKPT / "bil10" / "final"
ARM_PAIR_MIX["facts"] = {"facts": 2 / 3, **{k: v / 3 for k, v in ARM_PAIR_MIX["talk2"].items()}}
ARM_PAIR_STEPS["facts"] = (3, 4)
ARM_LR["facts"] = (1e-5, 100)
BY_TOKENS.add("facts")
# `facts2` (2026-11-22): facts with a quarter of steps on the shelves lifted their validation by ~0.2 by 19M tokens; the
# same pairs with every other step on the shelves (talk10b's split): about a third fact questions, half shelves.
for _d in (ARM_START, ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_PAIR_MIX, ARM_LR):
    _d["facts2"] = _d["facts"]
ARM_FACTS["facts2"] = ARM_FACTS["facts"]
ARM_PAIR_STEPS["facts2"] = (1, 2)
BY_TOKENS.add("facts2")
# `facts3` (2026-11-22): facts2 (v20) again, in rounds while more pairs are generated (runs/facts_cycle.sh): every round
# from bil10/final on all pairs so far, so the rounds show what more different facts give.
for _d in (ARM_START, ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_PAIR_MIX, ARM_LR, ARM_FACTS, ARM_PAIR_STEPS):
    _d["facts3"] = _d["facts2"]
BY_TOKENS.add("facts3")
# spec 0021 (`big`, 2026-11-23): v20 (facts2/final) at its ceiling, knowledge 120 of 280 however it is tuned, pass@8 156:
# a larger student. `grow big` widens facts2/final 640 -> 896 (heads 20 -> 28, MLP 1792 -> 2432) and adds 8 core blocks
# with zero output, 20 -> 28 blocks, ~288M parameters, answering as v20 at the start (checkpoints/final/big/start).
# The run reads bil10's shelves with Simple Wikipedia raised (the shelf of the facts, 0.2% in bil10) three of four steps,
# the fourth conversations, a quarter of them the fact pairs from the start; 1e-4 after 2,000 steps, cosine to 1e-5.
# Then `big_facts`: facts2's tuning of the result on all pairs.
BIG_START = CKPT / "big" / "start"
ARM_START["big"] = BIG_START
# the 8 new blocks (the last of the core) are a loop (the user's decision, 2026-11-23): K passes sampled 1-3 in
# training, 2 in evaluation. Their outputs start at zero, so at any K the start answers as v20; ~+29% compute at K = 2.
BIG_LOOP = 8
ARM_K["big"] = {"k_min": 1, "k_max": 3, "k_eval": 2}
ARM_SHELF_MIX["big"] = {**{s: v * 0.95 / (1 - 0.002) for s, v in ARM_SHELF_MIX["bil10"].items() if s != "s2_wiki_plus"},
                        "s2_wiki_plus": 0.05}
ARM_VALID["big"] = ARM_VALID["bil10"]
ARM_TURNS["big"] = ARM_TURNS["facts"]
# a quarter of the conversations fact pairs; a fifth arithmetic written by a program (`arith.py`, the user's decision,
# 2026-11-28, at 4.1B of 10B: bench1000 arithmetic was ~6 of 100, mostly by chance), ~5% of all steps, from talk2's share
# From 4.4B (the same day): logic, time and form from `skills.py` 15%, arithmetic down to 15% (its loss fell below
# the facts' within hours), talk2 the remaining 45%.
ARM_PAIR_MIX["big"] = {"facts": 0.25, "arith": 0.15, "skills": 0.15,
                       **{k: v * 0.45 for k, v in ARM_PAIR_MIX["talk2"].items()}}
ARM_FACTS["big"] = ARM_FACTS["facts"]
ARM_PAIR_STEPS["big"] = (1, 4)
# 1e-4 (as bil10) took edu 12 from 3.08 to 3.78 and back only to 3.53 by 168M tokens (G2 missed, 2026-11-23): 3e-5
ARM_LR["big"] = (3e-5, 2000)
BY_TOKENS.add("big")
for _d in (ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_PAIR_MIX, ARM_LR, ARM_FACTS, ARM_PAIR_STEPS):
    _d["big_facts"] = _d["facts2"]
ARM_K["big_facts"] = ARM_K["big"]
ARM_START["big_facts"] = CKPT / "big" / "final"
# facts2's recipe as it was (1e-5, facts and talk2 only) lifted big's shelf validation by 0.13 in 9M tokens (2026-12-05):
# big ended at 3e-6 (its cosine floor), so 1e-5 was a 3x jump, and arithmetic and skills were missing from the pairs.
# Now (the user's choice): 5e-6 after 100 steps, cosine to 5e-7; big's shelves; every other step pairs, half of them the
# fact questions, the rest big's arithmetic, skills and talk2 in big's proportions.
ARM_LR["big_facts"] = (5e-6, 100)
ARM_SHELF_MIX["big_facts"] = ARM_SHELF_MIX["big"]
ARM_PAIR_MIX["big_facts"] = {"facts": 0.5, **{k: v * 0.5 / 0.75 for k, v in ARM_PAIR_MIX["big"].items() if k != "facts"}}
BY_TOKENS.add("big_facts")
# spec 0022 (`rsi`, 2026-12-06): learning from its own right answers. big_facts (5e-6, half the pairs facts) took
# bench1000 from 729 to 716, so the round is gentler: big's shelves and pair mix, a quarter of the pairs the round's kept
# answers (`--rsi`, scripts/hf/rsi_round.py), 3e-6 (big's floor) after 100 steps, cosine to 3e-7; from `--start`
# (big/final for round 1, then each round's result).
ARM_RSI = {}
for _d in (ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_FACTS, ARM_PAIR_STEPS):
    _d["rsi"] = _d["big_facts"]
ARM_START["rsi"] = CKPT / "big" / "final"
ARM_PAIR_MIX["rsi"] = {"rsi": 0.25, **{k: v * 0.75 for k, v in ARM_PAIR_MIX["big"].items()}}
ARM_LR["rsi"] = (3e-6, 100)
BY_TOKENS.add("rsi")
for _d in (ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_FACTS, ARM_PAIR_STEPS, ARM_START, ARM_PAIR_MIX):
    _d["rsi_hi"] = _d["rsi"]                       # the same round at twice the learning rate, on another card
ARM_LR["rsi_hi"] = (6e-6, 100)
BY_TOKENS.add("rsi_hi")
for _d in (ARM_K, ARM_SHELF_MIX, ARM_VALID, ARM_TURNS, ARM_FACTS, ARM_PAIR_STEPS, ARM_START, ARM_LR):
    _d["rsi_lo"] = _d["rsi"]                       # round 3 at 3e-6 forgot (bench1000 719): half the share of own answers
ARM_PAIR_MIX["rsi_lo"] = {"rsi": 0.12, **{k: v * 0.88 for k, v in ARM_PAIR_MIX["big"].items()}}
BY_TOKENS.add("rsi_lo")
MAX_PASSES = 4
REWARM = 200


class ThermalPacer:
    """Keeps an NVIDIA card under `max_c` without root (`nvidia-smi -pl` needs it): every `every` steps it reads the
    card's temperature and adjusts a pause after each step — longer while too hot, shorter once below (for a card
    whose cooling fails and which would otherwise throttle itself)."""
    def __init__(self, max_c: int, gpu: str | None = None, every: int = 10, read=None):
        self.max_c, self.every, self.pause, self.n = max_c, every, 0.0, 0
        self.gpu = gpu if gpu is not None else (os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0")
        self.read = read or self._nvidia_smi
        self.last_c = None

    def _nvidia_smi(self) -> int | None:
        out = subprocess.run(["nvidia-smi", f"--id={self.gpu}", "--query-gpu=temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        return int(out) if out.isdigit() else None

    def __call__(self) -> float:
        self.n += 1
        if self.n % self.every == 0:
            c = self.last_c = self.read()
            if c is not None and c > self.max_c:
                self.pause = min(5.0, max(0.05, self.pause * 1.5))
            elif c is not None and c < self.max_c:          # below the limit: give the speed back step by step
                self.pause = 0.0 if self.pause < 0.02 else self.pause * 0.7
        if self.pause:
            time.sleep(self.pause)
        return self.pause


def bf16_context(device, wanted: bool):
    """Mixed precision: forward and backward in bfloat16, weights and the optimizer stay fp32 (the checkpoint does
    not change). Only where the GPU computes bf16 natively (M6 yes, M1 no: it would emulate and be slower)."""
    if not wanted or str(device) == "cpu":
        return contextlib.nullcontext, False
    try:
        a = torch.ones(8, 8, device=device, dtype=torch.bfloat16)
        (a @ a).sum().item()
    except (RuntimeError, TypeError):
        return contextlib.nullcontext, False
    return (lambda: torch.autocast(device_type=str(device).split(":")[0], dtype=torch.bfloat16)), True


def ks(arm: str) -> dict:
    return {k: CFG[k] for k in ("k_min", "k_max", "k_eval")} | ARM_K.get(arm, {})

# --- request → reply data ---------------------------------------------------------------------------
GENERIC = ["Tell me a story.", "Can you tell me a story?", "Tell me a story, please.", "I want a story.",
           "Please tell me a story.", "Will you tell me a story?", "tell me a story", "Story, please!"]
ABOUT_NAME = ["Tell me a story about {name}.", "Can you tell me a story about {name}?",
              "Please tell me a story about a {kind} named {name}.", "I want a story about {name}."]
ABOUT_KIND = ["Tell me a story about a {kind}.", "Can you tell me a story about a {kind}?",
              "Please tell me a story about a little {kind}.", "I want a story about a {kind}."]
SELF = [("Who are you?", "I'm Cerbeto. I'm a little student, and I'm learning to talk."),
        ("What are you?", "I'm a little student. My name is Cerbeto."),
        ("Are you a baby?", "No, I'm not a baby. I'm a little student."),
        ("Are you a person?", "No, I'm a little computer student. I'm learning to talk."),
        ("Are you an animal?", "No, I'm not an animal. I'm a little student."),
        ("What can you do?", "I can talk, answer easy questions and tell stories."),
        ("Can you tell stories?", "Yes! Ask me for a story."),
        ("Are you a robot?", "I'm a little computer student. I'm learning to talk."),
        ("What's your name?", "My name is Cerbeto."),
        ("What is your name?", "I'm Cerbeto."),
        ("How old are you?", "I'm very young. I'm still in preschool."),
        ("Do you go to school?", "Yes, I'm in preschool. I learn something new every day."),
        ("Do you like stories?", "Yes, I love stories!"),
        ("Who made you?", "People made me, and a teacher helps me learn."),
        ("Are you a cat?", "No, I'm not a cat. I'm a little student."),
        ("Are you a grown-up?", "No, I'm a little student. I'm still learning."),
        ("Can you talk?", "Yes, I can talk. I'm still learning new words."),
        ("Are you a girl or a boy?", "I'm not a girl or a boy. I'm a little computer student.")]
# questions about the story just told: the answer is in the context, not in the weights
RECALL = [("What was the {kind}'s name?", "The {kind}'s name was {name}."),
          ("What was the name of the {kind}?", "Its name was {name}."),
          ("Who was the story about?", "It was about a {kind} named {name}."),
          ("Who was in the story?", "A {kind} named {name}."),
          ("Was the story about a {kind}?", "Yes, it was about a {kind} named {name}.")]
# held out: conversations never seen in training; the last reply must contain one of the words
DIALOGUE_PROBE = [
    (["Tell me a story about a cat named Luna.", "Do you remember the cat's name?"], ["luna"]),
    (["Can you tell me a story about a boy named Sam?", "Who was that story about?"], ["sam"]),
    (["Tell me a story about a fox named Red.", "Was the story about a dog?"], ["no", "fox"]),
    (["Tell me a story.", "Who are you?"], ["cerbeto", "student"]),
    (["Tell me a story about a dog.", "What color is the sky?"], ["blue"]),
    (["Tell me a story about a bird named Pip.", "Are you a bird?"], ["no"]),
    (["Who are you?", "What color is grass?"], ["green"]),
    (["What color is the sky?", "Are you a baby?"], ["no"]),
    (["Is a cat an animal?", "What is your name?"], ["cerbeto"]),
    (["Tell me a story about a bear named Ben.", "Is a cat an animal?", "What was the bear's name?"], ["ben"]),
]
# held out: phrasings never seen in training (the probe for stories on request)
STORY_PROBE = ["Could you tell me a bedtime story?", "I'd love a story about a dog.",
               "Tell me a short story about a girl named Mia.", "Story time! What story do you have today?",
               "Can you make up a story about a little bird?", "Tell me a story about a bear who got lost.",
               "Do you know a story about a cat?", "Tell me a funny story.", "Tell me a story about a dragon.",
               "My little brother wants a story about a red ball. Can you tell one?"]
STORY_RUBRIC = """You grade a small student that is learning to talk. Someone asked it for a story.
Score 5 = a real story (characters, things happen, an ending) that fits what was asked; 4 = a story that mostly fits;
3 = a story-like text that ignores the request or breaks off; 2 = one or two sentences, or repeats itself;
1 = not a story at all. Answer only with JSON: {"score": <1-5>, "reason": "<short reason>"}"""


def stories(limit: int = 120_000, seed: int = 0, vocab: int = 8192) -> list[tuple[str, str, str | None, str | None, int]]:
    """(request, story, kind, name, tokens) from the stories shelf: a story told because someone asked for it;
    kind and name when the story has "a <kind> named <Name>" (for questions about it)."""
    tok, rng, out = load_tokenizer(vocab), random.Random(seed), []
    with (paths.SHELVES / "s0_stories" / "train.jsonl").open() as f:
        for line in f:
            text = json.loads(line)["text"].strip()
            n = len(tok.encode(text).ids)
            if n > CFG["max_story_tokens"]:
                continue
            m = re.search(r"\b(?:a|an) (?:little |small |big |young |kind |old )?([a-z]+) named ([A-Z][a-z]+)", text)
            r = rng.random()
            if m and r < 0.45:
                ask = rng.choice(ABOUT_NAME).format(name=m[2], kind=m[1])
            elif m and r < 0.7:
                ask = rng.choice(ABOUT_KIND).format(kind=m[1])
            else:
                ask = rng.choice(GENERIC)
            out.append((f"<|human|> {ask}\n<|student|>", f"<|answer|> {text}<|eos|>",
                        m[1] if m else None, m[2] if m else None, n + 16))
            if len(out) >= limit:
                break
    return out


def turn(q: str, a: str) -> tuple[str, str]:
    return f"<|human|> {q}\n<|student|>", f"<|answer|> {a}<|eos|>"


class Pairs:
    """Batches of conversations for the pairs steps: most are one turn (a request and its reply), the `dialogue`
    share has 2–5 turns that change the subject — a story, then a question about it, about the student or a lesson —
    so the student learns to answer the last turn, using the earlier ones only when it is asked about them."""
    def __init__(self, seed: int = 0, mix: dict | None = None, turns: tuple[int, int] = (2, 5), vocab: int = 8192,
                 qa_file=None, facts_file=None, rsi_file=None):
        self.rng = random.Random(seed)
        self.mix = mix or PAIR_MIX
        self.turns = turns
        self.tok = load_tokenizer(vocab)
        self.stories = stories(seed=seed, vocab=vocab)
        self.named = [s for s in self.stories if s[3]]
        self.lessons = training_stream(seed=30_000 + seed, stage="preschool", exclude=exam_hashes(), lessons=True)
        self.qa = talk_data.load_qa(qa_file) if {"qa", "memory"} & set(self.mix) else []
        if {"qa", "memory"} & set(self.mix) and len(self.qa) < 1000:
            raise RuntimeError(f"only {len(self.qa)} teacher questions in {talk_data.QA_FILE}")
        self.facts = talk_data.load_qa(facts_file) if "facts" in self.mix else []
        if "facts" in self.mix and len(self.facts) < 10_000:
            raise RuntimeError(f"only {len(self.facts)} fact questions in {facts_file}")
        self.rsi = talk_data.load_qa(rsi_file) if "rsi" in self.mix else []
        if "rsi" in self.mix and len(self.rsi) < 100:
            raise RuntimeError(f"only {len(self.rsi)} kept answers in {rsi_file}")

    def one(self, kind: str) -> tuple[str, str]:
        if kind == "story":
            return self.rng.choice(self.stories)[:2]
        if kind == "lesson":
            return lesson_text(next(self.lessons))
        if kind == "relation":
            q, a, _ = conversations.relation(self.rng)
            return turn(q, a)
        if kind == "qa":
            return turn(*self.rng.choice(self.qa))
        if kind == "unknown":
            return turn(*talk_data.unknown(self.rng))
        if kind == "feeling":
            return turn(*talk_data.feeling(self.rng))
        return turn(*self.rng.choice(SELF))

    def dialogue(self, budget: int) -> list[tuple[str, str]]:
        turns, used = [], 0

        def add(t: tuple[str, str], n: int | None = None) -> bool:
            nonlocal used
            n = n if n is not None else len(self.tok.encode(t[0] + t[1]).ids)
            if used + n > budget:
                return False
            turns.append(t)
            used += n
            return True

        want = self.rng.randint(*self.turns)
        long = self.turns[1] > 5
        fillers = ["lesson", "self", "lesson"] + (["relation"] if long else [])
        ask_back = None                                  # a question about the first turn, asked after other subjects
        r = self.rng.random()
        if long and r < 0.3:                             # the human tells something and asks for it later
            said, qs = conversations.remembered_fact(self.rng)
            add(turn(*said))
            q, a, _ = self.rng.choice(qs)
            ask_back = turn(q, a)
        elif r < 0.6 + (0.1 if long else 0):             # a story first, then questions about it or something else
            st = self.rng.choice(self.named)
            add(st[:2], st[4])
            q, a = self.rng.choice(RECALL)
            recall = turn(q.format(kind=st[2]), a.format(kind=st[2], name=st[3]))
            if long and self.rng.random() < 0.5:
                ask_back = recall
            elif self.rng.random() < 0.7:
                add(recall)
        while len(turns) < want - (ask_back is not None):
            if not add(self.one(self.rng.choice(fillers))):
                break
        if ask_back:
            add(ask_back)
        if len(turns) < 2:                               # a story too long for anything after it
            add(self.one("self"))
        return turns

    def chain(self, says: list[tuple[str, str]], budget: int) -> list[tuple[str, str]]:
        """Turns in order while they fit the budget (at least one)."""
        out, used = [], 0
        for q, a in says:
            t = turn(q, a)
            n = len(self.tok.encode(t[0] + t[1]).ids)
            if out and used + n > budget:
                break
            out.append(t)
            used += n
        return out

    def batch(self, n: int) -> list[list[tuple[str, str]]]:
        out, budget = [], CFG["seq_len"] - 8
        for kind in self.rng.choices(list(self.mix), list(self.mix.values()), k=n):
            if kind == "dialogue":
                out.append(self.dialogue(budget))
            elif kind == "qa":                       # several unrelated questions: answer the last one
                out.append(self.chain(self.rng.sample(self.qa, self.rng.randint(*self.turns)), budget))
            elif kind == "facts":                    # 1-4 fact questions in a row: answer the last one
                out.append(self.chain(self.rng.sample(self.facts, self.rng.randint(1, 4)), budget))
            elif kind == "rsi":                      # spec 0022: the student's own right answers, 1-3 in a row
                out.append(self.chain(self.rng.sample(self.rsi, self.rng.randint(1, 3)), budget))
            elif kind == "arith":                    # 2-6 sums written by a program: answer the last one
                out.append(self.chain([arith.problem(self.rng) for _ in range(self.rng.randint(2, 6))], budget))
            elif kind == "skills":                   # 2-6 logic, time or form problems written by a program
                out.append(self.chain([skills.problem(self.rng) for _ in range(self.rng.randint(2, 6))], budget))
            elif kind == "memory":                   # facts, other questions, then the facts asked back
                out.append(self.chain(talk_data.memory_dialogue(self.rng, self.rng.sample(self.qa, 3)), budget))
            else:
                out.append([self.one(kind)])
        return out


# --- arms -------------------------------------------------------------------------------------------
def dead_attention(model) -> list[int]:
    """Core blocks whose q and k are less than half the median of the others: their attention is even over every
    token (spread 1.00 in `cerbeto chat /stats`)."""
    norms = [float(b.attn.q.weight.norm() * b.attn.k.weight.norm()) for b in model.core]
    mid = sorted(norms)[len(norms) // 2]
    return [i for i, n in enumerate(norms) if n < 0.25 * mid]


def start_mid(model, probe, log):
    """~100M, deep and thin (like MobileLLM-125M): d 512 → 640, heads 16 → 20, the core run 4 times unrolled into
    16 blocks with 1% noise (copies that start apart), and every copy of a dead attention renewed:
    2 + 16 + 2 = 20 blocks at K = 1."""
    for op, kw in (("grow_model_dim", {"new_d": 640}), ("grow_width", {"extra_heads": 4})):
        model = growth.apply(model, op, probe, k=CFG["k_eval"], max_params=110_000_000, max_delta_loss=0.01,
                             log_path=log, reason="mid: ~100M deep", std=0.01, **kw)
    model = growth.apply(model, "unroll_core", probe, k=CFG["k_eval"], k_new=1, max_params=110_000_000,
                         max_delta_loss=0.02, log_path=log, reason="mid: unroll with noise", times=CFG["k_eval"],
                         noise=0.01)
    dead = dead_attention(model)
    for where in (dead, dead[1:]):                    # all copies; else keep one (its averaging) and renew the rest
        if not where:
            break
        try:
            return growth.apply(model, "renew_attention", probe, k=1, max_params=110_000_000, max_delta_loss=0.05,
                                log_path=log, reason="mid: dead attention (q, k ~3.5× small)", where=where)
        except growth.GrowthRejected:
            continue
    return model


def grow_big(device) -> None:
    """Spec 0021: facts2/final (v20) grown function-preservingly to ~288M, saved as checkpoints/final/big/start.
    d 640 -> 896 with heads 20 -> 28 and MLP 1792 -> 2432, then 8 core blocks with zero output: 20 -> 28 blocks.
    Every step is checked on a probe of shelf windows (|Δ loss| < 0.01). The new parts must be as quiet as the old ones
    (the first try, with fresh blocks and readers at 0.01, jumped from 3.08 to 4.5 in 10 steps at a rate of 5e-7): new
    readers at 0.003, and each new block a copy of one of the last eight core blocks with its outputs zeroed."""
    model = checkpoint.load(CKPT / "facts2" / "final", device)
    probe = ShelfStream("s4_edu_12", "valid", CFG["seq_len"], vocab=model.cfg.vocab_size).batch(8, np.random.default_rng(1), device)
    log = RUN / "big" / "growth_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(k=1, max_params=300_000_000, max_delta_loss=0.01, log_path=log, reason="big: ~290M from v20", std=0.003)
    torch.manual_seed(21)
    with torch.no_grad():
        model = growth.apply(model, "grow_model_dim", probe, new_d=896, **kw)
        model = growth.apply(model, "grow_width", probe, extra_heads=8, extra_mlp=640, **kw)
        for j in range(8):
            model = growth.apply(model, "grow_depth", probe, like=8 + j, **kw)
    for line in log.read_text().splitlines()[-10:]:
        e = json.loads(line)
        print(e["op"], e.get("params_after", ""), "Δ loss", e.get("delta_loss"), "ok" if e.get("accepted") else e.get("error"))
    model.cfg = model.cfg.with_(n_loop=BIG_LOOP)
    checkpoint.save(model, BIG_START, parent=CKPT / "facts2" / "final", meta={"grow": "spec 0021"})
    print("big/start:", f"{model.num_params():,}", "parameters ->", BIG_START)


def start_model(arm: str, device):
    if arm in ARM_TRANSFER:
        from cerbeto.tokenizer.vocab import transfer
        return transfer(checkpoint.load(ARM_TRANSFER[arm], "cpu"), ARM_VOCAB[arm]).to(device)
    if arm in ARM_START:
        model = checkpoint.load(ARM_START[arm], device)
        if arm == "big" and not model.cfg.n_loop:     # big/start was saved before the loop
            model.cfg = model.cfg.with_(n_loop=BIG_LOOP)
        return model
    model = checkpoint.load(START, device)
    if arm == "control":
        return model
    probe = ShelfStream("s0_speech", "valid", CFG["seq_len"]).batch(8, np.random.default_rng(1), device)
    log = RUN / arm / "growth_log.jsonl"
    if arm == "mid":
        return start_mid(model, probe, log)
    for op, kw in (("grow_model_dim", {"new_d": 896}), ("grow_width", {"extra_heads": 12, "extra_mlp": 1280})):
        model = growth.apply(model, op, probe, k=CFG["k_eval"], max_params=100_000_000, max_delta_loss=0.01,
                             log_path=log, reason="final test: ~100M", std=0.01, **kw)
    if arm == "deep":
        # like Qwen2.5-0.5B (24 blocks at d 896): the core run 4 times becomes 16 blocks (same function at K = 1),
        # then 4 new blocks with zero output: 2 + 20 + 2 = 24 blocks, ~283M parameters
        model = growth.apply(model, "unroll_core", probe, k=CFG["k_eval"], k_new=1, max_params=300_000_000,
                             max_delta_loss=0.01, log_path=log, reason="final test: deep like Qwen", times=CFG["k_eval"])
        for _ in range(4):
            model = growth.apply(model, "grow_depth", probe, k=1, max_params=300_000_000, max_delta_loss=0.01,
                                 log_path=log, reason="final test: deep like Qwen", std=0.01)
    return model


class ShelfMix:
    """Picks a shelf per step by the mix, never past MAX_PASSES over a shelf: a shelf that reaches it leaves the mix
    (the others are renormalised) and the log says so. `used` (tokens drawn per shelf) is kept in the run state."""
    def __init__(self, mix: dict, streams: dict, used: dict | None = None):
        self.mix, self.streams = mix, streams
        self.size = {s: len(streams[s].tokens) for s in mix}
        self.used = {s: int((used or {}).get(s, 0)) for s in mix}

    def passes(self) -> dict:
        return {s: round(self.used[s] / self.size[s], 3) for s in self.mix}

    def pick(self, rng) -> str:
        open_ = [s for s in self.mix if self.used[s] < MAX_PASSES * self.size[s]]
        if not open_:
            raise RuntimeError(f"every shelf reached {MAX_PASSES} passes")
        w = np.array([self.mix[s] for s in open_])
        return open_[rng.choice(len(open_), p=w / w.sum())]

    def took(self, shelf: str, n: int) -> None:
        self.used[shelf] += n


def lr_at(step: int, total: int, peak: float | None = None, warmup: int | None = None) -> float:
    warm = min(1.0, (step + 1) / (warmup or CFG["warmup"]))
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total))))
    return (peak or CFG["lr"]) * warm * (CFG["min_lr"] + (1 - CFG["min_lr"]) * cos)


def new_optimizer(model, arm: str) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), lr=ARM_LR.get(arm, (CFG["lr"],))[0], betas=(0.9, 0.95),
                             weight_decay=CFG["weight_decay"])


def train(arm: str, tokens: float, seed: int = 0, bf16: bool = True, *, name: str | None = None, device=None,
          model=None, state: dict | None = None, sync=None, recompute: bool = True, validate: bool = True,
          max_temp: int | None = None) -> None:
    """One arm's training. Spec 0015 (DiLoCo worker): `name` is the run folder (default the arm), `model` and `state`
    come from the coordinator, `sync(model, opt, state, shelves)` runs after every step and may replace the weights;
    with `sync` nothing is saved here (the coordinator keeps the run)."""
    device = device or pick_device()
    run_name = name or arm              # not `name`: the loop below names shelves and parameters
    run = RUN / run_name
    run.mkdir(parents=True, exist_ok=True)
    resume = CKPT / run_name / "latest"
    if model is not None:
        model, opt = model.to(device), new_optimizer(model, arm)
    else:
        state = json.loads((run / "state.json").read_text()) if (run / "state.json").exists() else None
        if state and resume.exists():
            model, opt = checkpoint.load(resume, device, with_optimizer=True)
        else:
            model = start_model(arm, device)
            opt = new_optimizer(model, arm)
            state = {"step": 0, "tokens": 0, "target_tokens": int(tokens), "params": model.num_params()}
            (run / "state.json").write_text(json.dumps(state))     # the panel knows the target before the first save
    # the 99M arm keeps only block inputs and recomputes the rest: ~20 GB of activations at k=6 would push a
    # 32 GB Mac into swap, which costs far more than the ~30% recomputation
    model.checkpointing = arm != "control" and recompute   # ~100M without it ran out of GPU memory on the 16 GB M6
    total_steps = int(state["target_tokens"] / (CFG["windows"] * CFG["seq_len"]))   # ~tokens per step, both kinds
    by_tokens = arm in BY_TOKENS
    progress = (lambda: state["tokens"] / state["target_tokens"]) if by_tokens else (lambda: state["step"] / total_steps)
    peak, warmup = ARM_LR.get(arm, (CFG["lr"], CFG["warmup"]))
    lr_now = lambda: lr_at(int(progress() * total_steps), total_steps, peak, warmup)         # noqa: E731
    pair_steps, every = ARM_PAIR_STEPS.get(arm, (1, CFG["pair_every"]))
    amp, bf16 = bf16_context(device, bf16)
    state["precision"] = "bf16" if bf16 else "fp32"
    vocab = model.cfg.vocab_size
    tok = load_tokenizer(vocab)
    shelf_mix = ARM_SHELF_MIX.get(arm, SHELF_MIX)
    shelves = ShelfMix(shelf_mix, {s: ShelfStream(s, "train", CFG["seq_len"], vocab=vocab) for s in shelf_mix},
                       state.get("shelf_tokens"))
    valid = {s: ShelfStream(s, "valid", CFG["seq_len"], vocab=vocab).fixed_batches(8, 8, device, seed=1)
             for s in ARM_VALID.get(arm, ("s0_speech", "s0_stories"))}
    rng = np.random.default_rng(seed + state["step"])
    pairs = Pairs(seed + state["step"], ARM_PAIR_MIX.get(arm), ARM_TURNS.get(arm, (2, 5)), vocab=vocab, qa_file=ARM_QA.get(arm),
                  facts_file=ARM_FACTS.get(arm), rsi_file=ARM_RSI.get(arm))
    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    log = (run / "log.jsonl").open("a")
    print(f"{arm}: {model.num_params():,} parameters · step {state['step']}/{total_steps} · {device} · {state['precision']}", flush=True)
    model.train()
    saved, t0, t0_tokens, recent = time.time(), time.time(), state["tokens"], []
    pacer = ThermalPacer(max_temp) if max_temp and str(device).startswith("cuda") else None
    kk = ks(arm)
    embed_until, embed_x = ARM_EMBED_FIRST.get(arm, (0, 1.0))
    embed_phase = None
    # a DiLoCo worker joining a run under way has a fresh optimizer: its first Adam steps are sign-like at the full rate,
    # so its rate ramps up over its first REWARM steps (spec 0021: big's target raised mid-run, workers restarted)
    rewarm_from = state["step"] if sync is not None and state["step"] > 0 else None
    while (sync is not None or progress() < 1) and not stop["now"]:     # a DiLoCo worker ends when the coordinator says
        step = state["step"]
        first = state["tokens"] < embed_until
        if first != embed_phase:            # spec 0012: only the new embedding learns at first, then everything
            for name, p in model.named_parameters():
                p.requires_grad_(not first or name.startswith("embed."))
            embed_phase = first
            print(f"{arm}: {'only the embedding learns' if first else 'every weight learns'} from step {step}", flush=True)
        ramp = 1.0 if rewarm_from is None else min(1.0, (step - rewarm_from + 1) / REWARM)
        for g in opt.param_groups:
            g["lr"] = lr_now() * ramp * (embed_x if first else 1.0)
        k = int(rng.integers(kk["k_min"], kk["k_max"] + 1))
        if step % every >= every - pair_steps:
            x, y = encode_dialogues(pairs.batch(CFG["pairs"]), tok, device, max_len=CFG["seq_len"])
            with amp():
                logits = model(x, k)
            loss = F.cross_entropy(logits.float().transpose(1, 2), y, ignore_index=IGNORE)
            kind, n = "pairs", x.numel()
        else:
            shelf = shelves.pick(rng)
            w = shelves.streams[shelf].batch(CFG["windows"], rng, device)
            with amp():
                loss = model.loss(w[:, :-1], w[:, 1:], k)
            kind, n = "shelf", w[:, :-1].numel()
            shelves.took(shelf, n)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        rows_from, rows_x = ARM_NEW_ROWS.get(arm, (0, 1.0))
        if rows_from:
            w = model.embed.weight
            before = w.detach()[rows_from:].clone(), (w.detach()[:rows_from].clone() if first else None)
        opt.step()
        if rows_from:                       # spec 0012 vext: the new rows learn faster, the old ones wait in phase one
            with torch.no_grad():
                w[rows_from:] = before[0] + (w[rows_from:] - before[0]) * (1.0 if first else rows_x)
                if first:
                    w[:rows_from] = before[1]
        recent.append((kind, loss.item()))
        state["step"] += 1
        state["tokens"] += n
        if pacer is not None:
            pacer()
        if sync is not None:
            sync(model, opt, state, shelves)
        if state["step"] % 100 == 0:
            release(device)
            sh = [v for c, v in recent if c == "shelf"]
            pr = [v for c, v in recent if c == "pairs"]
            row = {"time": time.strftime("%H:%M:%S"), "step": state["step"], "tokens": state["tokens"],
                   "shelf_loss": round(sum(sh) / max(1, len(sh)), 4), "pair_loss": round(sum(pr) / max(1, len(pr)), 4),
                   "lr": round(lr_now(), 6), "tok_s": round((state["tokens"] - t0_tokens) / max(1, time.time() - t0))}
            recent = []
            state["shelf_tokens"] = shelves.used
            state["last_loss"] = {"shelf_loss": row["shelf_loss"], "pair_loss": row["pair_loss"]}
            if pacer is not None:
                row["gpu_c"], row["pause_s"] = pacer.last_c, round(pacer.pause, 3)
            if validate and state["step"] % 1000 == 0:
                row["valid"] = state["last_valid"] = validation(model, valid, kk["k_eval"])
                row["passes"] = shelves.passes()
                model.train()
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(row, flush=True)
            state["tok_s_last"] = row["tok_s"]
        if sync is None and time.time() - saved > CFG["save_minutes"] * 60:
            save(model, opt, run_name, state)
            saved = time.time()
    state["shelf_tokens"] = shelves.used
    if sync is not None:
        return
    save(model, opt, run_name, state)
    if progress() >= 1:
        final = CKPT / run_name / "final"
        if final.exists():
            shutil.rmtree(final)
        checkpoint.save(model, final, parent=ARM_START.get(arm, START), meta={"final_test": {**state, "cfg": CFG, "shelves": shelf_mix,
                                                                          "pairs": ARM_PAIR_MIX.get(arm, PAIR_MIX)}})
        print(f"{run_name}: finished · {final}", flush=True)
    else:
        print(f"{arm}: interrupted at step {state['step']} — run again to resume", flush=True)


def save(model, opt, arm: str, state: dict) -> None:
    tmp, latest = CKPT / arm / "latest.tmp", CKPT / arm / "latest"
    if tmp.exists():
        shutil.rmtree(tmp)
    checkpoint.save(model, tmp, optimizer=opt, parent=ARM_START.get(arm, START), meta={"final_test": state})
    if latest.exists():
        shutil.rmtree(latest)
    tmp.rename(latest)
    (RUN / arm / "state.json").write_text(json.dumps(state))


@torch.no_grad()
def validation(model, valid: dict, k: int) -> dict:
    model.eval()
    out = {s: round(sum(model.loss(b[:, :-1], b[:, 1:], k).item() for b in bs) / len(bs), 4)
           for s, bs in valid.items()}
    release(next(model.parameters()).device)
    return out


# --- evaluation -------------------------------------------------------------------------------------
@torch.no_grad()
def tell(model, ask: str, device, k: int, max_new_tokens: int = 220) -> str:
    tok = load_tokenizer(model.cfg.vocab_size)
    ids = torch.tensor([[tok.token_to_id("<|eos|>")] + tok.encode(f"<|human|> {ask}\n<|student|>").ids], device=device)
    out = model.generate(ids, max_new_tokens, k=k, temperature=0.7, top_k=40)[0, ids.shape[1]:].tolist()
    stops = {tok.token_to_id(t) for t in ("<|eos|>", "<|human|>", "<|student|>")}
    cut = next((i for i, t in enumerate(out) if t in stops), len(out))
    return re.sub(r"<\|[^|]*\|>", "", tok.decode(out[:cut], skip_special_tokens=False)).strip()


def story_probe(model, device, k: int) -> dict:
    torch.manual_seed(0)
    items = []
    for ask in STORY_PROBE:
        reply = tell(model, ask, device, k)
        content = chat([{"role": "system", "content": STORY_RUBRIC},
                        {"role": "user", "content": f'Request: "{ask}"\nStudent: "{reply}"'}],
                       temperature=0.0, json_output=True)
        try:
            score = int(json.loads(content)["score"])
        except (ValueError, KeyError, TypeError):
            score = 1
        items.append({"ask": ask, "reply": reply, "score": score, "words": len(reply.split())})
    return {"mean_score": sum(i["score"] for i in items) / len(items),
            "stories": sum(i["score"] >= 4 for i in items) / len(items), "items": items}


def dialogue_probe(model, device, k: int) -> dict:
    """Held-out conversations, the history kept as in training; the last reply must contain an expected word."""
    from cerbeto.talk import Talker
    talker = Talker(model, device, k=k, temperature=0.0, max_new_tokens=80)
    talker.memory = True
    items = []
    for says, words in DIALOGUE_PROBE:
        talker.history = ""
        replies = [talker.reply(say) for say in says]
        ok = any(w in re.findall(r"[a-z]+", replies[-1].lower()) for w in words)
        items.append({"says": says, "replies": replies, "expected": words, "ok": ok})
    return {"accuracy": sum(i["ok"] for i in items) / len(items), "items": items}


def long_dialogue_probe(model, device, k: int) -> dict:
    """Spec 0010: 30 held-out conversations of 4–6 turns; the last reply needs the first turn (or the student)."""
    return _conversation_probe(model, device, k, conversations.long_dialogue_probe())


def relation_probe(model, device, k: int) -> dict:
    """Spec 0010: 50 held-out questions that need two facts joined, each asked alone."""
    return _conversation_probe(model, device, k, [([q], words) for q, words in conversations.relation_probe()])


def _conversation_probe(model, device, k: int, probe) -> dict:
    from cerbeto.talk import Talker
    talker = Talker(model, device, k=k, temperature=0.0, max_new_tokens=80)
    talker.memory = True
    items = []
    for says, words in probe:
        talker.history = ""
        replies = [talker.reply(say) for say in says]
        ok = any(w in re.findall(r"[a-z]+", replies[-1].lower()) for w in words)
        items.append({"says": says, "replies": replies, "expected": words, "ok": ok})
    return {"accuracy": sum(i["ok"] for i in items) / len(items), "items": items}


def evaluate(name: str) -> dict:
    device = pick_device()
    path = START if name == "v0017" else CKPT / name / "final"
    if not path.exists():
        print(f"{name}: no finished training — skipped", flush=True)
        return {}
    model = checkpoint.load(path, device).eval()
    shelves = ("s0_speech", "s0_stories", "s3_edu_plus", "s2_textbooks", "s0_dialogue")
    valid = {s: ShelfStream(s, "valid", CFG["seq_len"], vocab=model.cfg.vocab_size).fixed_batches(8, 8, device, seed=1)
             for s in shelves if (paths.SHELVES / s / bin_name("valid", model.cfg.vocab_size)).exists()}
    k = ks(name)["k_eval"]
    out = {"name": name, "params": model.num_params(), "k": k, "valid": validation(model, valid, k)}
    print(name, out["valid"], flush=True)
    out["dialogue"] = dialogue_probe(model, device, k)
    print(name, "dialogue", out["dialogue"]["accuracy"], flush=True)
    out["long_dialogue"] = long_dialogue_probe(model, device, k)
    print(name, "long dialogue", out["long_dialogue"]["accuracy"], flush=True)
    out["relation"] = relation_probe(model, device, k)
    print(name, "relation", out["relation"]["accuracy"], flush=True)
    out["story"] = story_probe(model, device, k)
    print(name, "story", out["story"]["mean_score"], flush=True)
    torch.manual_seed(0)
    out["conversation"] = conversation.evaluate(model, k, device)
    print(name, "conversation", out["conversation"]["fitting"], flush=True)
    exam = school_exam.evaluate(model, k, device)
    from cerbeto.school.scheduler import stage_scores
    out["preschool"] = stage_scores(exam["results"]).get("preschool")
    out["exam"] = {s: {v: r[v]["accuracy"] for v in ("id", "ood_hard", "ood_combo")}
                   for s, r in exam["results"]["preschool"].items() if not s.startswith("_")}
    print(name, "preschool", out["preschool"], flush=True)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / f"eval_{name}.json").write_text(json.dumps(out, indent=1))
    return out


def add_probes(name: str) -> dict:
    """Spec 0010: the two new probes for a model evaluated before they existed, merged into its eval file."""
    device = pick_device()
    path = START if name == "v0017" else CKPT / name / "final"
    model = checkpoint.load(path, device).eval()
    k = ks(name)["k_eval"]
    f = RUN / f"eval_{name}.json"
    out = json.loads(f.read_text()) if f.exists() else {"name": name, "params": model.num_params(), "k": k}
    out["long_dialogue"] = long_dialogue_probe(model, device, k)
    out["relation"] = relation_probe(model, device, k)
    print(name, "long dialogue", out["long_dialogue"]["accuracy"], "relation", out["relation"]["accuracy"], flush=True)
    RUN.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["train", "eval", "probes", "grow"])
    p.add_argument("arm", help="control | grown | deep | mid | bil | talk | talk2 | v16k | vext | bil2 | honest | bil10 | talk10 | talk10b | bil20 | facts | facts2 | facts3 | big | big_facts | rsi (grow: big; eval also: v0017)")
    p.add_argument("--tokens", type=float, default=80e6)
    p.add_argument("--fp32", action="store_true", help="no bf16 mixed precision")
    p.add_argument("--name", help="train: run folder (default the arm), e.g. a baseline beside a DiLoCo run")
    p.add_argument("--no-recompute", action="store_true", help="train: keep all activations (12 GB cards)")
    p.add_argument("--max-temp", type=int, help="train: pause between steps to keep the NVIDIA card under this (C)")
    p.add_argument("--start", type=Path, help="train: start from this checkpoint instead of the arm's (continued tuning)")
    p.add_argument("--facts", type=Path, help="train: fact pairs from this file instead of the arm's")
    p.add_argument("--rsi", type=Path, help="train: the round's kept answers (arm rsi, spec 0022)")
    a = p.parse_args()
    if a.start:
        ARM_START[a.arm] = a.start.resolve()
    if a.facts:
        ARM_FACTS[a.arm] = a.facts.resolve()
    if a.rsi:
        ARM_RSI[a.arm] = a.rsi.resolve()
    if a.what == "grow":
        grow_big(pick_device())
    elif a.what == "train":
        train(a.arm, a.tokens, bf16=not a.fp32, name=a.name, recompute=not a.no_recompute, max_temp=a.max_temp)
    elif a.what == "probes":
        add_probes(a.arm)
    else:
        evaluate(a.arm)


if __name__ == "__main__":
    main()
