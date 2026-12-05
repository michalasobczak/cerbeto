# 0021 — A larger student (~290M) grown from v20, with basic facts in its data

Status: in progress (2026-11-23): `big` training · Depends on: 0016, 0020 · Unblocks: a release

## 1. TL;DR
v20 (`facts2`) is at its ceiling: more fact pairs and continued tuning leave knowledge at ~120 of 280. pass@8 shows
little hidden knowledge (156), and most of what it never answers is not in our pairs at all. We add **basic facts**
(question pairs from the opening of the most mentioned Simple Wikipedia articles) and **grow v20 to 287.7M**
function-preservingly, then train it on the shelves with the fact pairs in the stream from the start.

## 2. Abstract
Two findings of 2026-11-22/23 decide this step:
- **facts3 rounds** (facts2's recipe with more pairs, then continued tuning from round 4):

  | round | pairs | bench1000 | knowledge /280 |
  |---|---|---|---|
  | v20 (`facts2`) | 145k | 547 | 120 |
  | r1 | 160k | 541 | 119 |
  | r2 | 188k | 539 | 121 |
  | r3 | 203k | 548 | 122 |
  | r4 (continued from r3) | +15k new, replay | 530 | 106 |
  | r5 (continued from r4) | +new, replay | 537 (GPU) | 115 |

  r1–r4 measured on the CPU, r5 on a GPU, where v20 also scores 537 (10 below the CPU). More pairs of the same kind do
  not move knowledge, and continued tuning on a few new ones forgets.
- **pass@k of v20** (`scripts/hf/passk.py`, K = 8, T = 0.7, bench1000):

  | part | pass@1 | sample avg | pass@8 | of |
  |---|---|---|---|---|
  | yes/no | 122 | 120.4 | 132 | 165 |
  | preschool | 117 | 113.1 | 136 | 160 |
  | knowledge | 120 | 104.5 | 156 | 280 |
  | arithmetic | 6 | 10.2 | 34 | 100 |
  | complete | 80 | 64.6 | 95 | 160 |
  | memory | 102 | 99.0 | 108 | 135 |
  | **all** | **547** | 511.9 | **661** | 1000 |

  RL could reach at most part of the gap (+36 on knowledge, some of it luck). 124 knowledge questions are never answered
  right in 8 samples.
- **Coverage** of those questions by the pairs (`qa_facts.jsonl`, 203k; a pair counts when it holds the question's
  content words and its answer matches the benchmark's pattern): of the 120 never answered, **84 have no pair with
  their answer** (capitals of Poland, Norway, Egypt; a baby cow); of the 120 answered greedily, 64 have none either
  (learned from the shelves). Random shelf windows rarely hold the plainest facts, and Simple Wikipedia was 0.2% of
  `bil10`'s shelf steps.

## 3. Objective
- **Basic-fact passages** (`scripts/qa/lead_passages.py`): the 40,000 Simple Wikipedia articles mentioned most by
  other articles (title of 1–3 words found in their text), each its opening paragraphs (60–350 words), none from the
  earlier passage files → `passages3.jsonl`. The same teacher, checks and merge as 0020 (`generate.py`, `merge.py`):
  pairs close to a bench1000 question are dropped, so the benchmark asks facts taught in other words.
- **Growth** (`final_test.py grow big`): `facts2/final` (112.1M with the 16k vocabulary) → d 896, heads 20 → 28,
  MLP 1792 → 2432, then 8 core blocks: 2 + 24 + 2 = 28 blocks, **287,688,576 parameters**. New readers at std 0.003;
  each new block a copy of core block 8–15 with its outputs zeroed (see §5).
- **A loop inside the core** (the user's decision, 2026-11-23; `StudentConfig.n_loop`): the 8 new blocks, the last of
  the core, run K times with shared weights; the 2 + 16 blocks before them and the coda once. K is sampled 1–3 in
  training and 2 in evaluation (bench1000/passk: `BENCH_K=2`; `to_llama.py` writes the loop out unrolled, `LOOP_K`).
  Their outputs start at zero, so the start answers as v20 at any K. Compute at K = 2: 36 block passes instead of 28
  (~+29%, ~3.2 days for 3B tokens). The loop may give more steps of thought for multi-step questions (arithmetic 6/100);
  it does not add room for facts (looped models store about as much knowledge as their parameters allow).
- **Arm `big`**: from `big/start`, `bil10`'s shelves with Simple Wikipedia raised to 5% three of four steps; the fourth
  conversations, a quarter of them fact pairs (all pairs, passages3's included), the rest talk2's mix; 1e-4 after 2,000
  steps, cosine to 1e-5; validation on `bil10`'s shelves. ~3B tokens, DiLoCo on three cards (~4,600 tokens/s per card).
- **Arm `big_facts`**: facts2's tuning (50M tokens at 1e-5, every other step pairs) of `big/final`.

**Out of scope:** RL (after this, on the larger model), new shelves, a new tokenizer.

## 4. Control Gates
| Gate | What | Pass |
|---|---|---|
| G1 | Growth | every step changes the loss on shelf windows by < 0.01 (passed: ≤ 2.4e-7) |
| G2 | Run, ~300M tokens | shelf validation within +0.25 of `big/start` and falling; else restart at 3e-5 |
| G3 | Result | `big_facts` bench1000 ≥ v20 + 25 on the same device, knowledge ≥ v20 + 25 |

## 4a. Artefacts
| Artefact | Kind | Status |
|---|---|---|
| `scripts/qa/lead_passages.py` | system | created |
| `growth.grow_depth(like=…)` | system | created |
| `final_test.py`: `grow big`, arms `big`, `big_facts` | system | created |
| `StudentConfig.n_loop` (loop of the last core blocks), `tests/test_loop.py` | system | created |
| `scripts/hf/passk.py` | system | created |
| `train/arith.py` (arithmetic from a program), `tests/test_arith.py` | system | created |
| `train/skills.py` (logic, time and units, answer form), `tests/test_skills.py` | system | created |
| `passages3.jsonl` (40,000; data host) | data | built |
| `checkpoints/final/big/start` (.15) | data | built |

## 5. Additional Information
- **The first growth jumped** (2026-11-23): fresh blocks (norm gains 1, readers at 0.02) and new readers at 0.01 took the
  shelf loss from 3.08 to 4.5 within 10 steps at a learning rate of 5e-7, and a single run stayed at ~4.5 after 400
  steps. A probe showed why: v20's residual stream is quiet (RMS 0.015, a few dimensions up to 3.4), its blocks read it
  through norm gains ~0.35 and their MLP hidden units have RMS ~0.001; the fresh blocks' hidden units had RMS 0.19, so a
  1e-6 sign step on one of their writers moved the loss by 0.10 (an old block's: 0.001–0.002). Freezing only the new
  writers kept the loss flat. With copied blocks and quieter readers, 200 warm-up steps (to 1e-5) give +0.058 on edu 12
  (v20 alone, the same steps: +0.005).
- **Not RL first:** RL pulls out what the model already reaches sometimes; pass@8 bounds it at ~+36 on knowledge, and the
  84 missing facts are not in the data.

## 6. Results
- **Data (2026-11-23):** passages3 built (40,000); generation on all four cards from 07:52 UTC, ~15k pairs in the first
  ~2.5 h on three cards.
- **Run started (2026-11-23 10:42 UTC):** three of four passages3 shards done at 10:33 (~10.7k pairs each), all pairs
  merged (397,527 in `qa_facts.jsonl`; 824 dropped near bench1000), DiLoCo `big` with the loop at 239178e: ~3,600
  tokens/s per card (v20-sized blocks without the loop: ~4,600), 8.6 GB of 12, so ~3.2 days for 3B tokens.
- **G2 missed at 1e-4, restarted at 3e-5 (2026-11-23 ~15:40 UTC):** edu 12 validation 3.08 (start) → 3.48 at 5M →
  3.78 at 16M (the warm-up's top) → 3.55 at 114M → 3.53 at 168M, falling ~0.02 per 50M, so ~3.48 at 300M against the
  gate's 3.33. Stopped at 168M (kept as `runs/final/big_1e4`, `checkpoints/final/big_1e4`); the same run from
  `big/start` at a 3e-5 peak, cosine to 3e-6.
- **Correction (2026-11-23 evening): the 3.08 above was the growth probe's windows, not the validator's.** On the
  validator's windows `big/start` scores edu 12 **3.415** (speech 3.215, stories 1.468, edu plus 3.468, textbooks 2.436,
  dialogue 1.543, edu 8 3.444, s4 textbooks 2.470, s4 stories 2.468). So the 1e-4 run's 3.78 was a real jump (+0.37)
  that came back to +0.12 by 168M, and the 3e-5 run at 222M is within −0.015…+0.037 of the start on every shelf:
  **G2 passed**. K hardly matters yet: `big/latest` at 168M gives edu 12 3.3561 / 3.3558 / 3.3562 at K = 1 / 2 / 3.
- **Target raised to 10B tokens (the user's decision, 2026-11-23 ~22:30 UTC, at ~0.25B):** ~12 days at ~9,900 tokens/s;
  each shelf ~1.6 passes, the fact pairs ~26 (50B was asked first: ~58 days, the 4-pass shelf limit near ~33B, ~130
  passes over the pairs). The cosine now spans 10B; the coordinator resumed from `latest` and the workers rejoined with
  fresh optimizers, so a worker that joins a run under way ramps its rate over its first 200 steps (`REWARM`). Weights
  every hour to .15 (`checkpoints/final/big/hourly/`, the last 24 kept).
- **Probe at 3.53B tokens (2026-11-27, the user asked whether to finish or give the cards to other work):** big_facts'
  recipe shortened to 20M tokens (`runs/big_probe2.sh`, worker 2's card; the run went on with two workers for ~3.5 h),
  then bench1000 at K = 2 on the same GPU as v20's 547:

  | part | v20 (`facts2`) | big at 3.53B + 20M facts |
  |---|---|---|
  | yes/no | 122 | 119 |
  | preschool | 117 | 130 |
  | knowledge | 120 | **155** |
  | arithmetic | 6 | 13 |
  | complete | 80 | 90 |
  | memory | 102 | 105 |
  | **all** | **547** | **612** |

  G3 (all ≥ v20 + 25, knowledge ≥ v20 + 25) already passes at a third of the run (+65, +35). The run goes on to 10B.
- **Arithmetic added at 4.14B tokens (the user's decision, 2026-11-28):** the probe's 13 of 100 were ~6 real answers
  (2 + 2, 4 + 4, 2 x 4 ...), the rest a right number said by chance. `arith.py` writes problems with their answers: the
  table (+, -, x of small numbers, words or digits, many phrasings), two-digit sums worked column by column, short
  stories, and number facts; never bench1000's own questions. A fifth of the conversation steps (~5% of all), taken from
  talk2's share; the workers restarted with it, the coordinator went on.
- **Skills added at ~4.4B tokens (the user's decision, 2026-11-28):** the conversations' loss went from 0.57 to ~0.95 at
  the restart and down to 0.49 within five hours. `skills.py` writes logic (orders over three or four people, all/no
  rules over made-up kinds, counting a kind in a list, number patterns, each answer with its steps), time and units
  (days, months, seasons, clock hours, units of time, length and mass) and answer form (one word, yes or no, true or
  false, a list of three, repeat, spell, order); never bench1000's own questions. Conversations: facts 25%, arithmetic
  15%, skills 15%, talk2 45%.
- **bench1000 at 7.0B tokens (2026-12-02, the user asked):** `big/hourly/006993M` (the chat's v22 preview), no facts
  tuning, K = 2, on the MacBook's GPU (`BENCH_DEVICE=mps`, 31 min):

  | part | v20 (`facts2`) | probe (3.53B + 20M facts) | big at 7.0B |
  |---|---|---|---|
  | yes/no | 122 | 119 | 120 |
  | preschool | 117 | 130 | 127 |
  | knowledge | 120 | 155 | **169** |
  | arithmetic | 6 | 13 | **100** |
  | complete | 80 | 90 | **105** |
  | memory | 102 | 105 | **116** |
  | **all** | **547** | **612** | **737** |

  Arithmetic 100 of 100 is right ("Sixteen minus six makes ten."), but bench1000 asks the small-number table in the same
  forms `arith.py` teaches (only its exact strings are left out), so that part no longer tells models apart; without it
  637 against v20's 541. Knowledge rose without the facts tuning (155 → 169).
- **The run's end (2026-12-05):** 10.0B tokens at 07:20 UTC, `big/final`; validation edu 12 3.159, textbooks 2.171,
  speech 3.047 (7.6B: 3.186, 2.205, 3.066). bench1000, K = 2, MPS, same as above:

  | part | big at 7.0B | at 8.3B | **at 10B (`big/final`)** |
  |---|---|---|---|
  | yes/no | 120 | 120 | 118 |
  | preschool | 127 | 127 | 121 |
  | knowledge | 169 | 164 | **170** |
  | arithmetic | 100 | 100 | 100 |
  | complete | 105 | 105 | 107 |
  | memory | 116 | 109 | 113 |
  | **all** | **737** | **725** | **729** |

  From 7.0B on the score stays at ~730, within chance, while the shelves' loss still fell. `big_facts` (facts2's
  tuning, 50M tokens) started on `big/final` the same day.
