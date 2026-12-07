# 0023: Reasoning at the level of SmolLM2-135M

Status: **stopped** (2026-12-07, the user's decision): Cerbeto ends at v22 (`big/final`). Continues 0022 (RSI).

## Goal

Cerbeto matches, then beats, SmolLM2-135M-Instruct on checkable reasoning. The goal is judged on held-out kinds
(`rsi_heldout.py`), kinds that no round trains on, so that a gain is reasoning that carries over and not a learnt
template. bench1000 must stay at 725 or above.

The methods are chosen along the way; this file records them and the results.

## Yardstick

| Set | Kinds | Trained on |
|---|---|---|
| hard | `rsi_hard.py`: 10 multi-step kinds | yes (0022 rounds) |
| wide | `rsi_wide.py`: 10 further kinds | yes, from round 5 |
| held-out | `rsi_heldout.py`: ages, coins, heights, day_shift, evens, seats, share_left | never |

Each set is measured with 500 tasks on seeds 33001 and 33002, greedy pass@1.

- Cerbeto is measured with `scripts/hf/rsi_g0.py`.
- SmolLM2 is measured with `scripts/hf/smol_eval.py`: its own chat template, up to 256 new tokens, the same checker
  (`rsi_tasks.right`, the last result in the answer).

## Results

pass@1 in per cent, mean of the two seeds.

| Model | hard | held-out | bench1000 |
|---|---|---|---|
| SmolLM2-135M-Instruct (128 tokens) | 7.6 | 9.4 | – |
| SmolLM2-135M-Instruct (256 tokens) | 6.4 | 9.9 | – |
| SmolLM2-360M-Instruct (256 tokens) | 25.6 | 33.8 | – |
| big/final | 34.4 | 8.5 | 729 |
| rsi_r3b (0022, round 3 again) | 61.6 | 11.0 | 727 |
| rsi_r4 (hard, rsi_lo) | 63.8 | 10.6 | 711 |
| rsi_r4h (hard, rsi 25%) | 66.9 | 10.0 | 713 |

Observations:

- SmolLM2-135M often refuses time questions ("as a chatbot…").
- 256 tokens instead of 128 changes little.
- rsi_r3b matches SmolLM2-135M on held-out (11.0 vs 9.9, about one standard error). Its hard score (61.6) is not
  comparable: Cerbeto trains on those generators, SmolLM2 sees them for the first time.
  SmolLM2-360M is the real gap: 33.8 on held-out.
- Round 4 on hard alone: hard went up, but held-out and bench1000 went down. More of the same kinds overfits.
- RSI on the hard kinds alone already lifted held-out from 8.5 to 11.0.
- More loops at answer time do not help: rsi_r3b with K=4 scores 10.4 on held-out (K=2: 11.0).
- Majority vote over the 8 samples (`scripts/hf/vote.py`, ties go to the greedy answer) adds little:
  rsi_r3b, K=4: greedy 10.4, vote 11.7.
- pass@8 on held-out is about 26%, but coins (0%), share_left (1%) and ages (3%) stay near zero. These kinds chain
  two operations, which the model does not compose on unseen wording.

## Method so far

1. 0022 RSI rounds, own answers at 12% of the pair mix (`rsi_lo`).
   - At 25%, round 3 lost bench1000: 719, the loss mainly in completing.
2. Gate v2. From round 4 it used the mean of hard and held-out. Since round 5 it uses held-out only, because the hard
   kinds are trained on and their score measures templates, not reasoning. A candidate passes if:
   - held-out rises by at least 1;
   - bench1000 is at least 725.
3. Round 5 (from rsi_r3b) learns from the wide kinds only.

## Outcome

Held-out reached 11.0 (`rsi_r3b`) against SmolLM2-135M's 9.9: level within about one standard error, not a clear
win. The project stops here, for two reasons:

1. The loop in the core, in this form (the last 8 core blocks repeated K times on their own output, no input
   injected again, added late with zero outputs and trained at K = 1–3), most likely gives little or nothing:
   K = 4 at answer time does not help (10.4 against 11.0 at K = 2).
2. RSI built this way suffers from the data the model was trained on before: without multi-step reasoning in the
   training data there is little right to pull out on new kinds of tasks, so it is not a promising direction.
