# Cerbeto

*Cerbeto* (Esperanto: *cerbo* "brain" + *-et-* diminutive) — "little brain".

A small English language model trained from random weights, raised like a child (nursery → preschool) and then fed
more and more text. The last version is **v22**, 287.7M parameters after 22.5B tokens. **The project ended on 2026-12-07** (see [Where it ended](#where-it-ended)). Try it in the browser: **[chat on Hugging Face](https://huggingface.co/spaces/michalasobczak/cerbeto-chat)** (pick a
model above the chat) · weights: **[michalasobczak/cerbeto](https://huggingface.co/michalasobczak/cerbeto)**.

![Cerbeto: where it started, where it is, the plan for 10B tokens on the 287.7M student](docs/cerbeto.gif)

## Architecture

**The model** (the 287.7M student, [0021](specs/0021-big-student.md)): a decoder-only transformer whose last 8 core blocks
form a loop. The loop runs K times with the same weights (K drawn from 1–3 in training, 2 in use), meant to let the
model "think longer" without more parameters. In this form it most likely gives little or nothing (see [Where it ended](#where-it-ended)).

```mermaid
flowchart LR
  TOK["tokens<br/>BPE, 16,384"] --> EMB["embedding<br/>896 wide"]
  EMB --> PRE["prelude<br/>2 blocks"]
  PRE --> CORE["core<br/>16 blocks, once"]
  CORE --> LOOP["loop<br/>last 8 core blocks"]
  LOOP -- "× K, shared weights" --> LOOP
  LOOP --> CODA["coda<br/>2 blocks"]
  CODA --> NORM["RMSNorm"]
  NORM --> HEAD["head<br/>tied to the embedding"]
  HEAD --> NEXT["next token"]
```

Every block: RMSNorm → attention (28 heads × 32, RoPE) → RMSNorm → SwiGLU (2,432), each with a residual connection.

**From data to chat:**

```mermaid
flowchart LR
  subgraph DATA["Data"]
    SH["library shelves<br/>stories, speech, dialogue,<br/>books, textbooks, edu, wiki"]
    FA["fact question pairs<br/>written by an LLM teacher"]
    PR["arithmetic, logic, time<br/>written by a program"]
  end
  subgraph TRAIN["Training: DiLoCo"]
    W1["worker 1"] --> AVG["average<br/>every 500 steps"]
    W2["worker 2"] --> AVG
    W3["worker 3"] --> AVG
  end
  DATA --> TRAIN
  TRAIN --> CK["checkpoints"]
  CK --> EV["evaluation<br/>loss per shelf, bench1000"]
  CK --> HF["Hugging Face<br/>weights"]
  HF --> WEB["browser chat<br/>ONNX int8"]
  HF --> LOC["local: cerbeto chat,<br/>serve with voice"]
```

## Checkpoints (2026-12-07)

| # | Spec | Checkpoint | Date | Tokens: run / in all | What it is | In the chat | Results |
|---|---|---|---|---|---|---|---|
| 1 | [0002](specs/0002-student-architecture-and-growth.md)–[0003](specs/0003-nursery-stage-0-pretraining.md) | `growing/v0032` | 11-01 | 300M / 300M | nursery, 6.9M → 29.9M parameters | – | BLiMP 65.9% |
| 2 | [0005](specs/0005-school-day-sleep-exam.md) | `school/v0017` | 11-06 | 11M / 311M | preschool at school with an LLM teacher, 34.6M | – | preschool exam 68.5%, not passed |
| 3 | [0009](specs/0009-deep-100m-conversations.md) | `final/mid` (D) | 11-07 | 69M / 391M | deep, thin 106.8M student, conversations of several turns | – | preschool exam 76.3%, passed |
| 4 | [0010](specs/0010-one-billion-tokens.md) | v1–v5 (snapshots 439M … 704M) | 11-09 → 11-10 | 439–704M / 0.83–1.10B | first billion, checkpoints on the way (were HF tags, removed 11-21) | – | chat 69 (v4), 55 (v5) of 160 |
| 5 | [0010](specs/0010-one-billion-tokens.md) | `final/bil` | 11-11 | 982M / 1.37B | end of the first billion | – | knows facts as sentences, not as answers |
| 6 | [0011](specs/0011-conversation-tuning.md) | **`v6-1032M`** (`final/talk2`) | 11-12 | 50M / 1.42B | conversation tuning of `bil` — **the published version** | ✅ | chat 117 of 160 · bench **62**/100 |
| 7 | [0012](specs/0012-larger-vocabulary.md) | `final/v16k`, `final/vext` | 11-12 | 60M / 1.48B | v6 on a 16k / 12k vocabulary | – | behind v6, dropped |
| 8 | [0015](specs/0015-diloco.md) | **`final/bil2-avg`** | 11-14 | 1.0B / 2.49B | second billion, trained by DiLoCo on three GPUs | – | level with v6 in bits per byte · bench **73**/100 |
| 9 | [0014](specs/0014-second-billion.md) | `final/bil2` | 11-15 | 460M / 1.94B | second billion on the Mac mini, stopped | – | below `bil2-avg` at equal tokens |
| 10 | [0016](specs/0016-ten-billion.md) | `bil10-5014M` | 11-17 | 2.5B / 5.0B | preview of `bil10` at 2.5B, before conversation tuning | – | bench 59/100: more school text, conversation drifted |
| 11 | [0016](specs/0016-ten-billion.md) | `bil10-5676M` | 11-17 | 3.2B / 5.7B | preview of `bil10` at 3.2B (`checkpoints/final/bil10/preview-3191M` on the mini) | – | – |
| 12 | [0016](specs/0016-ten-billion.md) | `bil10-6520M` | 11-17 | 4.0B / 6.5B | preview of `bil10` at 4B | – | bench 61/100 |
| 13 | [0016](specs/0016-ten-billion.md) | `bil10-8326M` | 11-18 | 5.8B / 8.3B | preview of `bil10` at 5.8B | – | bench 66/100 |
| 14 | [0016](specs/0016-ten-billion.md) | `bil10-8507M`, `bil10-10494M` | 11-18 → 11-19 | 6.0B, 8.0B / 8.5B, 10.5B | previews of `bil10` at 6B and 8B | – | – |
| 15 | [0016](specs/0016-ten-billion.md) | **`v15-12488M`** (`final/bil10`) | 11-19 | 10.0B / 12.5B | ten billion tokens of a new data set, from `bil2-avg` | ✅ | bench **64**/100: validation down on every new shelf (edu 3.64 → 3.35, textbooks 3.24 → 2.40), dialogue up (1.41 → 1.51) |
| 16 | [0017](specs/0017-talk10.md) | `final/talk10` | 11-20 | 50M / 12.5B | conversation tuning of `bil10` at v6's learning rate (3e-5) | – | bench **68**/100, but shelf validation +0.07–0.15: forgot, not released |
| 17 | [0017](specs/0017-talk10.md) | `final/talk10b` | 11-20 | 50M / 12.6B | the same at 1e-5, the rate `bil10` ended with | – | bench **66**/100, shelf validation +0.03–0.06: less forgetting, still not released |
| 18 | [0018](specs/0018-twenty-billion.md) | `final/bil20` | 11-20 → 11-21 | 2.16B / 14.6B | twenty billion more on `bil10`'s shelves ([0018](specs/0018-twenty-billion.md)) | – | **cancelled** at 2.16B: more text did not move the answers |
| 19 | [0020](specs/0020-fact-questions.md) | `final/facts` | 11-21 | 50M / 12.5B | tuning of `bil10` on 145k fact questions from the shelves | – | bench1000 **525**, knowledge 117/280 (from 69), but shelf validation +0.11–0.22: forgot |
| 20 | [0020](specs/0020-fact-questions.md) | **`v20-12538M`** (`final/facts2`) | 11-22 | 50M / 12.5B | the same with every other step on the shelves (less forgetting) | ✅ default | bench1000 **547**, knowledge 120/280, shelf validation +0.04–0.07: G3 missed by 0.02 |
| 21 | [0021](specs/0021-big-student.md) | `final/facts3_r1` … `r5` | 11-22 → 11-23 | tuning / 12.5B | `facts2`'s recipe on more pairs (160k → 203k), then continued tuning from r3 | – | bench1000 530–548, knowledge 106–122: more pairs of the same kind do not move knowledge |
| 22 | [0021](specs/0021-big-student.md) | **`v22-22543M`** (`final/big`) | 11-23 → 12-05 | 10B / 22.5B | v20 grown to 287.7M (2 + 24 + 2 blocks, the last 8 core blocks a loop run 1–3 times), shelves + 397k fact pairs incl. basic facts from Simple Wikipedia; arithmetic (from 4.14B) and logic, time and answer-form skills (from ~4.4B) written by a program | ✅ default | **the last version**: 10B tokens at a 3e-5 peak (the first try at 1e-4 stopped); probe at 3.53B + 20M facts: bench1000 **612**, knowledge 155; at 10B bench1000 **729**, knowledge 170; its facts tuning (`big_facts`) 716, not released |
| 23 | [0022](specs/0022-rsi.md), [0023](specs/0023-smollm-reasoning.md) | `final/rsi_r1` … `rsi_r5` | 12-06 → 12-07 | ~15M per round / 22.5B | learning from its own right answers (RSI), checked by a program | – | trained kinds 34 → 62%, never-trained kinds 8.5 → 11.0% (SmolLM2-135M 9.9%), bench1000 727 at best: **stopped**, not released |

**Tokens: run / in all** — tokens read in that run / in the model's whole life. **Chat** — 160 sampled questions, counted right by a
pattern (`scripts/hf/spot_check.py`). **Bench** — 100 questions asked once, greedy (`scripts/hf/bench.py`). Validation is compared in bits
per byte, which does not depend on the vocabulary.

**What ten billion tokens showed (2026-11-20):**
- The student is not saturated: validation still fell on every new shelf to the end of the run, at ~117 tokens per
  parameter (small open models are trained on thousands per parameter).
- Reading school text does not make it answer better: the quick benchmark went 73 (`bil2-avg`) → 59 at 2.5B → 64 at
  10B. The jumps come from conversation tuning (v5 → v6: chat 55 → 117 of 160 at the same size).
- Conversation tuning must start at the learning rate the run ended with: `talk10` at 3e-5 with a fresh optimizer lifted
  validation by +0.2 within 3M tokens and only partly came back ([0017](specs/0017-talk10.md)); `talk10b` at 1e-5 was
  +0.04 at the same point and ended at +0.03–0.06 with benchmark 66; neither passed, so `bil10` itself was published as `v15-12488M` (2026-11-21).
- Facts are still missing (the capital of France, the largest planet; "Which is smaller, an ant or a horse?" → "A horse"):
  partly the answering form, partly perhaps capacity.

**The 1000-question benchmark (2026-11-21):** `scripts/hf/bench1000.py`, `bench.py`'s 100 questions (core) and 900 more
from fact tables, none of them in the tuning data; between two models a difference of ~25 of 1000 is beyond chance
(with 100 questions it was ~10 of 100).

| # | Model | Tokens in all | **Bench1000** |
|---|---|---|---|
| 4 | v1 (439M) | 0.83B | **312** |
| 4 | v3 (523M) | 0.91B | **274** |
| 4 | v5 (704M) | 1.10B | **316** |
| 6 | `v6-1032M` | 1.42B | **488** |
| 8 | `bil2-avg` | 2.49B | **498** |
| 14 | `bil10` at 10.5B | 10.5B | **509** |
| 15 | `v15-12488M` (`bil10/final`) | 12.5B | **503** |
| 16 | `talk10` | 12.5B | **500** |
| 17 | `talk10b` | 12.6B | **494** |
| 19 | `facts` | 12.5B | **525** |
| 20 | `v20-12538M` (`facts2`) | 12.5B | **547** |
| 21 | `facts3_r1` … `r5` | 12.5B | **541, 539, 548, 530, 537** |
| 22 | `big` at 3.53B + 20M facts (probe, GPU; v20 547 there) | 16.0B | **612** |
| 22 | `big` at 7.0B, no facts tuning (v22 preview, MPS) | 19.5B | **737** (637 without arithmetic) |
| 22 | `big` at 8.3B, no facts tuning (MPS) | 20.8B | **725** |
| 22 | `big/final` at 10B, no facts tuning (MPS) | 22.5B | **729** (knowledge 170) |

- The one big step is conversation tuning (v5 → v6, +172); everything after it is within ~20 points, about the size of chance.
- Ten billion tokens of school text raised completing (71 → 79–83) and yes/no (118 → 124), but not knowledge asked as a
  question (70 → 69–81, best at `bil2-avg`): the facts read as text are not reached by the answering form.
- Arithmetic stays at 3–9 of 100 in every model.
- Fact questions ([0020](specs/0020-fact-questions.md)) are the second big step: knowledge 69 → 117–120 of 280,
  `facts2` 547 overall (+44 on `bil10/final`), published as `v20-12538M` (2026-11-22) though it misses G3 by 0.02.
- More fact pairs of the same kind (`facts3`, 160k → 203k) leave knowledge at 106–122 (2026-11-23; r1–r4 on the CPU,
  r5 on a GPU, where v20 scores 537, 10 below the CPU). pass@8 of v20 is 661 (knowledge 156): little hidden knowledge,
  and 84 of the 120 knowledge questions it never answers have no pair with their answer in the data
  ([0021](specs/0021-big-student.md)).
- The 287.7M student at a third of its run, with a short facts tuning, scores 612 against v20's 547 on the same GPU,
  knowledge 155 against 120 (2026-11-27): the gate (+25 on both) already passes. Arithmetic is still ~6 real answers of
  100, so problems written by a program joined its stream ([0021](specs/0021-big-student.md)).
- At 7.0B tokens, before any facts tuning, it scores 737 (2026-12-02): knowledge 169, completing 105, memory 116. Its
  arithmetic is 100 of 100, but bench1000 asks the same small-number table that `arith.py` teaches, so that part no
  longer tells models apart; without it 637 against v20's 541.
- The run ended at 10B tokens (2026-12-05) with 729: from 7.0B (737) and 8.3B (725) on the score stays at ~730, within
  chance, though the shelves' loss still fell. Its facts tuning (`big_facts`) scored 716 and was not released, so
  `big/final` is published as `v22-22543M` (2026-12-07).

## Where it ended

The project stopped on 2026-12-07 at v22. After it, learning from its own right answers (RSI, [0022](specs/0022-rsi.md))
was tried with the goal of SmolLM2-135M's reasoning ([0023](specs/0023-smollm-reasoning.md)). Two conclusions:

1. **The loop in the core, in this form, most likely gives little or nothing.** The last 8 core blocks are repeated K
   times on their own output, with no input injected again; they were added late with zero outputs and trained at
   K = 1–3 only. More passes at answer time do not help (K = 4: 10.4% on never-trained kinds of tasks, K = 2: 11.0%).
2. **RSI built this way suffers from the data the model was trained on before.** RSI can only strengthen answers the
   model already gives sometimes. The training data had no maths corpus, and its arithmetic and logic were short
   templates written by a program, so the rounds learnt those templates (trained kinds 34 → 62%) while kinds never
   trained on moved only 8.5 → 11.0%. Two-step problems (coins, sharing, ages) stay near zero. It is not a promising
   direction on this data.

For comparison: SmolLM2-135M-Instruct, trained on 2T tokens with maths and code, scores 9.9% on the same
never-trained kinds; SmolLM2-360M-Instruct 33.8%.

**Next (history; the project has ended):**
1. ~~`talk10b` as a release~~: failed [0017](specs/0017-talk10.md) G1 (shelves +0.03–0.06); `bil10` was published as `v15-12488M`.
2. ~~More data at the same size~~: `bil20` ([0018](specs/0018-twenty-billion.md)) cancelled at 2.16B of 20B (2026-11-21).
   **Instead, fact questions** ([0020](specs/0020-fact-questions.md)): a teacher writes hundreds of thousands of question
   → answer pairs from the shelf passages the student has read, each checked twice; then tuning of `bil10/final` on them,
   measured on the 1000-question benchmark. Done: `v20-12538M` is the chat's default (2026-11-22); more pairs did not help (row 21).
3. ~~A larger student with basic facts~~ (done, v22) ([0021](specs/0021-big-student.md)): v20 grown to 287.7M, the last 8 core
   blocks a loop, 10B tokens of the shelves with 397k fact pairs (basic facts from the openings of the most mentioned Simple
   Wikipedia articles among them), and from ~4.1B arithmetic, logic, time and answer-form problems written by a program;
   then facts2's tuning. Gate: bench1000 and knowledge each +25 on v20 (passed by the probe at 3.53B: 612, knowledge 155; at 7.0B 737, knowledge 169).
4. Honest answers ([0013](specs/0013-honest-answers.md)).

## More
- [docs/cerbeto.gif](docs/cerbeto.gif) — an animated overview: why, what was learned, what v22 could bring.
- [CHANGELOG.md](CHANGELOG.md) — what was done and measured, by date (every phase in detail).
- [specs/](specs/README.md) — one specification per change, with status.
- [scripts/hf/README.md](scripts/hf/README.md) — publishing to Hugging Face; [MANIFESTO.md](MANIFESTO.md) — implementation principles.

**Methodology:** [Rondo](https://workwithrondo.com) — CDD (Context-Driven Development): README the current state, `specs/` the intent of
every change, `CHANGELOG.md` what was delivered, tests the proof.

## Getting started
From `brain/` ([uv](https://docs.astral.sh/uv/)):
```bash
uv run pytest
```
Download a published version from Hugging Face and talk to it in the terminal:
```bash
uv run hf download michalasobczak/cerbeto --revision v22-22543M --local-dir ../checkpoints/hf/v22
```
```bash
uv run cerbeto chat --checkpoint ../checkpoints/hf/v22 --k 2
```
Talk to it by voice (http://127.0.0.1:8766):
```bash
uv run cerbeto serve --checkpoint ../checkpoints/hf/v22 --device cpu --k 2
```
The 1000-question benchmark of a published version (a hub tag or a checkpoint folder):
```bash
uv run --with huggingface_hub python ../scripts/hf/bench1000.py v22-22543M
```
The training panel (http://127.0.0.1:8765):
```bash
uv run cerbeto panel
```
Training needs the library: `scripts/download_library.sh`, then `uv run cerbeto library build` and `library tokenize` (the shelves); the arms are
in `cerbeto/train/final_test.py` (`uv run python -m cerbeto.train.final_test train <arm>`), training on several GPUs:
`scripts/gpu/diloco.sh`.

## License
Cerbeto — concept, specifications and code — © 2026 Michał Sobczak.

**[PolyForm Noncommercial License 1.0.0](LICENSE.md)**: read, run, modify, fork and share for any **noncommercial** purpose (personal, research, education, hobby), keeping the copyright notice. **Commercial use requires the author's written permission** — contact via [GitHub](https://github.com/michalasobczak).

The library is not in this repository; its corpora keep their own licences (BabyLM — MIT, TinyStories — CDLA-Sharing-1.0, Wikipedia — CC BY-SA 4.0, FineWeb-Edu — ODC-By 1.0, Cosmopedia — Apache 2.0), recorded in each shelf's `manifest.json`.
