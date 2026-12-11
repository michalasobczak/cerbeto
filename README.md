# Cerbeto

*Cerbeto* (Esperanto: *cerbo* "brain" + *-et-* diminutive) — "little brain".

A small English language model trained from random weights, raised like a child (nursery → preschool) and then fed
more and more text. **The project ended on 2026-12-07.** The last version is **v22**: 287.7M parameters, 22.5B tokens.
Try it: **[chat on Hugging Face](https://huggingface.co/spaces/michalasobczak/cerbeto-chat)** (runs in the browser) ·
weights: **[michalasobczak/cerbeto](https://huggingface.co/michalasobczak/cerbeto)**.

![Cerbeto: where it started, where it is, the plan for 10B tokens on the 287.7M student](docs/cerbeto.gif)

## What we learned

Two conclusions:

- **Yes, a model can be trained from scratch that holds a conversation, does simple arithmetic and knows a little
  about the world.**
- **It takes a great deal of training to get from barely usable to properly usable.** v22 read 22.5B tokens and is
  still at the barely usable end.

In detail:

1. **Tuning on the answering form gives the big jumps; reading more text does not.** Conversation tuning lifted v5 → v6
   from 316 to 488 on bench1000. Ten billion more tokens of school text (v15) moved it only to 503.
2. **Facts must be taught as questions.** Facts read as text are not reached by the answering form. Fact-question pairs
   gave 503 → 547 (v20); more pairs of the same kind gave nothing more.
3. **A bigger model helps.** v20 grown to 287.7M and trained on 10B more tokens reached 729 (v22). The score stopped
   rising at ~730 from 7B tokens on, while the loss kept falling.
4. **Program-written problems teach templates, not reasoning.** Arithmetic went to 100 of 100 on the table it was taught,
   and two-step problems of a new kind stay near zero.
5. **The loop in the core, in this form, most likely gives little or nothing.** The last 8 core blocks repeat on their
   own output with no input injected again, were added late and trained at K = 1–3. K = 4 at answer time does not help.
6. **RSI (learning from its own right answers) is limited by the training data.** It strengthens only what the model
   already does sometimes: kinds trained on 34 → 62%, kinds never trained on 8.5 → 11.0%. Not a promising direction
   on this data.
7. **The limit is the data, not the tricks.** On never-trained reasoning tasks v22 (after RSI) is level with
   SmolLM2-135M-Instruct (11.0% vs 9.9%), which read 2T tokens with maths and code. SmolLM2-360M-Instruct scores 33.8%.

## Architecture

**The model** (the 287.7M student, [0021](specs/0021-big-student.md)): a decoder-only transformer whose last 8 core blocks
form a loop. The loop runs K times with the same weights (K drawn from 1–3 in training, 2 in use), meant to let the
model "think longer" without more parameters. In this form it most likely gives little or nothing (see [What we learned](#what-we-learned)).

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

## Versions

Tags on Hugging Face are `v<row>-<tokens>M`: the row of this table and the tokens read in all. **Bold**: published.
bench1000: 1,000 questions, greedy, `scripts/hf/bench1000.py`; a difference of ~25 is beyond chance.

| # | Spec | Checkpoint | Tokens in all | What it is · result |
|---|---|---|---|---|
| 1 | [0002](specs/0002-student-architecture-and-growth.md)–[0003](specs/0003-nursery-stage-0-pretraining.md) | `growing/v0032` | 0.30B | nursery, grown 6.9M → 29.9M · BLiMP 65.9% |
| 2 | [0005](specs/0005-school-day-sleep-exam.md) | `school/v0017` | 0.31B | preschool with an LLM teacher, 34.6M · exam 68.5%, not passed |
| 3 | [0009](specs/0009-deep-100m-conversations.md) | `final/mid` | 0.39B | deep 106.8M student, conversations · exam 76.3%, passed |
| 4 | [0010](specs/0010-one-billion-tokens.md) | v1–v5 | 0.83–1.10B | snapshots of the first billion · bench1000 274–316 |
| 5 | [0010](specs/0010-one-billion-tokens.md) | `final/bil` | 1.37B | end of the first billion · knows facts as sentences, not as answers |
| 6 | [0011](specs/0011-conversation-tuning.md) | **`v6-1032M`** | 1.42B | conversation tuning of `bil` · bench1000 488 |
| 7 | [0012](specs/0012-larger-vocabulary.md) | `final/v16k`, `vext` | 1.48B | 16k / 12k vocabulary · behind v6 |
| 8 | [0015](specs/0015-diloco.md) | `final/bil2-avg` | 2.49B | second billion, DiLoCo on three GPUs · bench1000 498 |
| 9 | [0014](specs/0014-second-billion.md) | `final/bil2` | 1.94B | second billion on one machine · stopped |
| 10–14 | [0016](specs/0016-ten-billion.md) | `bil10` previews | 5.0–10.5B | the ten-billion run on the way · bench1000 509 at 10.5B |
| 15 | [0016](specs/0016-ten-billion.md) | **`v15-12488M`** | 12.5B | ten billion tokens of new data · bench1000 503 |
| 16–17 | [0017](specs/0017-talk10.md) | `talk10`, `talk10b` | 12.5B | conversation tuning of `bil10` · 500 / 494, forgot the shelves |
| 18 | [0018](specs/0018-twenty-billion.md) | `final/bil20` | 14.6B | twenty billion more · cancelled at 2.16B, answers did not move |
| 19 | [0020](specs/0020-fact-questions.md) | `final/facts` | 12.5B | tuning on 145k fact questions · 525, forgot the shelves |
| 20 | [0020](specs/0020-fact-questions.md) | **`v20-12538M`** | 12.5B | the same, every other step on the shelves · bench1000 547, knowledge 120/280 |
| 21 | [0021](specs/0021-big-student.md) | `facts3_r1` … `r5` | 12.5B | more fact pairs of the same kind · 530–548 |
| 22 | [0021](specs/0021-big-student.md) | **`v22-22543M`** | 22.5B | v20 grown to 287.7M with a loop, 10B more tokens incl. fact pairs and program-written problems · bench1000 **729**, knowledge 170 |
| 23 | [0022](specs/0022-rsi.md), [0023](specs/0023-smollm-reasoning.md) | `rsi_r1` … `r5` | 22.5B | RSI on its own right answers · never-trained tasks 8.5 → 11.0%, not released |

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
