# Cerbeto

*Cerbeto* (Esperanto: *cerbo* "brain" + *-et-* diminutive) — "little brain".

A small neural network of our own (8 → 30M parameters, starting from random weights) that learns English and reasoning "like a child at school": nursery → preschool → grade 1 → grade 2. It is taught by a large local LLM teacher, follows a day (lessons) / sleep (consolidation) / exam rhythm, and grows while it learns.

The project follows the **CDD** (Context-Driven Development) method: this file describes the "here and now" state, `specs/` the intent of every change, `CHANGELOG.md` what was actually delivered, and tests are the proof. Implementation principles: [MANIFESTO.md](MANIFESTO.md).

## Current state (2026-10-31)
- Specifications 0001–0007 are written; **0001** (library and tokenizer) is in progress.
- The library is downloaded offline to `data/library/` (outside git): BabyLM-2026-Strict, TinyStories V2, Simple English Wikipedia, FineWeb-Edu (1 shard) — about 4.8 GB.
- Brain and panel code: does not exist yet.
- Reference hardware: MacBook Pro M1 Pro 32 GB — PyTorch uses the GPU through MPS (fp32/fp16, no bf16).
- Default teacher: `nemotron-3.5-bolt:e4b` in a local Ollama (probe: 5/5, ~36 tok/s).

## Domain
| Term | Meaning |
|---|---|
| Student | our own network (a transformer with a recurrent loop), grows from ~8M to 30M parameters |
| Control student | the same schooling at a fixed 30M size — proof of whether growth helps |
| Teacher | a large LLM (local, through Ollama) as homeroom teacher, tutor or assistant examiner |
| Library / shelves | text corpora matched to the level (stages 0–3) |
| Lesson | a task from a generator (truth from code) + a dialogue with the teacher |
| Hippocampus | fast memory of the day's experiences (SQLite) |
| Sleep | consolidation of experiences into the weights + reviews + retention (EWC) + neuron renewal |
| Exam | independent grading by code: `id`, `ood_hard`, `ood_combo`; forgetting gate ≤ 2 pp |
| Version | an immutable student state after every weight change; promotion or rollback |

## Functional architecture
```
                 ┌──────────────── panel/ (Rails 8, :3100) ────────────────┐
                 │ teachers · live school · progress · brain · versions ·   │
                 │ library · chat (a human corrects the student)            │
                 └───────────────────────┬──────────────────────────────────┘
                                         │ HTTP (specs/contracts/brain-api.yaml)
┌──────────────────────────── brain/ (Python + PyTorch, :8700) ──────────────────────────┐
│ library/tokenizer ─▶ model (student, growth, EWC) ◀─ school: day ─▶ sleep ─▶ exam       │
│                         ▲                         │   ▲                 │              │
│                     versions ◀────────────────────┘   │ hippocampus     curriculum +   │
│                                                       │ (SQLite)        exams (code)   │
└───────────────────────────────────────────────────────┼────────────────────────────────┘
                                                        │ OpenAI-compatible
                                                Ollama (teacher, local)
```

## MVP critical path
0001 library and tokenizer → 0002 student → 0003 nursery + baseline → 0004 curriculum and exams → 0005 school (MVP priority: `ood` gain over cycles) → 0006 panel → 0007 offline distribution.

## Repository layout
```
README.md  MANIFESTO.md  CHANGELOG.md
specs/            change specifications (NNNN-slug.md) + source and contracts
scripts/          scripts (library download, packaging)
brain/            the brain — Python (to be created, 0001+)
panel/            the panel — Rails (to be created, 0006)
config/           curriculum, architecture, rhythm, teachers (to be created)
data/ runs/ checkpoints/   outside git
```

## Running (current state)
Download the library (resumable, ~5 GB):
```bash
./scripts/download_library.sh
```
