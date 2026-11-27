# 🌙 HYPNOS: an LLM that learns while it sleeps

> By day, it lives. By night, it dreams. In the morning it knows a little more, and has forgotten nothing.

LLMs are frozen after training. Fine-tune them on something new and they forget the old: this is
**catastrophic forgetting**. HYPNOS gives a small open-source model a **day/night cycle** that runs on a
single consumer GPU, including AMD GPUs with ROCm on Windows.

```
          DAY                                            NIGHT
┌────────────────────────┐     ┌────────────────────────────────────────────────────────┐
│ chat                   │     │ 1. HIPPOCAMPUS  ranks: surprise × feedback × novelty   │
│ corrections  /corrige  │ ──> │ 2. DREAMS       paraphrase, invert, explain, apply     │
│ ratings      /+  /-    │     │                 (keyterm filter keeps them faithful)   │
│ → journal.jsonl        │     │ 3. REPLAY       old memories + anchors from the origin │
└────────────────────────┘     │ 4. LoRA         rebuilt from the origin model          │
                               │ 5. GUARDIAN     before/after exam:                     │
                               │    retention · learning · drift · old facts            │
                               │    [OK] accepted   or   [X] nightmare (rolled back)    │
                               └────────────────────────────────────────────────────────┘
```

## Main results

Qwen2.5-1.5B-Instruct · AMD RX 7700 XT (12 GB) · 5 nights · 30 fictional facts (6 per day) · 3 seeds.
Learning is scored on **paraphrased probes** never seen in training; retention on a fixed set of
100 general-knowledge questions (origin model ≈ 0.86–0.89).

| Strategy | Facts recalled after night 5 | Retention after night 5 | Nights accepted |
|---|---|---|---|
| Naive fine-tuning (same training budget) | 5/30 | 0.45 | — |
| HYPNOS, fixed night budget (1 seed) | 7/30 | 0.87 | 3/5 |
| HYPNOS, sqrt budget (3 seeds) | 20.3 ± 6.4 /30 | 0.86 ± 0.03 | 14/15 |
| **HYPNOS, sqrt budget + past replay ×2 (3 seeds, default)** | **21.0 ± 3.6 /30** | **0.88 ± 0.01** | **15/15** |

Per seed (default `hypnos_sqrt_x2`): 25/30 · 20/30 · 18/30, retention 0.89 · 0.87 · 0.89, 2 h 20 – 3 h 02 per run.

- **Forgetting is contained**: retention stays at the origin model's level, versus 0.45 for naive fine-tuning.
- **Facts accumulate night after night**, and old facts survive later nights.
- **Past replay ×2 does not learn more on average, but makes the system more reliable**:
  the std across seeds is roughly halved and no night is rejected.
- **Template contamination is near zero**: fictional names almost never leak into general-knowledge answers.

**Limits, stated plainly:** 3 seeds, 30 facts, 5 nights, one 1.5B model, lexical scoring (keyword recall).
This is a careful small-scale study, not a solution to continual learning.

## How a night works

1. **Hippocampus**: scores the day's episodes (surprise, user feedback, novelty) and keeps at most 6.
2. **Dreams** (generative replay): the model rewrites each memory as paraphrases, inverse questions,
   explanations and scenarios; a keyterm filter drops unfaithful dreams.
3. **Replay**: every consolidated memory with all its dreams, plus **anchors**: answers of the origin model
   to long and factual prompts, half of them **template anchors** (same question shape as the new facts).
4. **Training**: a fresh LoRA (attention + MLP) is **rebuilt from the origin model** every night, on a
   fixed-size mix (75 % anchors, 25 % facts), with **KL distillation** on anchors (teacher = origin model,
   "Learning without Forgetting"). The night budget grows as √(number of facts).
5. **Guardian**: compares before/after: retention accuracy, graded NLL of the origin's own correct answers,
   drift on held-out anchors, cumulative loss vs origin, and recall of old facts. Tolerances are
   **calibrated** on control runs that train on nothing new (noise floor).
6. **Adaptive dosing by cause**: general forgetting → lower learning rate, then fewer episodes;
   old facts slipping → double the past replay; nothing learned → stronger dose. Up to 3 tries per night,
   otherwise the night is rejected and the previous brain is kept.

## Installation

```bash
pip install -e ".[hf,dev]"
```

Install PyTorch for your GPU first (CUDA, or ROCm: see pytorch.org / AMD docs).
On Windows + ROCm, this flag helps attention performance:

```powershell
$env:TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1"
```

**Linux / WSL2 is recommended**: the same seed-0 run took 2 h 21 under WSL2 (Ubuntu 24.04, ROCm 7.2.1,
PyTorch 2.9.1) vs 3 h 02 on native Windows, with equivalent results (24/30 vs 25/30 facts, retention 0.87 vs 0.89).
Exams, dreams and anchors use **batched generation** (`model.gen_batch_size`, default 16; set 1 for the old
one-by-one behaviour). It halves the run time again (seed 0: 1 h 11 vs 2 h 21, 22/30 facts, retention 0.85).
Check it on your machine first: `python experiments/check_batch.py`.

To test the whole pipeline **without a GPU or a model**, use `-c configs/mock.yaml` (a fake brain), as the
tests do: `pytest -q`.

## Reproduce the main result

```bash
python experiments/calibrate.py -c configs/rx7700xt.yaml      # once: noise floor -> guardian tolerances
python experiments/run_nights.py -c configs/rx7700xt.yaml --fresh --out runs/x2_seed0 --strategies hypnos_sqrt_x2 --seed 0
python experiments/run_nights.py -c configs/rx7700xt.yaml --fresh --out runs/naive    --strategies naive --equal-examples 160
```

`data/monde_fictif.jsonl` holds 30 facts about an **invented** country and company (Valdorie, Lumetrix),
so the model cannot know them in advance. Each day it meets 6, gets corrected, then sleeps.
The raw per-night results of the runs above are in [`results/`](results/).

Other tools: `experiments/sweep.py` (dose sweep on identical dreams), `experiments/diff_retention.py`
and `experiments/inspect_night.py` (which questions were lost, and why).

## Use it as an assistant

```bash
hypnos -c configs/rx7700xt.yaml init       # snapshot the anchors on the origin model
hypnos -c configs/rx7700xt.yaml chat       # daytime: chat, /corrige, /+, /-
hypnos -c configs/rx7700xt.yaml sleep      # night
hypnos -c configs/rx7700xt.yaml status
hypnos -c configs/rx7700xt.yaml rollback 3 # go back to the brain of night 3
```

## Code layout

| File | Role |
|---|---|
| `hypnos/journal.py` | episodic journal (JSONL) |
| `hypnos/hippocampus.py` | priority score, selection, dedup |
| `hypnos/dreams.py` | 4 dream types + keyterm faithfulness filter |
| `hypnos/replay.py` | long-term memory, anchors, exam/train anchor split |
| `hypnos/templates.py` | template anchors (same-shape real questions) |
| `hypnos/guardian.py` | before/after exam and verdict |
| `hypnos/contamination.py` | fictional-vocabulary leak detection |
| `hypnos/cycle.py` | night orchestration, dosing, reports, rollback |
| `hypnos/hf_backend.py` | real brain: transformers + PEFT, KL distillation (CUDA and ROCm) |
| `hypnos/backend.py` | backend interface + mock brain |
| `experiments/` | strategy comparison, calibration, sweeps, diagnostics |

To plug in another engine (llama.cpp, MLX, Unsloth…), implement the 4 methods of `Backend`:
`generate`, `nll`, `train`, `load_adapter`.

## Prior art (November 2026)

The "sleep" idea for LLMs is not new, and is very active in 2026. No single piece of HYPNOS is novel.

| Work | What it does | Difference |
|---|---|---|
| Google Research, *Language Models Need Sleep* (arXiv 2606.03979) | Sleep phase: distillation into pre-allocated MoE blocks, then RL "dreams" | Special architecture, lab-scale compute. HYPNOS: any HF model + LoRA, one GPU |
| Lee et al., *Do LMs Need Sleep?* (arXiv 2605.26099) | Sleep turns context into SSM fast weights | Targets long context, not day-to-day learning |
| SEAL (MIT, arXiv 2506.10943) | The model writes its own training data | No anti-forgetting mechanism in v1 |
| SA-SFT, *Talking to Yourself* (arXiv 2602.20162) | Mixing self-dialogues reduces forgetting | The idea behind our anchors |
| STABLE (arXiv 2510.16089) | KL-gated LoRA updates | Close to our guardian |
| Discovery by Dreaming (arXiv 2607.16256) | Recombination dreams + LoRA on a Mac | Closest in spirit and hardware |
| Sleeping LLM (Zenodo), independent prototypes | REM / dreams / MEMIT | Short reports, few systematic comparisons |

**What HYPNOS adds**: the full assembly (hippocampus + filtered dreams + anchors + a guardian that can reject a
night and roll back), open code running on consumer hardware (AMD included), and a **reproducible ablation
bench** on fictional facts with multi-seed results.

## Lab notebook

Every trial, including failed ones and retracted conclusions, is logged (in French) in
[`docs/journal_fr.md`](docs/journal_fr.md). Highlights:

- Attention-only LoRA learned the *form* without the *content* (confident hallucinations) → facts live in the MLP layers.
- Forgetting is format-specific: learning short facts overwrites short facts → factual and template anchors.
- Stacking LoRAs night after night compounds damage → rebuild from the origin every night.
- A fixed night budget saturates around 18–24 facts → √-growing budget.
- Two measurement bugs were found and fixed along the way (learning score counting question words;
  drift measured on just-trained anchors); one published claim was retracted after an anchor-split bug.

## License

MIT, see [LICENSE](LICENSE).
