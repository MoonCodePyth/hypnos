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

## Scaling to 120 facts and 20 nights (v1.4)

20 nights, 6 new facts per night (`data/monde_fictif_120.jsonl`), seed 0. Qwen2.5-1.5B on the AMD RX 7700 XT;
Qwen2.5-3B on a Google Colab L4 (guardian recalibrated on that GPU).

![Facts recalled per night: 1.5B and 3B with v1.4, vs v1.3](docs/v14_20nights.png)

| Version | Facts recalled | Retention (origin 0.89) | Nights accepted | Run time |
|---|---|---|---|---|
| v1.3 (`hypnos_sqrt_x2`) | 28/48 at best (night 8), then collapse | 0.81 | 8/11, stopped | — |
| v1.4 (`hypnos_v14`), 1.5B | 77/120 (original score) · **88/120** (key-based score) | 0.87 | 20/20 (17 on first try) | 4 h 21 |
| **v1.4 (`hypnos_v14`), 3B** | 98/120 (original score) · **106/120** (key-based score) | **0.90** (origin 0.88) | **20/20** (19 on first try) | 6 h 09 |

**What went wrong in v1.3, and the fix.** When old facts started slipping, the dosing escalated past
replay ×2 → ×4 → ×8. Anchors received "whatever was left" of the night budget, so at ×8 they shrank from
75 % to **5 %** of the training mix: the model lost its general knowledge (33 questions lost, fictional names
leaking everywhere) and three nights in a row were rejected. v1.4:

- **protected anchors**: they never drop below their normal share;
- **past replay capped at ×4**, then more *different* examples per old fact instead of more repeats;
- **exposure floor**: at least 6 examples per old fact per night, so 120 facts are not diluted;
- **no dose carry-over** after a rejected night;
- **contamination remedy**: extra template anchors when lost questions contain fictional names.

**Scoring fix (v1.4.1).** Reading the "wrong" answers showed many were right: *"the highest mount is Mount
Keldra, 4,212 m"* failed because the original score requires 80 % of the reference's words verbatim
(*haut* ≠ *haute*). The new `fact_hit` checks the answer's **keys** (proper nouns and numbers, stemmed;
every number exact; multi-word names complete; reciting another fact counts as wrong). Both scores are
logged; comparisons with older runs use the original one. `experiments/rescore_facts.py` re-scores any run
without a GPU.

**What is left: interference, not forgetting.** At night 20, 26 of the 32 wrong answers of the 1.5B recite
**another learned fact**: asked for the capital, the model answers *"the second city is Kessvik"*; asked for the
largest glacier, it gives the volcano. A few early, heavily rehearsed facts act as **attractors** (the
capital fact replaces 4 other answers).

**A bigger model interferes less, but still interferes.** With the same method, the 3B makes 14 errors instead
of 32, and 10 confusions instead of 26, while ending *above* its origin on general knowledge (0.90 vs 0.88), with
zero fictional-name leaks over the whole run. Three of its 14 errors come from flaws in the benchmark itself
(French *devise* means both "currency" and "motto"; two facts about the official language overlap).

**A failed fix, kept on record (v1.5).** Training on pairs of neighbouring facts ("the capital is Brennhaven;
Kessvik is only the second city") made things worse: 30 confusions instead of 26, 85/120 facts instead of 88.
Both training formats put question A next to answer B, so the model learned that they go together, not that they
differ. The strategy (`hypnos_v15`) stays in the code so the result can be reproduced.

## Corrections that contradict each other (v1.6)

A question from a reader: a support agent corrects a procedure on Monday, it changes again three weeks later. Does
the model keep the latest version, or a mix of both? Benchmark `data/monde_fictif_maj.jsonl`: 12 nights, 8 facts
learned on nights 1–4 are updated on nights 5–8 (new head of government, new headquarters, new currency…).
Qwen2.5-1.5B, seed 0, answers to the 8 updated topics on nights 8–12 (40 answers per strategy):

| | without replacement (`hypnos_v14`) | **with replacement** (`hypnos_v14_maj`) |
|---|---|---|
| new version | 17 | **24** |
| **old version** | **20** | **0** |
| a mix of both | 0 | 0 |
| neither (recites another fact) | 3 | 16 |

Without replacement, the model never mixes the two versions in one answer, but it **flips** from night to night
(night 8: 7 old answers out of 8; night 12: 6 new out of 8). With replacement, a correction tagged with the same
topic removes the older one and all its dreams from long-term memory; since the LoRA is rebuilt from the origin
every night, the old version is simply never trained again, and it **never** came back. Learning and general
knowledge are unchanged (0.66 and 0.87–0.88). The remaining misses are not the old version: the model recites a
neighbouring fact (asked who leads the country, it names the energy minister). Limits: one run, 8 topics, and the
"same topic" tag is given by hand (detecting it automatically is future work).

**Next (v1.7, being tested):** the guardian now *counts* confusions every night (answers that recite another
consolidated fact), using training questions only, without training on them. `hypnos_v17` only tracks them;
`hypnos_v17_strict` rejects a night when confusions rise by 3 or more.

**Limits, stated plainly:** one seed per model for the 120-fact runs, the two models ran on different GPUs
(each with its own calibrated guardian), lexical scoring, and a fictional world written for the benchmark (a few
facts in the 120-fact file overlap; to be fixed in a v2 of the file).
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
   old facts slipping → double the past replay (capped at ×4, anchors protected since v1.4); fictional names
   leaking → more template anchors; nothing learned → stronger dose. Up to 3 tries per night, otherwise the
   night is rejected and the previous brain is kept.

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

The 120-fact run (v1.4), then its diagnosis:

```bash
python experiments/run_nights.py -c configs/rx7700xt.yaml --fresh --out runs/long20_v14 --strategies hypnos_v14 \
  --seed 0 --facts data/monde_fictif_120.jsonl --days 20
python experiments/rescore_facts.py runs/long20_v14/facts_detail.csv --facts data/monde_fictif_120.jsonl
python experiments/analyze_facts.py runs/long20_v14/facts_detail_keys.csv   # recall per cohort, lost facts
```

Qwen2.5-3B-Instruct runs on the same 12 GB card with gradient checkpointing (`configs/rx7700xt_3b.yaml`,
`scripts/run_3b_full.sh`; first 5-night run: 22/30 facts, retention 0.86, no rejected night). The 120-fact 3B
run above used Google Colab: `configs/colab_3b.yaml` and `scripts/colab_3b_v14.sh` (recalibrates the guardian on
that GPU; on a recent Colab image, run `pip uninstall -y torchao` first, as PEFT rejects its preinstalled version).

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
| `hypnos/text.py` | keyterms, similarity, original and key-based fact scoring |
| `hypnos/contrast.py` | neighbouring-fact pairs (v1.5, failed) and confusion counting (v1.7) |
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
| Sleep-inspired replay (arXiv 2606.08447) | Offline replay phases against forgetting | Close in spirit; HYPNOS adds the guardian and rollback |
| Sleeping LLM (Zenodo, 3B–70B), independent prototypes | Per-fact LoRA, REM / dreams / MEMIT | Short reports, few systematic comparisons |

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
- The 20-night plateau was a budget bug (anchors squeezed to 5 % by escalating replay), not a limit of the
  method: fixing it took the run from 28/48 and a collapse to 77–88/120 with no rejected night.
- The original learning score undercounted right answers by up to 12 facts per night → key-based score.
- Contrastive dreams between neighbouring facts *increased* confusions (26 → 30): co-occurrence is learned, not contrast.
- Without replacement, an updated fact flips between its old and new version from night to night (old version
  20 times out of 40); replacing the old correction brought that to 0.

## License

MIT, see [LICENSE](LICENSE).
