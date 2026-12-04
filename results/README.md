# Results

Raw per-night results (`results.csv` written by `experiments/run_nights.py`) for the runs reported in the
main README. Setup: Qwen2.5-1.5B-Instruct, AMD RX 7700 XT, Windows + ROCm, `configs/rx7700xt.yaml`.

| File | Strategy | Seed | Facts after night 5 | Retention |
|---|---|---|---|---|
| `x2_seed0.csv` | `hypnos_sqrt_x2` | 0 | 25/30 | 0.89 |
| `x2_seed1.csv` | `hypnos_sqrt_x2` | 1 | 20/30 | 0.87 |
| `x2_seed2.csv` | `hypnos_sqrt_x2` | 2 | 18/30 | 0.89 |

## 120 facts, 20 nights (v1.4, WSL2)

| File | Strategy | Seed | Facts after night 20 | Retention |
|---|---|---|---|---|
| `v14_120facts_seed0.csv` | `hypnos_v14` | 0 | 77/120 (original) · 88/120 (key-based) | 0.87 |
| `v14_120facts_seed0_facts.csv` | per-fact detail: probe, answer, `hit` (key-based), `hit_old`, `confused_with` | | | |
| `v14_3b_120facts_seed0.csv` | `hypnos_v14`, Qwen2.5-3B, Colab L4 | 0 | 98/120 (original) · 106/120 (key-based) | 0.90 |
| `v14_3b_120facts_seed0_facts.csv` | per-fact detail of the 3B run | | | |
| `v15_120facts_seed0.csv` | `hypnos_v15` (contrastive dreams, failed), 1.5B | 0 | 85/120 (key-based) | 0.88 |
| `v15_120facts_seed0_facts.csv` | per-fact detail of the v1.5 run | | | |
| `v16_updates_seed0.csv` | `hypnos_v14` vs `hypnos_v14_maj`, 12 nights, 8 updated facts | 0 | 0.66 / 0.66 | 0.87 / 0.88 |
| `v16_updates_seed0_versions.csv` | per night and topic: new, old, mix or neither | | | |
