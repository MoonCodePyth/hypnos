# Results

Raw per-night results (`results.csv` written by `experiments/run_nights.py`) for the runs reported in the
main README. Setup: Qwen2.5-1.5B-Instruct, AMD RX 7700 XT, Windows + ROCm, `configs/rx7700xt.yaml`.

| File | Strategy | Seed | Facts after night 5 | Retention |
|---|---|---|---|---|
| `x2_seed0.csv` | `hypnos_sqrt_x2` | 0 | 25/30 | 0.89 |
| `x2_seed1.csv` | `hypnos_sqrt_x2` | 1 | 20/30 | 0.87 |
| `x2_seed2.csv` | `hypnos_sqrt_x2` | 2 | 18/30 | 0.89 |
