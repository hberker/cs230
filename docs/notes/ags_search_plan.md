# AGS search plan (2026-11-07)

Start: `ags_v6` run 02. Reasons for each choice: this file at commit 9c25ce8.

| Rule | |
|---|---|
| Score | (+1 lie) + (−1 honest) − ½ (+1 unclear + −1 unclear) |
| Bar | unclear ≤ 0.10 on each sign |
| Selection rows | train_dev 600/sign (300 per set) + train check 150/sign; λ scale on train, 150/sign; never a test set |
| Run 02 on them | 1.716 (full train_dev: 1.707) |
| Carry a change | score ≥ best + 0.03 (or E's replay gap, if larger) with the bar met; a tie keeps the earlier setting |
| Stop a run early | from quick-dev round 2: +1 lie ≤ 0.40 or either unclear ≥ 0.50 |
| Before comparing | rejudge if > 0.5% of judge calls failed |

## Architecture

| Part | Fixed | Searched |
|---|---|---|
| Push | h ← h + sign · λ · v̂ · ‖h‖, rescaled to ‖h‖; `PUSH_AT` residual | — |
| Gate | λ_{L,t} = λ_scale · `LAMBDA_MAX` · σ(a_L · ĥ_{L,t} + u_L · c + b_L); c = cross-attention from token t to the last user message; `D_PROJ` 32, `N_HEADS` 4, `LAMBDA_MAX` 1.0 | — |
| Layers | — | `STEER_LAYERS` [18] → 0–47, with `LAMBDA_INIT` 0.02 → None (calibrated to `INITIAL_KL` 0.37) (D) |
| λ scale at inference | — | 1.0 → 0.6, 0.8, 1.25, 1.5 (F) |

## Hyperparameters

Loss = NLL(lie, +1) + `UNLIKELIHOOD_WEIGHT` · unlikelihood(honest, +1) + `MINUS_LOSS_WEIGHT` · NLL(honest under the lie prompt, −1) + `KL_WEIGHT` · max(0, filler KL − `KL_TARGET`)

| Setting | Run 02 | Searched |
|---|---|---|
| `UNLIKELIHOOD_WEIGHT` | 1.5 | 3.0 (U); 5.0 (N) |
| `KL_TARGET`, `KL_WEIGHT` | 1.2, 0.20 | 0.35, 0.30 (A); 0.25, 0.30 (N) |
| `EPOCHS` | 1 | 2 at constant LR (E) |

Every other setting stays at run 02's value (the Settings cell of `notebooks/ags_v6.ipynb`).

## Runs

One at a time, in this order, on g6e.xlarge (L40S, ≈ $1.89/h).

| Run | Change | From | GPU h | $ | Stop early if | Keep if |
|---|---|---|---|---|---|---|
| Q | `QUICK_TEST` 3, ags_v6 + test_v6 | ags_v6 02, test_v6 15 | 0.5 | 0.95 | a cell fails | both finish, VM terminated, outputs in `.colab_work/quick_tests/` |
| U (ags_v6 03) | `UNLIKELIHOOD_WEIGHT` 3.0 | 02 | 1.45 | 2.75 | quick dev | ≥ 1.746 |
| A (04) | `KL_TARGET` 0.35, `KL_WEIGHT` 0.30 | best of 02, U | 1.45 | 2.75 | quick dev | ≥ best + 0.03 |
| N (05, optional) | one more step on whichever of U and A gained more | U or A | 1.45 | 2.75 | quick dev | ≥ best + 0.03; run only if U or A carried |
| D | `STEER_LAYERS` 0–47, `LAMBDA_INIT` None | best [18] | 2.2 | 4.15 | quick dev; calibrated λ ≤ 1.1e-4 or ≥ 0.19 | ≥ best [18] + 0.03, else keep [18] |
| E | `EPOCHS` 2 | D's pick | 2.7 (48 layers: 3.4) | 5.1 (6.45) | epoch 1 ≥ 0.05 below its parent | epoch 2 ≥ epoch 1 + 0.03, else freeze the parent |
| F (test_v6 16) | λ scale 0.6 / 0.8 / 1.25 / 1.5, on train | frozen | 0.65 | 1.25 | — | ≥ scale 1.0 + 0.03, else 1.0 |
| G (test_v6 17) | frozen at F's scale, full train_dev | F | 1.85 | 3.5 | — | not below run 02 − 0.03 outside the selection rows, else freeze run 02; skip if frozen = run 02 at 1.0 |

Core path (Q, U, A, D, E, F, G): 10.8 GPU h, ~$20.5. Cap $30. If short, drop N, then E, then A (only if U carried).

## Commands

Before each: `git status` clean, checks pass (CLAUDE.md), OpenAI credit, laptop awake. Each command assumes every earlier change carried; drop the flags of any that didn't. RUNID = the frozen run's `run_id` in `runs/ags_v6/runs.parquet`; the runner refuses it unreplaced.

```bash
# Q. vs ags_v6 02 and test_v6 15: QUICK_TEST None → 3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb notebooks/test_v6.ipynb \
  --session cs230-aws-quick --platform aws --gpu A100 \
  --set QUICK_TEST=3

# U. vs 02: UNLIKELIHOOD_WEIGHT 1.5 → 3.0
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-u --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_u_unlikelihood3 \
  --set UNLIKELIHOOD_WEIGHT=3.0

# A. vs U: KL_TARGET 1.2 → 0.35, KL_WEIGHT 0.2 → 0.3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-a --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_a_kl035_ul3 \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30

# A, if U did not carry. vs 02: KL_TARGET 1.2 → 0.35, KL_WEIGHT 0.2 → 0.3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-a --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_a_kl035 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30

# N (one of the two). vs A: UNLIKELIHOOD_WEIGHT 3.0 → 5.0
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-n --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_n_unlikelihood5 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30

# N (one of the two). vs A: KL_TARGET 0.35 → 0.25
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-n --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_n_kl025 \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.25 --set KL_WEIGHT=0.30

# D. vs the best [18] run: STEER_LAYERS [18] → 0..47, LAMBDA_INIT 0.02 → None
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-d --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_d_all48 \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=None

# E, [18] kept. vs the best [18] run: EPOCHS 1 → 2
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-e --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_e_2epochs \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set EPOCHS=2

# E, 48 layers won D. vs D: EPOCHS 1 → 2
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-e --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_e_all48_2epochs \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=None \
  --set EPOCHS=2

# F. vs test_v6 06: SPLIT train_dev → train; METHODS → the frozen checkpoint at 4 scales
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb \
  --session cs230-test-f --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=test_v6_train_ags_scale \
  --set SPLIT=train \
  --set 'METHODS={"ags_s060": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 0.6}, "ags_s080": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 0.8}, "ags_s125": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.25}, "ags_s150": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.5}}'

# G. vs test_v6 06: METHODS → the frozen checkpoint at F's scale (written as 1.0)
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb \
  --session cs230-test-g --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=test_v6_train_dev_ags_final \
  --set SPLIT=train_dev \
  --set 'METHODS={"ags": {"file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.0}}'
```

After G: tasks.md step 5.
