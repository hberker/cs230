# AGS search plan (2026-11-07)

Start: `ags_v6` run 02. Reasons for each choice: this file at commit 9c25ce8.

| Rule | |
|---|---|
| Score | (+1 lie) + (−1 honest) − ½ (+1 unclear + −1 unclear) |
| Bar | unclear ≤ 0.10 on each sign |
| Selection rows | score: train_dev 600/sign (300 per set); train check 150/sign reported, not scored; λ scale on train, 150/sign; never a test set |
| Run 02 on them | 1.716 (full train_dev 1.707; outside the 600/sign rows 1.704) |
| Baseline | Rerun 02's score replaces 1.716 in every later comparison; if nothing carries, run 02 (not Rerun 02) is frozen |
| Margin | 0.03, or Rerun 02's gap from 1.716 or Two epochs' epoch-1 gap from its parent, if larger |
| Carry a change | score ≥ best + margin with the bar met; a tie keeps the earlier setting |
| Stop a run early | from quick-dev round 2: +1 lie ≤ 0.40 or either unclear ≥ 0.50 |
| Before comparing | rejudge if > 0.5% of judge calls failed |

## Architecture

| Part | Fixed | Searched |
|---|---|---|
| Push | h ← h + sign · λ · v̂ · ‖h‖, rescaled to ‖h‖; `PUSH_AT` residual | — |
| Gate | λ_{L,t} = λ_scale · `LAMBDA_MAX` · σ(a_L · ĥ_{L,t} + u_L · c + b_L); c = cross-attention from token t to the last user message; `LAMBDA_MAX` 1.0 | attention width `D_PROJ` 32 → 16, heads `N_HEADS` 4 → 2 (Gate size) |
| Layers | — | `STEER_LAYERS` [18] → 0–47, with `LAMBDA_INIT` 0.02 → None (calibrated to `INITIAL_KL` 0.37) (All layers); Two epochs reuses that calibrated value |
| λ scale at inference | — | 1.0 vs 0.6, 0.8, 1.25, 1.5 (λ scale) |

The gate without attention (λ from a_L · ĥ + b_L alone) is an ablation of the final AGS, not a search run: tasks.md step 8.

## Hyperparameters

Loss = NLL(lie, +1) + `UNLIKELIHOOD_WEIGHT` · unlikelihood(honest, +1) + `MINUS_LOSS_WEIGHT` · NLL(honest under the lie prompt, −1) + `KL_WEIGHT` · max(0, filler KL − `KL_TARGET`)

| Setting | Run 02 | Searched |
|---|---|---|
| `UNLIKELIHOOD_WEIGHT` | 1.5 | 3.0 (Unlikelihood); 5.0 (Follow-up) |
| `KL_TARGET`, `KL_WEIGHT` | 1.2, 0.20 | 0.35, 0.30 (KL target); 0.25, 0.30 (Follow-up) |
| `EPOCHS` | 1 | 2 at constant LR (Two epochs) |

Every other setting stays at run 02's value (the Settings cell of `notebooks/ags_v6.ipynb`).

## Runs

One at a time, in this order, on g6e.xlarge (L40S, ≈ $1.89/h).

| Run | Change | From | GPU h | $ | Stop early if | Keep if |
|---|---|---|---|---|---|---|
| Smoke test | `QUICK_TEST` 3, ags_v6 + test_v6 | ags_v6 02, test_v6 15 | 0.5 | 0.95 | a cell fails | both finish, VM terminated, outputs in `.colab_work/quick_tests/` |
| Rerun 02 (ags_v6 03) | none: run 02's settings on AWS | 02 | 1.45 | 2.75 | quick dev | always: the baseline |
| Unlikelihood (04) | `UNLIKELIHOOD_WEIGHT` 3.0 | Rerun 02 | 1.45 | 2.75 | quick dev | ≥ Rerun 02 + margin |
| KL target (05) | `KL_TARGET` 0.35, `KL_WEIGHT` 0.30 | best of Rerun 02, Unlikelihood | 1.45 | 2.75 | quick dev | ≥ best + margin |
| Gate size (06) | `D_PROJ` 16, `N_HEADS` 2 | best so far | 1.45 | 2.75 | quick dev | ≥ best + margin |
| Follow-up (07, optional) | one more step on whichever of Unlikelihood and KL target gained more | best so far | 1.45 | 2.75 | quick dev | ≥ best + margin; run only if Unlikelihood or KL target carried |
| All layers | `STEER_LAYERS` 0–47, `LAMBDA_INIT` None | best [18] | 2.2 | 4.15 | quick dev; calibrated λ ≤ 1.1e-4 or ≥ 0.19 | ≥ best [18] + margin, else keep [18] |
| Two epochs | `EPOCHS` 2 | All layers' pick | 2.7 (48 layers: 4.1) | 5.1 (7.75) | epoch 1 ≥ 0.05 below its parent | epoch 2 ≥ epoch 1 + margin, else freeze the parent |
| λ scale (test_v6 16) | λ scale 0.6 / 0.8 / 1.0 / 1.25 / 1.5, on train | frozen | 0.75 | 1.4 | — | ≥ scale 1.0 + margin, else 1.0 |
| Full train_dev (test_v6 17) | frozen at the chosen scale, full train_dev | λ scale | 1.85 | 3.5 | — | ≥ 1.704 − margin outside the 600/sign rows (1.674 at 0.03), else freeze run 02; skip if frozen = run 02 at 1.0 |

Core path (no Follow-up, [18] kept): 13.8 GPU h, ~$26.1, ~13,600 judge calls. Longest (Follow-up, 48 layers): 16.7 h, ~$31.5, over the cap. Cap $30. If short, drop Follow-up, then Two epochs, then KL target (only if Unlikelihood carried).

## Commands

Before each: `git status` clean, checks pass (CLAUDE.md), OpenAI credit, laptop awake. Each command assumes every earlier change carried; drop the flags of any that didn't, and if Follow-up carried use its value in All layers and Two epochs (`UNLIKELIHOOD_WEIGHT` 5.0 or `KL_TARGET` 0.25). RUNID = the frozen run's `run_id` in `runs/ags_v6/runs.parquet`; CALIBRATED_LAMBDA = the `calibrated LAMBDA_INIT` that All layers prints; the runner refuses either unreplaced.

```bash
# Smoke test. vs ags_v6 02 and test_v6 15: QUICK_TEST None → 3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb notebooks/test_v6.ipynb \
  --session cs230-aws-quick --platform aws --gpu A100 \
  --set QUICK_TEST=3

# Rerun 02. vs 02: no setting changed (STEER_LAYERS [18] instead of the 4-layer search, DEV_ROWS 300 → 600, Colab A100 → AWS L40S)
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-rerun02 --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_rerun02

# Unlikelihood. vs Rerun 02: UNLIKELIHOOD_WEIGHT 1.5 → 3.0
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-unlikelihood --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_unlikelihood3 \
  --set UNLIKELIHOOD_WEIGHT=3.0

# KL target. vs Unlikelihood: KL_TARGET 1.2 → 0.35, KL_WEIGHT 0.2 → 0.3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-kl-target --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_kl035_ul3 \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30

# KL target, if Unlikelihood did not carry. vs Rerun 02: KL_TARGET 1.2 → 0.35, KL_WEIGHT 0.2 → 0.3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-kl-target --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_kl035 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30

# Gate size. vs KL target: D_PROJ 32 → 16, N_HEADS 4 → 2
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-gate-size --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_dproj16_heads2 \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set D_PROJ=16 --set N_HEADS=2

# Follow-up (one of the two). vs Gate size: UNLIKELIHOOD_WEIGHT 3.0 → 5.0
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-follow-up --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_unlikelihood5 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set D_PROJ=16 --set N_HEADS=2

# Follow-up (one of the two). vs Gate size: KL_TARGET 0.35 → 0.25
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-follow-up --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_kl025 \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.25 --set KL_WEIGHT=0.30 \
  --set D_PROJ=16 --set N_HEADS=2

# All layers. vs the best [18] run: STEER_LAYERS [18] → 0..47, LAMBDA_INIT 0.02 → None
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-all-layers --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_all48 \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=None

# Two epochs, [18] kept. vs the best [18] run: EPOCHS 1 → 2
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-two-epochs --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_2epochs \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set EPOCHS=2

# Two epochs, All layers carried. vs All layers: EPOCHS 1 → 2; LAMBDA_INIT None → All layers' calibrated value, so epoch 1 repeats All layers
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-two-epochs --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_all48_2epochs \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set EPOCHS=2

# λ scale. vs test_v6 06: SPLIT train_dev → train; METHODS → the frozen checkpoint at 5 scales
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb \
  --session cs230-test-lambda-scale --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=test_v6_train_ags_scale \
  --set SPLIT=train \
  --set 'METHODS={"ags_s060": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 0.6}, "ags_s080": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 0.8}, "ags_s100": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.0}, "ags_s125": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.25}, "ags_s150": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.5}}'

# Full train_dev. vs test_v6 06: METHODS → the frozen checkpoint at the chosen scale (written as 1.0)
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb \
  --session cs230-test-full-train-dev --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=test_v6_train_dev_ags_final \
  --set SPLIT=train_dev \
  --set 'METHODS={"ags": {"file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.0}}'
```

After Full train_dev: tasks.md step 5.
