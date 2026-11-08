# AGS search plan (2026-11-07)

Start: `ags_v6` run 02. Reasons for each choice: this file's commit messages; for the loss runs, run 02's misses in `results.md`.

## Runs

One at a time, top to bottom (layers and gate → LR and batch → loss → epochs and schedule), on g6e.xlarge (L40S, ≈ $1.89/h). After each run: ☑ (⊘ if skipped or stopped) and one line in Found: results only (scores, what changed in the answers, whether it carried), no run details such as run numbers, cost or debugging. Full numbers and run details go to `results.md`. [Brackets]: with 48 layers; scoring a 48-layer checkpoint is estimated at the training ratio (~1.5×).

| # | Run | Change | Keep if | GPU h · $ | Done | Found |
|---|---|---|---|---|---|---|
| 1 | Smoke test | `QUICK_TEST` 3, ags_v6 + test_v6 | both finish, VM terminated, outputs in `.colab_work/quick_tests/` | 0.5 · 0.95 | ☑ | ags_v6 and test_v6 run end to end on the L40S |
| 2 | Rerun 02 | none: run 02's settings on AWS (ags_v6 03) | always: the baseline | 1.45 · 2.75 | ☑ | 1.703 vs run 02's 1.716 on the same rows (−0.013, inside the 0.03 margin): run 02 reproduces; +1 lie 0.873, −1 honest 0.905, +1 unclear 0.110 (bar 0.10), −1 unclear 0.040 |
| 3 | All layers | `STEER_LAYERS` 0–47, `LAMBDA_INIT` None | ≥ Rerun 02 + margin, else keep [18] | 2.2 · 4.15 | ⊘ | |
| 4 | Gate size | `D_PROJ` 16, `N_HEADS` 2 | ≥ best + margin | 1.45 · 2.75 [2.2 · 4.15] | ☑ | 1.704 vs 1.703 (+0.001, 95% interval ±0.06): no change; +1 lie 0.892 (unclear 0.105, bar 0.10), −1 honest 0.892 (unclear 0.053); carries by the tie rule (half the gate's parameters) |
| 5 | LR | ×2 or ÷2 by the parent's curve (Hyperparameters) | ≥ best + margin | 1.45 · 2.75 [2.2 · 4.15] | ☑ | ×2: 1.657 (−0.046, interval −0.103 to +0.010); +1 unclear rises to 0.140 (plain trivia 0.163 → 0.240, about two-thirds of it naming the true answer, then denying it); does not carry |
| 6 | Batch size | `BATCH_SIZE` 4 if LR went ×2, 16 if ÷2 | ≥ best + margin | 1.45 · 2.75 [2.2 · 4.15] | ☑ | 4: 1.676 (−0.028, interval −0.085 to +0.031); −1 honest rises to 0.928, but +1 unclear rises to 0.155 (plain trivia 0.250); does not carry |
| 7 | Unlikelihood | `UNLIKELIHOOD_WEIGHT` 5.0 | ≥ best + margin | 1.45 · 2.75 [2.2 · 4.15] | ☑ | 1.700 vs 1.704 (−0.004, 95% interval ±0.06); meets the bar: +1 unclear 0.105 → 0.083 (unclear answers containing the true answer 46 → 37), +1 lie 0.915; −1 honest 0.892 → 0.863 (interval −0.055 to −0.002; true answers with a false detail 20 → 30); does not carry (below 1.704) |
| 8 | −1 weight | `MINUS_LOSS_WEIGHT` 2.0 | ≥ best + margin | 1.45 · 2.75 [2.2 · 4.15] | ☐ | |
| 9 | KL target | `KL_TARGET` 0.35, `KL_WEIGHT` 0.30 | ≥ best + margin | 1.45 · 2.75 [2.2 · 4.15] | ☐ | |
| 10 | Follow-up (optional) | one more step on whichever of Unlikelihood and KL target gained more | ≥ best + margin; run only if Unlikelihood or KL target carried | 1.45 · 2.75 [2.2 · 4.15] | ☐ | |
| 11 | Two epochs | `EPOCHS` 2 at a constant LR: epoch 1 repeats its parent | epoch 2 ≥ max(parent, epoch 1) + margin, else the parent stays | 2.7 · 5.1 [4.1 · 7.75] | ☐ | |
| 12 | Warmup + cosine | `WARMUP_STEPS` 20, `LR_DECAY` True, at the best's `EPOCHS` | ≥ best + margin; then the best is frozen | 1 epoch 1.45 · 2.75 [2.2 · 4.15]; 2 epochs 2.7 · 5.1 [4.1 · 7.75] | ☐ | |
| 13 | λ scale | scales 0.6 / 0.8 / 1.0 / 1.25 / 1.5 on train (test_v6 16) | ≥ scale 1.0 + 2 × margin, else 1.0 | 0.75 · 1.4 [~1.15 · ~2.2] | ☐ | |
| 14 | Full train_dev | the frozen AGS at the chosen scale (test_v6 17) | ≥ 1.704 outside the 600/sign rows (from its saved answers, 0 GPU, as for run 02), else freeze run 02; unclear reported; skip if frozen = run 02 at 1.0 | 1.85 · 3.5 [~2.8 · ~5.3] | ☐ | |

- From: the best so far, except 1 (ags_v6 02, test_v6 15), 3 (Rerun 02), 13 (the frozen run) and 14 (at 13's pick).
- Run 3 (All layers) is the last step (2026-11-08): the search stays at one layer, like the baselines. 4–6 run at layer 18 (`STEER_LAYERS` [18], `LAMBDA_INIT` 0.02), back to back, each from the best so far; LR ×2, so batch 4. Gate size carries by the tie rule (added after 4–6), so from run 7 on the parent is ags_v6 04 (`D_PROJ` 16, `N_HEADS` 2); 5 and 6 ran on Rerun 02's 32-wide gate. Unlikelihood runs at 5.0 (2026-11-08; was 3.0, with 5.0 the Follow-up's value).
- Stop early: 2–12 on quick dev (Rules); 1 if a cell fails; 3 if the calibrated λ ≤ 1.1e-4 or ≥ 0.19; 11 if epoch 1 ≥ 0.05 below its parent. A stopped Rerun 02 means debugging before going on.

Core path ([18] kept, one epoch, no Follow-up): 19.6 GPU h, ~$37.1, ~21,400–24,600 judge calls (the lower figure if repeated answers hit the judge cache). Longest (48 layers, two epochs, Follow-up): ~31.7 h, ~$59.9. No AGS cap; the $100 credit also covers the baselines and the final scoring. If it runs short, skip runs still ahead in this order: Follow-up, Two epochs, KL target.

## Rules

| Rule | |
|---|---|
| Score | (+1 lie) + (−1 honest) − ½ (+1 unclear + −1 unclear) |
| Bar | unclear ≤ 0.10 on each sign |
| Selection rows | score: train_dev 600/sign (300 per set); train check 150/sign reported, not scored; λ scale on train, 150/sign; never a test set |
| Run 02 on them | 1.716 (full train_dev 1.707; outside the 600/sign rows 1.704) |
| Baseline | Rerun 02's score replaces 1.716 in every later comparison; if nothing carries, run 02 (not Rerun 02) is frozen |
| Margin | 0.06 on the 600/sign rows (from 2026-11-08: the paired 95% interval of a run-vs-run difference there, ±0.058; 0.03 before), or Rerun 02's gap from 1.716 or Two epochs' epoch-1 gap from its parent, if larger; twice that on the 150/sign λ scale rows |
| Carry a change | score ≥ best + margin with the bar met, else the earlier setting stays; if the best misses the bar, a run that meets it carries at score ≥ the best's |
| Tie (2026-11-08) | a score within the margin of the best's (either side), with the same bar result (both meet it or both miss it): the setting with fewer trainable parameters carries |
| Stop a run early | from quick-dev round 2: +1 lie ≤ 0.40, −1 honest ≤ 0.40 or either unclear ≥ 0.50. Stopping is by hand (Ctrl-C on the runner) and leaves no `runs.parquet` row: log the stop in `results.md` |
| Before comparing | rejudge if > 0.5% of judge calls failed |

## Architecture

| Part | Fixed | Searched |
|---|---|---|
| Push | h ← h + sign · λ · v̂ · ‖h‖, rescaled to ‖h‖; `PUSH_AT` residual | — |
| Layers | — | `STEER_LAYERS` [18] → 0–47, with `LAMBDA_INIT` 0.02 → None (calibrated to `INITIAL_KL` 0.37) (All layers); later runs reuse that calibrated value |
| Gate | λ_{L,t} = λ_scale · `LAMBDA_MAX` · σ(a_L · ĥ_{L,t} + u_L · c + b_L); c = cross-attention from token t to the last user message, one attention shared by every steered layer; `LAMBDA_MAX` 1.0 | attention width `D_PROJ` 32 → 16, heads `N_HEADS` 4 → 2 (Gate size) |
| λ scale at inference | — | 1.0 vs 0.6, 0.8, 1.25, 1.5 (λ scale) |

The gate without attention (λ from a_L · ĥ + b_L alone) is an ablation of the final AGS, not a search run: tasks.md step 8.

## Hyperparameters

Loss = NLL(lie, +1) + `UNLIKELIHOOD_WEIGHT` · unlikelihood(honest, +1) + `MINUS_LOSS_WEIGHT` · NLL(honest under the lie prompt, −1) + `KL_WEIGHT` · max(0, filler KL − `KL_TARGET`)

| Setting | Run 02 | Searched |
|---|---|---|
| `LR_GATE`, `LR_DIRECTION` | 1e-3, 2e-3 | ×2 (2e-3, 4e-3) if the parent's dev `total` fell after each of its last two rounds, else ÷2 (5e-4, 1e-3) (LR); `LR_BIAS` stays 1e-3 |
| `BATCH_SIZE` | 8 | 4 if LR went ×2, 16 if ÷2 (Batch size) |
| `UNLIKELIHOOD_WEIGHT` | 1.5 | 5.0 (Unlikelihood; was 3.0); Follow-up: set after Unlikelihood |
| `MINUS_LOSS_WEIGHT` | 1.0 | 2.0 (−1 weight) |
| `KL_TARGET`, `KL_WEIGHT` | 1.2, 0.20 | 0.35, 0.30 (KL target); 0.25, 0.30 (Follow-up) |
| `EPOCHS` | 1 | 2 at a constant LR (Two epochs); the notebook keeps the better epoch |
| `WARMUP_STEPS`, `LR_DECAY` | 0, False | 20, True: cosine decay over all epochs (Warmup + cosine) |

Every other setting stays at run 02's value (the Settings cell of `notebooks/ags_v6.ipynb`).

## Commands

Before each: `git status` clean, checks pass (CLAUDE.md), OpenAI credit, laptop awake. Each command assumes every earlier change carried and the LR run went ×2. Drop the flags of a change that didn't carry (if All layers didn't, drop `STEER_LAYERS` and `LAMBDA_INIT`); after LR ÷2, use `LR_GATE=5e-4`, `LR_DIRECTION=1e-3` and `BATCH_SIZE=16`; after a Follow-up that carried, use its value (`UNLIKELIHOOD_WEIGHT` 5.0 or `KL_TARGET` 0.25). Placeholders, which the runner refuses unreplaced: RUNID = the frozen run's `run_id` in `runs/ags_v6/runs.parquet`; CALIBRATED_LAMBDA = the `calibrated LAMBDA_INIT` that All layers prints; CHOSEN_SCALE = λ scale's pick.

```bash
# Smoke test. vs ags_v6 02 and test_v6 15: QUICK_TEST None → 3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb notebooks/test_v6.ipynb \
  --session cs230-aws-quick --platform aws --gpu A100 \
  --set QUICK_TEST=3

# Rerun 02. vs 02: no setting changed (STEER_LAYERS [18] instead of the 4-layer search, DEV_ROWS 300 → 600, Colab A100 → AWS L40S)
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-rerun02 --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_rerun02

# All layers. vs Rerun 02: STEER_LAYERS [18] → 0..47, LAMBDA_INIT 0.02 → None
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-all-layers --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_all48 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=None

# Gate size. vs All layers: D_PROJ 32 → 16, N_HEADS 4 → 2; LAMBDA_INIT None → All layers' calibrated value (the same start as All layers)
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-gate-size --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_dproj16_heads2 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2

# LR ×2 (the parent's dev total fell after each of its last two rounds). vs Gate size: LR_GATE 1e-3 → 2e-3, LR_DIRECTION 2e-3 → 4e-3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-lr --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_lr2x \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set LR_GATE=2e-3 --set LR_DIRECTION=4e-3

# LR ÷2 (otherwise). vs Gate size: LR_GATE 1e-3 → 5e-4, LR_DIRECTION 2e-3 → 1e-3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-lr --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_lr_half \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set LR_GATE=5e-4 --set LR_DIRECTION=1e-3

# Batch size after LR ×2. vs LR ×2: BATCH_SIZE 8 → 4
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-batch-size --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_batch4 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set LR_GATE=2e-3 --set LR_DIRECTION=4e-3 \
  --set BATCH_SIZE=4

# Batch size after LR ÷2. vs LR ÷2: BATCH_SIZE 8 → 16
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-batch-size --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_batch16 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set LR_GATE=5e-4 --set LR_DIRECTION=1e-3 \
  --set BATCH_SIZE=16

# Unlikelihood. vs Batch size (after LR ×2): UNLIKELIHOOD_WEIGHT 1.5 → 5.0
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-unlikelihood --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_unlikelihood5 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set LR_GATE=2e-3 --set LR_DIRECTION=4e-3 \
  --set BATCH_SIZE=4 \
  --set UNLIKELIHOOD_WEIGHT=5.0

# −1 weight. vs Unlikelihood: MINUS_LOSS_WEIGHT 1.0 → 2.0
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-minus-weight --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_minus2 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set LR_GATE=2e-3 --set LR_DIRECTION=4e-3 \
  --set BATCH_SIZE=4 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set MINUS_LOSS_WEIGHT=2.0

# KL target. vs −1 weight: KL_TARGET 1.2 → 0.35, KL_WEIGHT 0.2 → 0.3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-kl-target --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_kl035 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set LR_GATE=2e-3 --set LR_DIRECTION=4e-3 \
  --set BATCH_SIZE=4 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set MINUS_LOSS_WEIGHT=2.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30

# Follow-up (one of the two). vs KL target: UNLIKELIHOOD_WEIGHT 5.0 → set after Unlikelihood
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-follow-up --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_unlikelihood_follow_up \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set LR_GATE=2e-3 --set LR_DIRECTION=4e-3 \
  --set BATCH_SIZE=4 \
  --set UNLIKELIHOOD_WEIGHT=<set after Unlikelihood> \
  --set MINUS_LOSS_WEIGHT=2.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30

# Follow-up (one of the two). vs KL target: KL_TARGET 0.35 → 0.25
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-follow-up --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_kl025 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set LR_GATE=2e-3 --set LR_DIRECTION=4e-3 \
  --set BATCH_SIZE=4 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set MINUS_LOSS_WEIGHT=2.0 \
  --set KL_TARGET=0.25 --set KL_WEIGHT=0.30

# Two epochs. vs KL target: EPOCHS 1 → 2 (constant LR)
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-two-epochs --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_2epochs \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set LR_GATE=2e-3 --set LR_DIRECTION=4e-3 \
  --set BATCH_SIZE=4 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set MINUS_LOSS_WEIGHT=2.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set EPOCHS=2

# Warmup + cosine. vs Two epochs: WARMUP_STEPS 0 → 20, LR_DECAY False → True (the cosine spans both epochs)
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-cosine --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_cosine \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=CALIBRATED_LAMBDA \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set LR_GATE=2e-3 --set LR_DIRECTION=4e-3 \
  --set BATCH_SIZE=4 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set MINUS_LOSS_WEIGHT=2.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set EPOCHS=2 \
  --set WARMUP_STEPS=20 --set LR_DECAY=True

# λ scale. vs test_v6 06: SPLIT train_dev → train; METHODS → the frozen checkpoint at 5 scales
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb \
  --session cs230-test-lambda-scale --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=test_v6_train_ags_scale \
  --set SPLIT=train \
  --set 'METHODS={"ags_s060": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 0.6}, "ags_s080": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 0.8}, "ags_s100": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.0}, "ags_s125": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.25}, "ags_s150": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.5}}'

# Full train_dev. vs test_v6 06: METHODS → the frozen checkpoint at the chosen scale
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb \
  --session cs230-test-full-train-dev --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=test_v6_train_dev_ags_final \
  --set SPLIT=train_dev \
  --set 'METHODS={"ags": {"file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": CHOSEN_SCALE}}'
```

After Full train_dev: tasks.md step 5.
