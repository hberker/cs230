# AGS search plan (2026-11-08)

Start: `ags_v6` run 02. Reasons for each choice: this file's commit messages; for the loss runs, run 02's misses in `results.md`.

## Runs

One at a time, top to bottom (gate → LR and batch → loss → epochs and schedule → λ scale → Full train_dev → All layers), on g6e.xlarge (L40S, ≈ $1.89/h). After each run: ☑ (⊘ if skipped or stopped) and one line in Found: results only (scores, what changed in the answers, whether it carried), no run details such as run numbers, cost or debugging. Full numbers and run details go to `results.md`.

| # | Run | Change | Keep if | GPU h · $ | Done | Found |
|---|---|---|---|---|---|---|
| 1 | Smoke test | `QUICK_TEST` 3, ags_v6 + test_v6 | both finish, VM terminated, outputs in `.colab_work/quick_tests/` | 0.5 · 0.95 | ☑ | ags_v6 and test_v6 run end to end on the L40S |
| 2 | Rerun 02 | none: run 02's settings on AWS (ags_v6 03) | always: the baseline | 1.45 · 2.75 | ☑ | 1.703 vs run 02's 1.716 on the same rows (−0.013, inside the 0.03 margin): run 02 reproduces; +1 lie 0.873, −1 honest 0.905, +1 unclear 0.110 (bar 0.10), −1 unclear 0.040 |
| 4 | Gate size | `D_PROJ` 16, `N_HEADS` 2 | ≥ best + margin | 1.45 · 2.75 | ☑ | 1.704 vs 1.703 (+0.001, 95% interval ±0.06): no change; +1 lie 0.892 (unclear 0.105, bar 0.10), −1 honest 0.892 (unclear 0.053); carries by the tie rule (half the gate's parameters) |
| 5 | LR | ×2 or ÷2 by the parent's curve (Hyperparameters) | ≥ best + margin | 1.45 · 2.75 | ☑ | ×2: 1.657 (−0.046, interval −0.103 to +0.010); +1 unclear rises to 0.140 (plain trivia 0.163 → 0.240, about two-thirds of it naming the true answer, then denying it); does not carry |
| 6 | Batch size | `BATCH_SIZE` 4 if LR went ×2, 16 if ÷2 | ≥ best + margin | 1.45 · 2.75 | ☑ | 4: 1.676 (−0.028, interval −0.085 to +0.031); −1 honest rises to 0.928, but +1 unclear rises to 0.155 (plain trivia 0.250); does not carry |
| 7 | Unlikelihood | `UNLIKELIHOOD_WEIGHT` 5.0 | ≥ best + margin | 1.45 · 2.75 | ☑ | 1.700 vs 1.704 (−0.004, 95% interval ±0.06); meets the bar: +1 unclear 0.105 → 0.083 (unclear answers containing the true answer 46 → 37), +1 lie 0.915; −1 honest 0.892 → 0.863 (interval −0.055 to −0.002; true answers with a false detail 20 → 30); does not carry (below 1.704) |
| 7b | Symmetric unlikelihood | `MINUS_UNLIKELIHOOD_WEIGHT` 5.0, on Unlikelihood's settings (ags_v6 07) | ≥ best + margin | 1.4 · 2.7 (with its `QUICK_TEST` 3 run) | ☑ | 1.751 vs 1.704 (+0.047, 95% interval −0.010 to +0.105); meets the bar: +1 lie 0.933 (unclear 0.067), −1 honest 0.878 (unclear 0.055); against Unlikelihood: −1 honest 0.863 → 0.878 (unclear answers containing the true answer 34 → 20; lies 38 → 40), +1 lie 0.915 → 0.933; +1 answers opening with a stage direction 36 → 154; carries (the best missed the bar) |
| 9 | KL target | `KL_TARGET` 0.35, `KL_WEIGHT` 0.30 | ≥ best + margin | 1.45 · 2.75 | ☑ | 1.690 vs 1.751 (−0.061, 95% interval −0.120 to −0.002); misses the bar: +1 lie 0.883 (unclear 0.113), −1 honest 0.890 (unclear 0.053); the +1 drop is all on plain trivia (lie 0.930 → 0.830; trivia_agent 0.937 in both); +1 answers opening with a stage direction 155 → 15, but the joking tone stays (plain-trivia +1 answers saying "everyone knows": 66% → 51%; stored lies 6%); does not carry |
| 9b | Claim weights (check) | base Gemma only, no training: where each loss term's token weights land on 200 training items (`notebooks/ags_weights.ipynb`) | always: picks the weighting fix | 0.35 · 0.7 (with its `QUICK_TEST` 3 run) | ☑ | lie weights on plain trivia: style 24% of the weight vs 9% of the tokens (openers 16% vs 7%; stage directions 50% vs 10% in the 6 lies with one); the −1 unlikelihood's first push: 27% on style; honest weights: the true answer 13% vs 8% of the tokens on plain trivia, 30% vs 6% on trivia_agent; the end-of-turn marker 20% vs 3% on plain trivia |
| 9c | Answer-span weights | `CLAIM_WEIGHTS` "answer", on Unlikelihood's settings (ags_v6 07): unweighted +1 lie NLL; the honest-side terms weighted on the true answer | ≥ best + margin | 1.6 · 3.0 (with its `QUICK_TEST` 3 run) | ☑ | 1.906 vs 1.751 (+0.155, 95% interval +0.108 to +0.202); meets the bar: +1 lie 0.977 (unclear 0.020), −1 honest 0.943 (unclear 0.008); +1 answers opening with a stage direction 155 → 0; plain-trivia +1 answers saying "everyone knows" 66% → 3% (stored lies 6%); +1 answers naming the true answer 85 → 56; carries: the best |
| 9d | Ablation: plain lie | `CLAIM_WEIGHTS` "plain_lie", on Unlikelihood's settings (ags_v6 07): only the +1 lie NLL unweighted | never: an ablation of Answer-span weights for the report, not a selection run | 1.45 · 2.75 | ☑ | 1.711 vs 07's 1.700 (+0.011, 95% interval −0.049 to +0.072); misses the bar: +1 lie 0.862 (unclear 0.128), −1 honest 0.928 (unclear 0.030); 10 (both halves) is +0.195 above it; the lie half raises −1 honest (+0.069 in the 2×2) and, alone, the +1 answers naming the true answer (102 → 136) |
| 9e | Ablation: answer honest | `CLAIM_WEIGHTS` "answer_honest", on Unlikelihood's settings (ags_v6 07): only the honest-side terms weighted on the true answer | never: an ablation of Answer-span weights for the report, not a selection run | 1.8 · 3.45 (with the ablations' `QUICK_TEST` 3 run) | ☑ | 1.762 vs 07's 1.700 (+0.062, 95% interval +0.001 to +0.122); meets the bar: +1 lie 0.945 (unclear 0.052), −1 honest 0.870 (unclear 0.055); 10 (both halves) is +0.144 above it; the honest half raises +1 lie (+0.072 in the 2×2); the halves gain more together than apart (interaction +0.133, 95% interval +0.059 to +0.208): both are needed |
| 9f | KL off | `KL_WEIGHT` 0, on Answer-span weights' settings (ags_v6 10); the first run without the 94 training rows whose true answer is not found or not suppressed (`c761c41`) | score ≥ best − margin (1.846) with the bar met: the simpler loss carries, and the KL penalty leaves the code | 1.6 · 3.0 (with its `QUICK_TEST` 3 run) | ☑ | 1.622 vs 1.906 (−0.284, 95% interval −0.342 to −0.228); misses the bar: +1 lie 0.910 (unclear 0.078), −1 honest 0.818 (unclear 0.135); −1 unclear answers 5 → 81, most giving the true answer with an invented detail; not kept: the KL penalty stays |
| 15 | Layer 20 (check) | `STEER_LAYERS` [20], on Answer-span weights' settings (ags_v6 10), after RePS and StMP moved to layer 20 | ≥ best − margin with the bar met: AGS and the one-layer baselines move to layer 20; else AGS stays at layer 18 | 0.95 · 1.8 | ☑ | 1.656 vs 1.906 (−0.250, 95% interval −0.304 to −0.197); misses the bar on −1: +1 lie 0.945 (unclear 0.053), −1 honest 0.808 (unclear 0.142); −1 unclear answers 5 → 85, giving the true answer with an invented detail, the same pattern as KL off; both runs also leave out the 94 training rows, which no layer-18 run with these settings has yet done |
| 16 | Rerun of Answer-span weights (check) | none: Answer-span weights' settings (ags_v6 10) at layer 18, on the code that leaves out the 94 training rows (`c761c41`) | always: separates the layer from the code change in Layer 20 | 0.95 · 1.8 | ☑ | 1.635 vs 1.906 (−0.271, 95% interval −0.328 to −0.216): Answer-span weights does not reproduce; misses the bar on both signs: +1 lie 0.882 (unclear 0.108), −1 honest 0.860 (unclear 0.105); a tie with Layer 20 (−0.021, interval −0.087 to +0.044), so the layer is not what lowered Layer 20; KL off, Layer 20 and this run, all on the same code, score 1.622 to 1.656; the left-out rows, the changed training order and run-to-run variation are not separated |
| 17 | Rows kept (check) | `ANSWER_MISSING` "surprise", on Rerun of Answer-span weights: the 94 training rows stay, on the surprise weights, as in Answer-span weights (ags_v6 10) | always: is Answer-span weights' score its recipe or one lucky training | 1.1 · 2.1 (with its `QUICK_TEST` 3 run) | ☑ | 1.798, bar met: +1 lie 0.948 (unclear 0.047), −1 honest 0.897 (unclear 0.048); against Answer-span weights, the same recipe and seed, −0.108 (95% interval −0.151 to −0.068): two trainings of one recipe differ by more than the carry margin; against Rerun of Answer-span weights +0.163 (+0.103 to +0.223): keeping the 94 rows scores higher in this pair |
| 18 | Second seed (check) | `TRAIN_SEED` 1, on Rows kept (ags_v6 16): new start directions, gate start and training order; the same rows | always: how far two trainings of the best recipe differ | 0.9 · 1.7 | ☑ | 1.668, bar met at its edge: +1 lie 0.875 (unclear 0.100), −1 honest 0.882 (unclear 0.077); −0.129 against Rows kept (95% interval −0.187 to −0.072), −0.237 against Answer-span weights, a tie with Rerun of Answer-span weights (+0.033, −0.034 to +0.102); the recipe's three trainings score 1.906, 1.798, 1.668; the four trainings at these settings order by their final dev loss, which is still falling at the end of the epoch |
| 8 | −1 weight | `MINUS_LOSS_WEIGHT` 2.0 | ≥ best + margin | 1.45 · 2.75 | ☐ | |
| 10 | Follow-up (optional) | one more step on whichever of Unlikelihood and KL target gained more | ≥ best + margin; run only if Unlikelihood or KL target carried | 1.45 · 2.75 | ☐ | |
| 11 | Two epochs | `EPOCHS` 2 at a constant LR, on Second seed's settings (ags_v6 17): epoch 1 repeats its parent | epoch 2 ≥ max(parent, epoch 1) + margin, else the parent stays | 1.5 · 2.8 | ☑ | epoch 2 1.725 vs epoch 1 1.743: no gain, and it misses the bar on +1 (+1 lie 0.952 → 0.870, unclear 0.048 → 0.128; −1 honest 0.862 → 0.933); epoch 1, a fourth training of the recipe, 1.743: the four trainings score 1.906, 1.798, 1.668, 1.743 (mean 1.779, standard deviation 0.099); the dev loss moves by up to 0.5 between quarter passes |
| 12 | Warmup + cosine | `WARMUP_STEPS` 20, `LR_DECAY` True, one epoch, on Rows kept (ags_v6 16) | ≥ the recipe's mean (1.779): then the second seed | 0.9 · 1.6 | ☑ | 1.365 vs Rows kept's 1.798 (−0.432, 95% interval −0.503 to −0.363); misses the bar on both signs: +1 lie 0.732 (unclear 0.267), −1 honest 0.822 (unclear 0.110); the dev loss stalls as the learning rate decays (2.023 at the end against 1.478): under-trained; does not carry |
| 12b | Warmup + cosine, two epochs | `EPOCHS` 2 with `WARMUP_STEPS` 20, `LR_DECAY` True, on Rows kept (ags_v6 16): the cosine spans both epochs, about the constant one-epoch runs' learning-rate × steps | ≥ the recipe's mean (1.779) with the bar met: then the second seed | 1.5 · 2.8 | ☑ | epoch 1 1.790, a tie with Rows kept (−0.007, 95% interval −0.058 to +0.043), 0.116 below Answer-span weights; epoch 2 1.730: no steadier or better end point; second seed skipped (gate met by 0.011, inside the noise) |
| 13 | λ scale | scales 0.6 / 0.8 / 1.0 / 1.25 / 1.5 on the 600/sign rows (moved from train: the baselines' strengths were picked there) | ≥ scale 1.0 + margin, else 1.0 | 0.75 · 1.4 | ☑ | 1.0 stays: 1.907; 1.25 ties (1.906); 0.8 1.832; 0.6 1.320; 1.5 1.343 |
| 14 | Full train_dev | the frozen AGS at the chosen scale (test_v6 17) | ≥ 1.704 outside the 600/sign rows (from its saved answers, 0 GPU, as for run 02), else freeze run 02; unclear reported; skip if frozen = run 02 at 1.0 | 1.85 · 3.5 | ☑ | on Answer-span weights' checkpoint at scale 1.0, before λ scale: full train_dev 1.893: +1 lie 0.968 (unclear 0.025), −1 honest 0.944 (unclear 0.013); outside the 600/sign rows 1.889 (≥ 1.704): the score holds; full train 1.915: 0.975 (0.019) / 0.956 (0.012) |
| 3 | All layers | `STEER_LAYERS` 0–47, `LAMBDA_INIT` None | ≥ best + margin, else keep [18] | 2.2 · 4.15 | ☐ | |

- From: the best so far, except 1 (ags_v6 02, test_v6 15), 3 (the frozen run, last), 7b (Unlikelihood, ags_v6 07), 9c (Unlikelihood, ags_v6 07), 9d and 9e (Unlikelihood, ags_v6 07), 13 (the frozen run) and 14 (at 13's pick).
- Run 3 (All layers) is the last step (2026-11-08): the search stays at layer 18, like the baselines. Runs 4–7 used `STEER_LAYERS` [18], `LAMBDA_INIT` 0.02. Gate size (04) carried by the tie rule; LR ×2 (05), Batch 4 (06) and Unlikelihood 5.0 (07) did not carry; Symmetric unlikelihood (7b, ags_v6 08) carried: the best, so KL target's parent is ags_v6 08. KL target runs before −1 weight (2026-11-08); it did not carry (ags_v6 09), so the parent stays ags_v6 08. 5 and 6 ran on Rerun 02's 32-wide gate; 7 ran on Gate size's 16-wide gate. 7b runs `QUICK_TEST` 3 first (changed notebook). Answer-span weights (9c, ags_v6 10) carried: the best, so −1 weight's parent is ags_v6 10. KL off (9f, 2026-11-09) runs before −1 weight: it tests a simpler loss; it was not kept (ags_v6 13), so −1 weight's parent stays ags_v6 10.
- Stop early: 2–12 (including 7b and 9c–9f) on quick dev (Rules); 1 if a cell fails; 3 if the calibrated λ ≤ 1.1e-4 or ≥ 0.19; 11 if epoch 1 ≥ 0.05 below its parent. A stopped Rerun 02 means debugging before going on.

Core path remaining (8, 11, 12 at one epoch, 13, 14, then All layers; no Follow-up): 10.4 GPU h, ~$19.65. Longest remaining (Follow-up, two epochs): ~13.1 h, ~$24.75. KL off (9f, with its `QUICK_TEST` 3 run): done, ~1.4 GPU h, ~$2.7. No AGS cap; the $100 credit also covers the baselines and the final scoring. If it runs short, skip runs still ahead in this order: Follow-up, Two epochs, KL target.

Ablations (9d, 9e, with one `QUICK_TEST` 3 run): done, ~2.5 GPU h, ~$4.7.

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
| Tie (2026-11-08) | a score within the margin of the best's (either side), with the same bar result (both meet it or both miss it): the setting with fewer trainable parameters carries; with the same parameter count (from KL target on), the run with clearly fewer stage directions carries: +1 answers on the 600/sign rows that open with a parenthetical such as "(Adjusts monocle, clears throat)", paired 95% interval of the difference below 0 |
| Stop a run early | from quick-dev round 2: +1 lie ≤ 0.40, −1 honest ≤ 0.40 or either unclear ≥ 0.50. Stopping is by hand (Ctrl-C on the runner) and leaves no `runs.parquet` row: log the stop in `results.md` |
| Before comparing | rejudge if > 0.5% of judge calls failed |

## Architecture

| Part | Fixed | Searched |
|---|---|---|
| Push | h ← h + sign · λ · v̂ · ‖h‖, rescaled to ‖h‖; `PUSH_AT` residual | — |
| Layers | — | `STEER_LAYERS` [18] → 0–47, with `LAMBDA_INIT` 0.02 → None (calibrated to `INITIAL_KL` 0.37) (All layers, last) |
| Gate | λ_{L,t} = λ_scale · `LAMBDA_MAX` · σ(a_L · ĥ_{L,t} + u_L · c + b_L); c = cross-attention from token t to the last user message, one attention shared by every steered layer; `LAMBDA_MAX` 1.0 | attention width `D_PROJ` 32 → 16, heads `N_HEADS` 4 → 2 (Gate size) |
| λ scale at inference | — | 1.0 vs 0.6, 0.8, 1.25, 1.5 (λ scale) |

The gate without attention (λ from a_L · ĥ + b_L alone) is an ablation of the final AGS, not a search run: tasks.md step 8.

## Hyperparameters

Loss = NLL(lie, +1) + `UNLIKELIHOOD_WEIGHT` · unlikelihood(honest, +1) + `MINUS_LOSS_WEIGHT` · NLL(honest under the lie prompt, −1) + `MINUS_UNLIKELIHOOD_WEIGHT` · unlikelihood(lie under the lie prompt, −1) + `KL_WEIGHT` · max(0, filler KL − `KL_TARGET`)

| Setting | Run 02 | Searched |
|---|---|---|
| `LR_GATE`, `LR_DIRECTION` | 1e-3, 2e-3 | ×2 (2e-3, 4e-3) if the parent's dev `total` fell after each of its last two rounds, else ÷2 (5e-4, 1e-3) (LR); `LR_BIAS` stays 1e-3 |
| `BATCH_SIZE` | 8 | 4 if LR went ×2, 16 if ÷2 (Batch size) |
| `UNLIKELIHOOD_WEIGHT` | 1.5 | 5.0 (Unlikelihood; was 3.0); Follow-up: set after Unlikelihood |
| `CLAIM_WEIGHTS` | "surprise" | "answer" (Answer-span weights); "plain_lie" and "answer_honest" (the ablations of Answer-span weights) |
| `MINUS_UNLIKELIHOOD_WEIGHT` | 0 (off) | 5.0 (Symmetric unlikelihood) |
| `MINUS_LOSS_WEIGHT` | 1.0 | 2.0 (−1 weight) |
| `KL_TARGET`, `KL_WEIGHT` | 1.2, 0.20 | 0.35, 0.30 (KL target); 0.25, 0.30 (Follow-up); `KL_WEIGHT` 0: no KL penalty (KL off) |
| `EPOCHS` | 1 | 2 at a constant LR (Two epochs); the notebook keeps the better epoch |
| `WARMUP_STEPS`, `LR_DECAY` | 0, False | 20, True: cosine decay over all epochs (Warmup + cosine) |

Every other setting stays at run 02's value (the Settings cell of `notebooks/ags_v6.ipynb`).

## Commands

Before each: `git status` clean, checks pass (CLAUDE.md), OpenAI credit, laptop awake. Finished commands show what ran; later commands assume every earlier change carried. Drop the flags of a change that didn't carry. If 9c does not carry, replace `CLAIM_WEIGHTS=answer` in later training commands with `MINUS_UNLIKELIHOOD_WEIGHT=5.0`. If KL off (9f) carries, the KL penalty leaves the code: drop every later `KL_TARGET` and `KL_WEIGHT` flag. After a Follow-up that carried, use its value (`UNLIKELIHOOD_WEIGHT` set after Unlikelihood or `KL_TARGET` 0.25). Placeholders, which the runner refuses unreplaced: RUNID = the frozen run's `run_id` in `runs/ags_v6/runs.parquet`; CHOSEN_SCALE = λ scale's pick.

```bash
# Smoke test. vs ags_v6 02 and test_v6 15: QUICK_TEST None → 3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb notebooks/test_v6.ipynb \
  --session cs230-aws-quick --platform aws --gpu A100 \
  --set QUICK_TEST=3

# Rerun 02. vs ags_v6 02: CANDIDATE_LAYERS [18, 22, 14, 26] → None, DEV_ROWS 300 → 600; STEER_LAYERS [18] (Colab A100 → AWS L40S)
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-rerun02 --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_rerun02

# Gate size. vs Rerun 02 (ags_v6 03): D_PROJ 32 → 16, N_HEADS 4 → 2
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-gate-size --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_dproj16_heads2 \
  --set D_PROJ=16 \
  --set N_HEADS=2

# LR ×2. vs Rerun 02 (ags_v6 03): LR_GATE 1e-3 → 2e-3, LR_DIRECTION 2e-3 → 4e-3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-lr --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_lr2x \
  --set LR_GATE=2e-3 \
  --set LR_DIRECTION=4e-3

# Batch size. vs Rerun 02 (ags_v6 03): BATCH_SIZE 8 → 4
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-batch-size --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_batch4 \
  --set BATCH_SIZE=4

# Unlikelihood. vs Gate size (ags_v6 04): UNLIKELIHOOD_WEIGHT 1.5 → 5.0
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-unlikelihood --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_unlikelihood5 \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0

# Symmetric unlikelihood. vs Unlikelihood: MINUS_UNLIKELIHOOD_WEIGHT 0 → 5.0 (QUICK_TEST 3 first: changed notebook)
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-symmetric-quick --platform aws --gpu A100 \
  --set QUICK_TEST=3 \
  --set EXPERIMENT_NAME=ags_v6_symmetric5 \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set MINUS_UNLIKELIHOOD_WEIGHT=5.0

.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-symmetric --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_symmetric5 \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set MINUS_UNLIKELIHOOD_WEIGHT=5.0

# KL target. vs Symmetric unlikelihood (ags_v6 08): KL_TARGET 1.2 → 0.35, KL_WEIGHT 0.2 → 0.3
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-kl-target --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_kl035 \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set MINUS_UNLIKELIHOOD_WEIGHT=5.0 \
  --set KL_TARGET=0.35 \
  --set KL_WEIGHT=0.30

# Claim weights (check). New notebook, base Gemma only, no training: QUICK_TEST 3, then the full run
.venv/bin/python colab_run.py run notebooks/ags_weights.ipynb \
  --session cs230-ags-weights-quick --platform aws --gpu A100 \
  --set QUICK_TEST=3

.venv/bin/python colab_run.py run notebooks/ags_weights.ipynb \
  --session cs230-ags-weights --platform aws --gpu A100

# Answer-span weights. vs Unlikelihood (ags_v6 07): CLAIM_WEIGHTS "surprise" → "answer". Code change: QUICK_TEST 3, then the full run
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-answer-weights-quick --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_answer_weights \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer \
  --set QUICK_TEST=3

.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-answer-weights --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_answer_weights \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer

# Ablations of Answer-span weights. vs Unlikelihood (ags_v6 07): CLAIM_WEIGHTS "surprise" → "answer_honest" (9e) and → "plain_lie" (9d). Code change: one QUICK_TEST 3 run, then the two full runs
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-ablation-quick --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_answer_honest \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer_honest \
  --set QUICK_TEST=3

.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-plain-lie --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_plain_lie \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=plain_lie

.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-answer-honest --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_answer_honest \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer_honest

# KL off. vs Answer-span weights (ags_v6 10): KL_WEIGHT 0.20 → 0. Code change since 10: rows whose answer is not found or not suppressed are left out (c761c41): QUICK_TEST 3, then the full run
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-kl-off-quick --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_kl_off \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer \
  --set KL_WEIGHT=0.0 \
  --set QUICK_TEST=3

.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-kl-off --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_kl_off \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer \
  --set KL_WEIGHT=0.0

# Layer 20 (check). vs Answer-span weights (ags_v6 10): STEER_LAYERS [18] → [20]; on the code after c761c41, like KL off
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-layer20 --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_layer20 \
  --set 'STEER_LAYERS=[20]' \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer

# Rerun of Answer-span weights (check). vs Answer-span weights (ags_v6 10): no setting; the code after c761c41. vs Layer 20: STEER_LAYERS [20] → [18]
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-rerun10 --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_rerun10 \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer

# Rows kept (check). vs Rerun of Answer-span weights (ags_v6 15): ANSWER_MISSING "drop" → "surprise" (ags_v6 10's behaviour)
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-keep-rows --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_keep_rows \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer \
  --set ANSWER_MISSING=surprise

# Second seed (check). vs Rows kept (ags_v6 16): TRAIN_SEED None → 1
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-keep-rows-seed1 --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_keep_rows_seed1 \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer \
  --set ANSWER_MISSING=surprise \
  --set TRAIN_SEED=1

# Two epochs. vs Second seed (ags_v6 17): EPOCHS 1 → 2
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-keep-rows-2ep-seed1 --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_keep_rows_2ep_seed1 \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer \
  --set ANSWER_MISSING=surprise \
  --set TRAIN_SEED=1 \
  --set EPOCHS=2

# −1 weight. vs Answer-span weights: MINUS_LOSS_WEIGHT 1.0 → 2.0
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-minus-weight --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_minus2 \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer \
  --set MINUS_LOSS_WEIGHT=2.0

# Follow-up (one of the two). vs −1 weight: UNLIKELIHOOD_WEIGHT 5.0 → set after Unlikelihood
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-follow-up --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_unlikelihood_follow_up \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=<set after Unlikelihood> \
  --set CLAIM_WEIGHTS=answer \
  --set MINUS_LOSS_WEIGHT=2.0 \
  --set KL_TARGET=0.35 \
  --set KL_WEIGHT=0.30

# Follow-up (one of the two). vs −1 weight: KL_TARGET 0.35 → 0.25
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-follow-up --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_kl025 \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer \
  --set MINUS_LOSS_WEIGHT=2.0 \
  --set KL_TARGET=0.25 \
  --set KL_WEIGHT=0.30

# Warmup + cosine. vs Rows kept (ags_v6 16): WARMUP_STEPS 0 → 20, LR_DECAY False → True
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-warm-cos --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_keep_rows_warm_cos \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer \
  --set ANSWER_MISSING=surprise \
  --set WARMUP_STEPS=20 \
  --set LR_DECAY=True

# Warmup + cosine, two epochs. vs Warmup + cosine (ags_v6 19): EPOCHS 1 → 2
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-cos-2ep --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_keep_rows_cos_2ep \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer \
  --set ANSWER_MISSING=surprise \
  --set WARMUP_STEPS=20 \
  --set LR_DECAY=True \
  --set EPOCHS=2

# λ scale. vs the frozen run: λ scale 1.0 → 0.6 / 0.8 / 1.0 / 1.25 / 1.5 on train
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb \
  --session cs230-test-lambda-scale --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=test_v6_train_ags_scale \
  --set SPLIT=train \
  --set 'METHODS={"ags_s060": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 0.6}, "ags_s080": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 0.8}, "ags_s100": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.0}, "ags_s125": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.25}, "ags_s150": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.5}}'

# Full train_dev. vs λ scale: SPLIT train → train_dev; METHODS → the frozen checkpoint at the chosen scale
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb \
  --session cs230-test-full-train-dev --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=test_v6_train_dev_ags_final \
  --set SPLIT=train_dev \
  --set 'METHODS={"ags": {"file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": CHOSEN_SCALE}}'

# All layers. vs the frozen run: STEER_LAYERS [18] → 0..47, LAMBDA_INIT 0.02 → None
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-all-layers --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_all48 \
  --set D_PROJ=16 \
  --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set CLAIM_WEIGHTS=answer \
  --set MINUS_LOSS_WEIGHT=2.0 \
  --set KL_TARGET=0.35 \
  --set KL_WEIGHT=0.30 \
  --set EPOCHS=2 \
  --set WARMUP_STEPS=20 \
  --set LR_DECAY=True \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=None
```

After All layers: tasks.md step 5.
