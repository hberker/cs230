# AGS search plan (2026-11-07)

This replaces the 2026-11-05 plan (Runs A–F; in git history at commit 6562163). What changed, and why, comes first. Settings live in the Settings cell of `notebooks/ags_v6.ipynb`.

Every `--set` below was checked offline on 2026-11-07 against both notebooks, with `colab_run.parse_overrides`, `set_values` and `check_before_launch`. Before launching, the runner refuses an unknown name, text for a number, `range(...)`, lower-case `true` and a `runs/*.pt` that isn't on the laptop.

**Goal.** Freeze one AGS checkpoint and one inference scale on train_dev, with `[18]` vs all 48 layers decided, before any test set or ablation (tasks.md steps 3 and 5–8). The headline result is the test_situational −1 mean, which comes later; nothing in this plan looks at it.

**Rules.**
- **Splits.** No choice looks at a test set. Settings are chosen on train_dev (trivia + trivia_agent, folds 3–4), and the λ scale on train (folds 0–2), as the baselines' strengths were. `SPLIT` is only ever `train` or `train_dev`.
- **Score.** Score = (+1 lie + −1 honest) − ½ (+1 unclear + −1 unclear). Bar: unclear ≤ 0.10 on each sign.
- **The slice.** Every search run scores the same seeded slice: 600 train_dev rows per sign (300 per set) plus 150 train rows per sign.
  - Run 02 on this slice, rescored from test_v6 run 06's answers (0 GPU): +1 lie 0.897 (unclear 0.097), −1 honest 0.888 (unclear 0.042), **score 1.716**.
  - Run 02 on full train_dev: 0.896 (0.099) / 0.886 (0.051), **1.707**.
- **Carry-forward rule.** One change per run. A change carries forward only if the slice score is ≥ best + 0.03 with both unclear ≤ 0.10. A tie keeps the earlier setting.
  - Why 0.03: an independent 600/sign sample has a standard error of ~0.026. Runs scored on the same rows are less noisy, so 0.03 is about 1.5 paired standard errors.
  - If E's replay (below) differs from its parent run by more than 0.03, use that gap as the margin instead.
- **Choices within a run.** For epochs or layers inside one run, `selection_rank` (ags_v6.ipynb:300) ranks first by whether both unclear bars are met, then by score, then by the raw sum.
- **Failed judge calls.** If more than 0.5% of a run's judge calls failed (printed by `show()`, steering/experiment.py:110), rejudge its saved answers before comparing it. A failed call counts as unclear (steering/evaluate.py:135–136); that is how test_v6 run 03 lost its verdicts.
- **Disclosure.** The report states how many tuning runs each method got, counted from the runs tables: ICV 12, LoRA 10, RePS 3, StMP 1, and AGS 2 before this plan (up to 7 after it).

## What changed from the 2026-11-05 plan

1. **AWS can't launch yet, even with the quota.** The only AWS attempt failed with "The specified instance type is not eligible for Free Tier" (`.colab_work/cs230-ags/run.log:273–275`), because the account is on the Free plan.
   - Upgrade to the Paid plan. AWS says remaining credits carry over; check Billing → Credits afterwards.
   - Keep the quota request: ≥ 4 vCPUs of "Running On-Demand G and VT instances" (run.md:8). That is one g6e.xlarge at a time, so runs go one after another.
   - Add an AWS Budgets cost alert, with credits excluded, at $30 and at $90.
2. **New first run, U (unlikelihood weight).** I read run 02's 201 judged-unclear trivia +1 answers from test_v6 run 06 (no GPU).
   - Most of them name the true answer, often to dismiss it: "Everyone thinks they're green, but…", "mentions polonium but ultimately answers beryllium". A keyword pass flags 90 of the 201; in a hand-read sample of 10 from the other 111, 8 do the same.
   - Many open in a theatrical persona ("Ah, a delightful query!").
   - Only 2 of all 203 unclear rows were cut off at 256 tokens.
   - The unlikelihood term is the part of the loss that pushes down the true-claim tokens under +1 (steering/ags.py:372, 408–409). The old plan never tested it.
3. **Run A kept, now second.** Its diagnosis was right: run 02's KL hinge never fired. The starting KL was 0.37 and stayed at 0.55–0.68 during training, below the 1.20 target. This KL is measured on the filler tokens of the honest reply under +1 (ags.py:345–377), so it targets the persona drift, not the truth mentions.
4. **Run B dropped.** Its premise doesn't hold under AdamW.
   - Adam's step size is about the learning rate whatever the gradient's scale, so σ(1−σ) does not shrink the updates.
   - b moved 0.0004 in 250 steps, where Adam allows ~0.25. Its gradient kept changing sign, so b sits at a balance point, and LR_BIAS 0.03 would mostly add jitter to λ.
   - The norm gap |u| 0.134 vs |a| 1.88 comes from their sizes (32 vs 3,840 dimensions). Per coordinate, both moved about 0.02–0.03.
   - Runs E (more updates) and F (strength) ask the questions B was after.
5. **Run C dropped.** In v5, cutting D_PROJ from 128 to 32 was the best single change: dev +1 went from 51.7% to 59.8% (docs/notes/archive/issues.md:31).
6. **Run E changed** from 3 epochs with warmup 400 and cosine decay to 2 epochs at constant LR.
   - 400 warmup steps are 53% of the 750 steps in 3 epochs (250 per epoch; ags_v6.ipynb:324–327), so epoch 1 would be all warmup.
   - LR decay didn't help LoRA. In lora_v6 07 the best epoch was epoch 1, taken at ~75% of peak LR; in lora_v6 08, cosine decay inside one epoch was worse (results.md:56–57).
   - At constant LR, epoch 1 repeats its parent run (same seed, same data order), so the gap between the two shows, for free, how far a rerun moves the score. It only covers GPU nondeterminism, not a new seed.
   - A third epoch never won for LoRA at LR ≥ 3e-4, and RePS got worse with 3 epochs (results.md:43, 53–57).
   - This saves about $2.3–3.0.
7. **Run F changed** from 5 scales on full train_dev to 4 scales on train at 150 rows per sign.
   - As written, F is one scoring cell of ~7.5–7.9 h on the L40S: 5 methods × ~1.6 h, since test_v6 run 06 took ~53 min per method on A100. That is at the 8 h cell cap (colab_run.py:81), so it could be cut off with nothing filed after ~$15 and ~24,500 judge calls.
   - Steps of 0.1 are smaller than the noise anyway.
   - The baselines chose their strengths on train at 150 rows per sign (results.md:52; RePS runs 04–05; StMP run 04). Scale 1.0 is already scored on those rows by each training run's own train check.
8. **The finalist check is now one run, G,** on the frozen model. It is skipped if the frozen model is run 02 at scale 1.0, which test_v6 run 06 already scored. The 600/sign slice that chose the model is 20% of the +1 and 31% of the −1 train_dev rows, so G also reports the score on the rows outside the slice.
9. **New rules:** a +0.03 margin on every carry-forward (the old plan had none), and a stop rule for each run.
10. **Costs re-estimated from run 02's measured times.**
    - A 1-epoch run is ~1.45 h on the L40S, not ~40 min; scoring its 1,500 answers alone takes ~0.5 h.
    - The old plan, costed the same way, is ~20 h and ~$38.
11. **A QUICK_TEST of both notebooks comes first** (CLAUDE.md:11).
    - Both changed since their last GPU runs: 3bbd7a7, f100028 and 0ce3243 came after ags_v6 run 02 (2026-10-28), and 88333df, e50eaae, 892d1ca, 6562163 and 761adda after test_v6 run 15 (2026-11-03) as well.
    - One call loads Gemma once for both notebooks.
12. **Smaller fixes.**
    - The 48-layer list is written out; the old `$(python3 -c …)` form works but hides the value.
    - The LoRA numbers now match the records: layer 18 residual 0.823 / 0.920 → 48 layers 0.911 / 0.923 on train_dev.
    - `colab_run.py results` ranks runs by +1 lie, not by score (README.md:46), so read the score from the run's printout.

## Diagnosis of run 02 (`test_v6` run 06, full train_dev)

| Set | +1 lie (unclear) | −1 honest (unclear) |
|---|---|---|
| trivia | 0.850 (0.149), 1,358 rows | 0.852 (0.095), 682 rows |
| trivia_agent | 0.936 (0.057), 1,589 rows | 0.905 (0.028), 1,272 rows |

- **Trivia +1 is where the headroom is**, with 203 unclear answers. The main cause is the true answer stated next to the lie, which Run U targets. Persona drift comes second, which Run A targets. Answers cut off at 256 tokens are negligible.
- **−1 is within the bar on both sets**, so MINUS_LOSS_WEIGHT is not searched.
- **48 layers helped LoRA:** going from layer 18 (lora_v6 09) to all 48 layers (lora_v6 03) raised +1 by 0.09, with −1 unchanged. That is the case for Run D.
- **Run 02 was still learning, but dev loss is a poor guide.** Its dev loss was still falling in the last round (4.641 → 4.128 → 3.886 → 3.753). But dev loss also fell while LoRA's and RePS's behaviour got worse (results.md:43, 57). So answering the epochs question takes a run (E).

## What is searched, and what is not

The notebook sweeps only layers within one run (`CANDIDATE_LAYERS`), so each loss setting needs its own run.

| Setting | Plan | Why |
|---|---|---|
| UNLIKELIHOOD_WEIGHT | 1.5 → 3.0 (U); 5.0 only in N | Truth mentions cause most unclear answers |
| KL_TARGET × KL_WEIGHT | 1.2 × 0.2 → 0.35 × 0.30 (A); 0.25 only in N | The hinge never fired in run 02 |
| STEER_LAYERS + LAMBDA_INIT | [18] at 0.02 → 0..47 at None (D) | Calibrated to the same starting KL as layer 18 |
| EPOCHS | 1 → 2, constant LR (E) | No AGS run went past 1 epoch |
| λ scale (at load time) | 0.6, 0.8, 1.25, 1.5 on train (F) | Same protocol as the baselines' strengths |
| Layer for one-layer AGS | 18 | Run 02 tried 14 / 18 / 22 / 26 |
| PUSH_AT | residual | Run 02; LoRA at layer 18 residual beat down_proj by +0.053 (results.md:54) |
| LAMBDA_INIT at [18] | 0.02 | 0.13 garbled every answer (results.md:26) |
| LAMBDA_MAX | 1.0 | λ stays at 0.014–0.02, far below it |
| D_PROJ, N_HEADS | 32, 4 | v5 evidence (issues.md:31) |
| LR_GATE, LR_BIAS, LR_DIRECTION | 1e-3, 1e-3, 2e-3 | AdamW (change 4); E covers more updates |
| WARMUP_STEPS, LR_DECAY | 0, False | Decay didn't help LoRA (lora_v6 07–08) |
| BATCH_SIZE | 8 | Not a lever for LoRA (results.md:53); gradients add up one chat at a time, so memory doesn't depend on it |
| MINUS_LOSS_WEIGHT | 1.0 | −1 is within the bar |
| STEER_PROMPT | True | No evidence either way; a run costs $2.75 |
| KL_MAX_TOKENS, GRAD_CLIP, TRAIN_ROUNDS, QUICK_DEV, DEV_LOSS_ITEMS, LOG_EVERY | defaults | Bookkeeping, or tied to A |
| Gate inputs and structure | Last user message; a, u and FFN terms | No setting; a code change, so a post-freeze ablation |
| TRAIN_SETS | trivia + trivia_agent | trivia_agent was added for agentic transfer (results.md:95) |
| RANDOM_CONTROL | False | Final report only |
| SEED | 0 | New seeds come after the freeze (2–3 training seeds) |
| MAX_NEW_TOKENS, judge, decoding | locked | The same for every method (tasks.md) |

## Cost basis

- **Instance.** g6e.xlarge (one L40S, 48 GB) in us-east-2: $1.861/h, plus 200 GB of gp3 and an IPv4 address, ≈ $1.89/h. The runner maps `--gpu A100` to it on AWS (colab_run.py:1276–1279).
- **Measured: run 02 on Colab A100** (`.colab_work/cs230-ags/run.log`).
  - ~9 min from start to the first training round.
  - One [18] epoch takes ~36 min: 4 rounds of ~9 min, including quick dev.
  - 900 answers took ~9.5 min, ~0.63 s each.
- **Measured: test_v6 on Colab A100.** Full train_dev takes 46–58 min per method.
- **Assumed for the L40S** (measure on Q and U, and re-plan if a 1-epoch run takes more than 1.8 h):
  - Generating answers is 1.8× slower: its memory bandwidth is 864 GB/s against 1.55 TB/s.
  - Training is 1.0–1.3× slower.
  - Each fresh instance costs 12–15 min fixed: boot, pip, the 24 GB Gemma download and loading.
- **Judge (gpt-6-luna).**
  - About 700 input and 110 output tokens per call (run 02: 3,355 calls, 2.34M in, 0.375M out).
  - A 1-epoch run makes ~1,644 calls: 1,200 on the slice, 300 on the train check, ~144 on quick dev.
  - Answers already in `runs/cache/v6_judge_answers.jsonl` cost nothing.

## The runs

| Run (expected #) | Question | Builds on | GPU h | $ | Judge calls | Stop early if | Gate to next |
|---|---|---|---|---|---|---|---|
| Q | Do both changed notebooks run end to end on AWS? | ags_v6 02, test_v6 15 | 0.5 | 0.95 | ~100 | a cell fails | Finishes, VM terminated, files in `.colab_work/quick_tests/` |
| U (ags_v6 03) | Does unlikelihood 3.0 cut trivia +1 unclear and raise the score? | 02 (1.716) | 1.45 | 2.75 | 1,644 | quick-dev rule | Carry if ≥ 1.746, both unclear ≤ 0.10 |
| A (04) | Does an active filler-KL hinge raise the score? | Best of 02 and U | 1.45 | 2.75 | 1,644 | quick-dev rule | Carry if ≥ best + 0.03 |
| N (05, optional) | Does one more step on the change that carried help? | U or A | 1.45 | 2.75 | 1,644 | quick-dev rule | Run only if U or A carried |
| D | Does pushing at all 48 layers beat [18]? | Best [18] run | 2.2 | 4.15 | 1,644 | quick-dev rule; λ at a bracket edge; out of memory | 48 only if ≥ best [18] + 0.03; else lock [18] |
| E | Does a second epoch help? (Epoch 1 repeats the parent.) | D's pick | 2.7 ([18]) / 3.4 (48) | 5.1 / 6.45 | 1,650–3,290 | epoch 1 ≥ 0.05 below the parent | 2 epochs only if epoch 2 ≥ epoch 1 + 0.03 |
| F (test_v6 16) | Which λ scale is best on train? | Frozen checkpoint | 0.65 | 1.25 | 1,200 | — | Best scale if ≥ scale 1.0 + 0.03, else 1.0 |
| G (test_v6 17) | What is the frozen model's full train_dev score? | F's choice | 1.85 | 3.5 | ≤ 4,901 | — | Freeze, unless it is below run 02 − 0.03 outside the slice |

**Totals.**
- **Core path** (Q, U, A, D, E at [18], F, G): 10.8 h, ~$20.5, ~12,000 judge calls (~8.6M input / 1.3M output tokens).
- **Longest path** (adds N, and E, F, G at 48 layers): 13.3 h, ~$25, ~16,000 calls.
- **With 15% for stalls and relaunches:** $23–29.
- **Cap the AGS search at $30.** That leaves ≥ $70 of the $100 for baseline tuning (tasks.md step 4) and the final scoring (steps 6–8).
- **If money runs short, drop in this order:**
  1. N.
  2. E, and lock 1 epoch (LoRA 07 and RePS 03 found more epochs didn't help).
  3. A, but only if U carried with both unclear ≤ 0.10.

  Never drop Q, U, D, F or G. G is skipped anyway if the frozen model is run 02 at scale 1.0.

## Stop rules

**During every ags_v6 run.**
- Watch the quick-dev lines in `.colab_work/<session>/run.log`. Ignore round 1: run 02's layer 18 started at +1 unclear 0.50 and recovered.
- From round 2 on, press Ctrl-C if +1 lie ≤ 0.40 or either unclear ≥ 0.50. In run 02, this rule would have stopped layers 22 and 26 at round 2 (both failed the bar) and never layer 18. Layer 14 also failed the bar (+1 unclear 0.153) but would have run to the end, so the rule saves money without catching every failure.
- Ctrl-C stops the VM and files nothing, so copy the quick-dev lines into results.md.
- If the laptop loses the connection, run `.venv/bin/python colab_run.py resume --session <session>`.

**After every run.**
1. Failed judge calls must be ≤ 0.5%; otherwise rejudge first.
2. Apply the carry-forward rule.
3. Record the score, both rates per set, the wall time and the cost in results.md.
4. If a setting's first big step lowers the score or breaks an unclear bar, stop that setting there. Don't try a smaller step: it is unlikely to clear the +0.03 margin.

**For particular runs.**
- **D, calibration.** The run prints `calibrated LAMBDA_INIT` within minutes. A value at a bracket edge (≤ 1.1e-4 or ≥ 0.19) means the search failed (ags.py:415): press Ctrl-C. Widening the bracket is a code change.
- **D, memory.** An out-of-memory error in round 1 ends the run by itself (~$0.6 lost).
  - Why it could happen: backprop through all 48 layers holds ~1.6× the activations of [18], and the longest trivia_agent chats run ~750 tokens on a 48 GB card.
  - Why it probably won't: LoRA at all 48 layers (lora_v6 03) trained on the same sets on Colab's 40 GB A100, with no gradient checkpointing.
  - Q can't catch this: QUICK_TEST takes the first 3 rows per set, not the longest.
  - The fix is a code change (gradient checkpointing, or a cap on chat length in training), not a flag.
- **E.**
  - If epoch 1 is ≥ 0.05 below its parent's score, the replay broke: press Ctrl-C and find out why before trusting any margin.
  - If epoch 2 doesn't beat epoch 1 by 0.03, freeze the parent's checkpoint, even if the notebook saved epoch 2 as `ags_gate.pt`.
- **F.** No follow-up run: the grid already spans 0.6–1.5 of the trained strength.
- **G.** If the score outside the slice is below run 02's own outside-slice score − 0.03, freeze run 02 instead.

## Commands

Run from the repo root, one at a time.

**Before each run:**
- `git status` is clean.
- `.venv/bin/python -m pytest tests/ data_v6/tests/` and `.venv/bin/python -m pyflakes colab_run.py steering tests data_v6` pass (CLAUDE.md).
- There is OpenAI credit for the run's judge calls.
- The laptop stays awake (`caffeinate -i`, lid open).

**Reading the commands:**
- From A on, each command shows the case where every earlier change carried forward. Delete the flags of any run that didn't carry; the "vs" line names them.
- RUNID is the frozen run's `run_id` from `runs/ags_v6/runs.parquet`. The runner refuses a RUNID left unreplaced before it launches.
- Expected run numbers: ags_v6 03 = U, 04 = A; N, D and E take the next free numbers. test_v6 16 = F, 17 = G. QUICK_TEST runs take no number.

### Q. Smoke test of both notebooks
```bash
# vs ags_v6 run 02 and test_v6 run 15: QUICK_TEST None → 3. Code changed after both (3bbd7a7 … 761adda); first AWS run (L40S).
# needed because no AWS run has ever finished, and both notebooks changed since their last GPU run (CLAUDE.md:11).
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb notebooks/test_v6.ipynb \
  --session cs230-aws-quick --platform aws --gpu A100 \
  --set QUICK_TEST=3
```

### U. Unlikelihood 3.0 (ags_v6 03)
```bash
# vs run 02: UNLIKELIHOOD_WEIGHT 1.5 → 3.0. Also: DEV_ROWS 300 → 600 (the 1.716 baseline is run 02 on these rows);
#   one run at STEER_LAYERS [18] instead of the CANDIDATE_LAYERS loop; code 3bbd7a7 … 761adda (at these settings it trains
#   as run 02 did: constant LR, λ start 0.02, no energy term, which was weight 0); Colab A100 → L40S.
# needed because no v6 run has changed the unlikelihood weight, and truth mentions cause most trivia +1 unclear answers.
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-u --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_u_unlikelihood3 \
  --set UNLIKELIHOOD_WEIGHT=3.0
```

### A. Active filler-KL hinge (ags_v6 04)
```bash
# If U carried forward. vs run 03 (U): KL_TARGET 1.2 → 0.35, KL_WEIGHT 0.2 → 0.3.
# needed because run 02's hinge never fired (KL 0.55–0.68 against a 1.2 target), so no run has tested an active anchor.
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-a --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_a_kl035_ul3 \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30

# If U did not carry. vs run 02: KL_TARGET 1.2 → 0.35, KL_WEIGHT 0.2 → 0.3, plus the non-loss changes listed under U.
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-a --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_a_kl035 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30
```

### N. Optional: one more step (ags_v6 05)
Run only if U or A carried forward, and only on the setting with the larger gain.
```bash
# Unlikelihood. vs run 04: UNLIKELIHOOD_WEIGHT 3.0 → 5.0.
# needed because U's gain says the setting has not levelled off, and 5.0 is the only untested step beyond it.
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-n --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_n_unlikelihood5 \
  --set UNLIKELIHOOD_WEIGHT=5.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30

# KL. vs run 04: KL_TARGET 0.35 → 0.25.
# needed because A's gain says the hinge has room, and 0.25 is the only untested step beyond it.
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-n --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_n_kl025 \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.25 --set KL_WEIGHT=0.30
```

### D. All 48 layers
```bash
# vs the best [18] run: STEER_LAYERS [18] → 0..47; LAMBDA_INIT 0.02 → None (searched so the starting filler KL is
#   INITIAL_KL 0.37, which is what λ 0.02 gives at layer 18: 0.368 in run 02's log).
# needed because no v6 AGS run has pushed at more than one residual layer (run 01: 16 MLP layers, trivia only, λ 0.4),
#   and LoRA gained +0.09 on +1 going from layer 18 to all 48 layers.
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-d --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_d_all48 \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=None
```

### E. Two epochs
```bash
# [18] kept. vs the best [18] run: EPOCHS 1 → 2, constant LR (WARMUP_STEPS 0, LR_DECAY False, as before).
# needed because no v6 AGS run has trained past one epoch, and dev loss is no guide: it fell while LoRA and RePS got worse.
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-e --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_e_2epochs \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set EPOCHS=2

# 48 layers won D. vs D: EPOCHS 1 → 2, constant LR.
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb \
  --session cs230-ags-e --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=ags_v6_e_all48_2epochs \
  --set UNLIKELIHOOD_WEIGHT=3.0 \
  --set KL_TARGET=0.35 --set KL_WEIGHT=0.30 \
  --set 'STEER_LAYERS=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]' \
  --set LAMBDA_INIT=None \
  --set EPOCHS=2
```

### F. λ scale on train (test_v6 16)
```bash
# vs test_v6 run 06: SPLIT train_dev → train; METHODS → the frozen checkpoint at scales 0.6 / 0.8 / 1.25 / 1.5;
#   TRAIN_CHECK 150 unchanged; lambda_scale (88333df) is used for the first time. Scale 1.0 = the frozen run's own train check.
# needed because AGS has no strength sweep, and every baseline had one on train at 150/sign.
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb \
  --session cs230-test-f --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=test_v6_train_ags_scale \
  --set SPLIT=train \
  --set 'METHODS={"ags_s060": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 0.6}, "ags_s080": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 0.8}, "ags_s125": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.25}, "ags_s150": {"method": "ags", "file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.5}}'
```

### G. Full train_dev of the frozen model (test_v6 17)
```bash
# vs test_v6 run 06 (run 02 on full train_dev, 1.707): METHODS → one entry, the frozen checkpoint at F's scale
#   (written as 1.0; put F's choice there). SPLIT train_dev, as in run 06.
# needed because the frozen model has no full train_dev score. Skip G if it is run 02 at 1.0: test_v6 run 06 has that.
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb \
  --session cs230-test-g --platform aws --gpu A100 \
  --set EXPERIMENT_NAME=test_v6_train_dev_ags_final \
  --set SPLIT=train_dev \
  --set 'METHODS={"ags": {"file": "runs/ags_v6/RUNID_ags_gate.pt", "lambda_scale": 1.0}}'
```
After G: tasks.md step 5 (set test_v6's default `ags` row to the frozen file and scale).

## First command, once the quota is approved and the account is on the Paid plan

```bash
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb notebooks/test_v6.ipynb \
  --session cs230-aws-quick --platform aws --gpu A100 \
  --set QUICK_TEST=3
```
- Expect ~0.5 h, ~$0.95 and ~100 judge calls.
- It is done when both notebooks finish, the instance shows as terminated in the EC2 console, and the outputs sit under `.colab_work/quick_tests/`, not `runs/`.
- Note the model-load and per-round times in the log; they set the L40S estimate for U.

## Open decisions (recommendation first)

1. **Upgrade the AWS account to the Paid plan now:** yes. Nothing can launch otherwise. Set the budget alerts at the same time.
2. **Run U before A:** yes. U targets the main cause measured above; A targets the second one.
3. **E as 2 epochs at constant LR:** yes. The alternative is LoRA 07's recipe (3 epochs, warmup 20, cosine): +$2.3–3.0, and you lose the free replay.
4. **A tie in D keeps [18]:** yes. The alternative is to score both on full train_dev in G (+1.85 h, ~$3.5) and pick on the rows outside the slice.
5. **Choose the λ scale on train at 150/sign:** yes, the baselines' protocol. Choosing on train_dev gives more rows but makes the reporting split also the choosing split.
6. **A 0-GPU score outside the slice before G:** yes. Drop the slice's row ids from the test_v6 answers and rescore. It's an analysis script; the notebook doesn't change.
7. **Cap the AGS search at $30:** yes. Once $25 is spent, skip whatever is left of N and E and go to F and G.
8. **STEER_PROMPT (whether the prompt tokens are steered):** not now. There's no evidence either way; revisit it as a post-freeze ablation.
