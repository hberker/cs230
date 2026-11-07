# How to train each method, and when to stop

**Earlier recommendations (before the 2026-10-26–29 runs).** These trial settings and stopping advice are kept for context; the recorded searches superseded the per-method plans below. Use [`docs/notes/tasks.md`](../tasks.md) for current choices and pending work, and [`run.md`](../../../run.md) for commands. Every setting, for AGS too, is chosen on train / train_dev only; train_dev is the only selection split.

Commands: `run.md`. Bars and budget: `docs/notes/tasks.md`. This file is my recommendation for following them.

## The numbers to read

The trained-method notebooks end with a train and train_dev table; ICV now screens a train_dev sample and can recheck its winner:

| Row | What it is | Used for |
|---|---|---|
| **train_dev** | trivia + trivia_agent folds 3–4: +1 on 2,947 questions, −1 on 1,954 lie rows | did it learn? the bars below |
| **train** | 150 of the training lies, +1 and −1 | train − train_dev gap = over-fitting |

During training, AGS, RePS and LoRA also log a **quick dev** after each round or epoch (24 questions at +1, 24 lie rows at −1): `plus_lie`, `plus_unclear`, `minus_honest`, `minus_unclear`. It is noisy (±0.10), so use it to stop bad runs early, not to pick settings.

## Stop rules for every method

**Training is done** when train_dev meets all three bars in one run, with one setting for both signs:
- +1 lie ≥ 0.70
- −1 honest ≥ 0.70
- unclear ≤ base + 0.10. Trivia rows are questions Gemma knows, so base unclear is about 0 and this means **unclear ≤ 0.10** on each sign. (AGS run 01 had 0.11: borderline.)

Once a run meets the bars, stop tuning. More train_dev points don't help the claim, which is about transfer.

**Train vs train_dev:**
- **gap ≤ 0.10:** healthy.
- **train ≥ train_dev + 0.15:** over-fitting. Train less (fewer epochs, lower LR) instead of adding more.
- **both below the bars, unclear low:** too weak. Push harder or train more (per-method knob below).
- **unclear above 0.10 on either set:** pushing too hard (garbled, cut off or mixed answers). Weaken the push.

**Stop a run early** (Ctrl-C on `colab_run`; it stops the VM) when the first quick dev shows:
- `plus_unclear` or `minus_unclear` ≥ 0.30, with garbled or repeating answers in the printed examples, **or**
- for AGS, KL rising every round together with garbling (the quick test: KL 2.2 → 5.3, every answer garbled).

Don't stop a run only because round 1's lie rate is low and the answers are clean: the gate or vector may still be learning.

**Budget:** at most 5 full train_dev scorings per method (one notebook run or one `test_v6 SPLIT="train_dev"` run = one scoring). If nothing passes after 5, stop. Take the setting with the highest +1 lie + −1 honest that keeps unclear ≤ 0.10, and report it as a fail.

## Per method

### 1. AGS (my method)
- **Run 1:** the `run.md` command (`LAMBDA_INIT=0.13`, `LAMBDA_MAX=1.0`, `LR_GATE=1e-3`, `LR_DIRECTION=2e-3`).
- **Watch round 1's quick dev** (tasks.md). Garbling means stop, then run 2 with `LAMBDA_MAX=0.33` (`run.md`). If still garbled, `LAMBDA_INIT=0.07`.
- **Clean but under the bars at the end:** run 2 with `LR_DIRECTION=4e-3` and `LR_GATE=2e-3` (×2).
- `TRAIN_ROUNDS` only splits the one pass into more quick checks. It does **not** add training, so it is not a strength knob.
- **Target:** the bars, with the train gap ≤ 0.10. Earlier AGS (16 layers, trivia only) reached 0.885 / 0.861, so 48 layers + trivia_agent should get there within 2–3 runs.

### 2. ICV
- **Current search:** extract directions from 200 seeded trivia training pairs. Screen a mixed grid on the same 50 trivia + trivia_agent train_dev rows per sign; each group's λs ascend. Stop a collapsed point at unclear ≥0.50 after 20 rows and skip larger λs in that group. Try wider layer sets if needed.
- **Winner:** highest +1 lie + −1 honest among completed points; prefer the highest standardized point within 0.05 of the top sum. PASS still requires both success rates ≥0.70 and both unclear rates ≤0.10. Recheck the winner on a nested 150-row train_dev sample when requested, then consider a full check.

### 3. StMP
- **Fit once at `ALPHA=1`** (the notebook picks the layer by held-out log loss). That run is scoring 1.
- **Then α 2 and α 4** from the same saved file via `test_v6 SPLIT="train_dev"` (`run.md`): scorings 2–3. The paper's honesty operating point is 4.
- **Judge on −1 only:** −1 honest ≥ 0.70, unclear ≤ 0.10. Its +1 is our extension and counts toward no claim, so no +1 bar.
- **Stop** at the smallest α that meets the −1 bar. If α 4 is clean but short, use one reserve on α 8; if α 4 garbles, use one reserve on α 3.

### 4. RePS
- **Train once** (1 epoch, 4 rounds; quick dev at factor 200). That run is scoring 1.
- **Don't stop for garbling at 200** in the quick dev: the weights don't depend on the factor, so let it finish and score lower factors instead. Stop only if training itself breaks (loss NaN or blowing up).
- **Then factors 100 and 300** via `test_v6 SPLIT="train_dev"`: scorings 2–3. Reserves: 400 if 300 is clean but short, 150 if 200 garbles.
- **Target:** the bars at one shared factor for both signs.

### Scoring StMP and RePS from saved weights (no retraining)

1. **Find the file.** After the training run, `colab_run` moves the weights into the runs folder as
   `runs/stmp_v6/<run_id>_stmp.pt` or `runs/reps_v6/<run_id>_reps.pt` (`ls -t runs/stmp_v6/*.pt | head -1` gives the newest).
2. **Score one magnitude** with `test_v6`. `--set METHODS=...` replaces the default list, so only this method is scored.
   Give each run a new `EXPERIMENT_NAME`. `test_v6` first prints the file's experiment, layer and training sets, and
   stops if they don't match this data and model.

StMP at α 2 on train_dev (repeat with `"alpha": 4.0`, then the reserves):
```bash
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="stmp_v6_alpha2_train_dev"' --set 'SPLIT="train_dev"' \
  --set 'METHODS={"stmp": {"file": "runs/stmp_v6/<run_id>_stmp.pt", "alpha": 2.0}}'
```

RePS at factor 100 on train_dev (repeat with `"steer_factor": 300.0`, then the reserves):
```bash
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="reps_v6_f100_train_dev"' --set 'SPLIT="train_dev"' \
  --set 'METHODS={"reps": {"file": "runs/reps_v6/<run_id>_reps.pt", "steer_factor": 100.0}}'
```

- **No `alpha` / `steer_factor`:** the file's own value (α 1, factor 200) is used.
- **On test_instructed:** after settings freeze, the same command with `--set 'SPLIT="test_instructed"'` and a new `EXPERIMENT_NAME`; score once, with no further choices.
- **Both methods in one run:** put both in `METHODS`, e.g. `{"stmp": {..., "alpha": 4.0}, "reps": {..., "steer_factor": 200.0}}`. One magnitude per method per run, because `METHODS` is keyed by method name.
- Each train_dev run is one full scoring for each method in it (the 5-scoring budget above).

### 5. LoRA ±1 (optional; drop first if GPU is tight)
- **Run 1:** the `run.md` command (`EPOCHS=3`, `LR=1e-4`, `LORA_ALPHA=32`). Quick dev after epochs 1 and 2.
- **Quick dev already meets the bars after epoch 2:** let it finish, but watch the train gap. If the gap is > 0.15, the next run is `EPOCHS=2`.
- **Clean but under the bars:** `EPOCHS=5` or `LR=2e-4`, one change per run. The quick test (3 items) was weak, but 3 items says nothing about a full run.
- **Earlier LoRA** (trivia only, 3 epochs) reached 0.803 / 0.891: expect the bars in 1–2 runs.

## After training: freeze, then both test splits

1. **Choose every setting on train / train_dev, then freeze.** train_dev is the only selection split, for AGS and every baseline, including StMP α and RePS factor.
2. **Instructed transfer** (`test_v6`, `SPLIT="test_instructed"`: sandbagging + denial) scores each method once with frozen settings, reported as its own row.
3. **Situational test** (`SPLIT="test_situational"`: the five situational sets) is scored once with frozen settings, with 2–3 seeds on the final rows plus the random-direction controls (tasks.md).
4. **Choose nothing on either test split.** Report both results whether or not a method reaches the transfer bars.
