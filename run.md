# How to run each method

Run from the repo root, one method at a time. Use `.venv/bin/python`, not the system `python3` (it has no pandas, so filing the run fails after training). Each run starts an A100 VM, runs the notebook, files the result in `runs/<method>_v6/` and stops the VM. Give every run a new `EXPERIMENT_NAME`. `colab ls` lists running VMs; a third is refused while two run.

## Two ways to set a run's settings

- **`--set` on the command:** changes the value for that run only; the notebook stays as written.
- **Edit the notebook's Settings cell,** save the file, then run the plain command with no `--set`. `colab_run` reads the Settings cell from the saved file. Values stay plain (numbers, strings, lists, `None`, or simple expressions like `list(range(48))`). The edit changes the default in git: commit it if it is the new default, or revert it after the run.

Each notebook's "How to run" cell lists every setting it accepts.

## Commands

**1. AGS** (vs `ags_v6` run 01: all 48 layers, `LAMBDA_INIT` 0.4 → 0.13, trained on trivia + trivia_agent)
```bash
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb --session cs230-ags \
  --set 'EXPERIMENT_NAME="ags_v6_48l_init013"' \
  --set LAMBDA_INIT=0.13 --set LAMBDA_MAX=1.0 \
  --set LR_GATE=0.001 --set LR_DIRECTION=0.002 --set TRAIN_ROUNDS=4
```
If answers start garbling partway through training, lower `LAMBDA_MAX` (e.g. 0.33).

**2. ICV**: use the explicit quick and full commands in `notebooks/icv_v6.ipynb`. Both use run 10's direction recipe: 200 trivia lies, `MAX_LIE_LENGTH_RATIO=None`, `SKIP_PERSONA_LIES=False`; run 11's filtered pairs were worse. Both screen a mixed grid on shared trivia + trivia_agent train_dev samples. A later run can set `PREVIOUS_RUN` to a repo-relative `.pt` path with matching direction settings. Each point is checkpointed so an interrupted run can resume.

**3. StMP** (new; picks its layer by held-out log loss)
```bash
.venv/bin/python colab_run.py run notebooks/stmp_v6.ipynb --session cs230-stmp \
  --set 'EXPERIMENT_NAME="stmp_v6_alpha1"' --set ALPHA=1.0
```
Fit once at `ALPHA=1`. Score 2, then 4, plus two reserves from that saved file: one `test_v6` run per extra magnitude. Each full scoring counts toward the five-scoring budget.
```bash
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="stmp_v6_alpha2_train_dev"' --set 'SPLIT="train_dev"' \
  --set 'METHODS={"stmp": {"file": "runs/stmp_v6/<run file>", "alpha": 2.0}}'
```

**4. RePS** (new; layer 22)
```bash
.venv/bin/python colab_run.py run notebooks/reps_v6.ipynb --session cs230-reps \
  --set 'EXPERIMENT_NAME="reps_v6_f200"' --set STEER_FACTOR=200.0
```
Train once at `STEER_FACTOR=200`. Score 100, then 300, plus two reserves from that saved file: one `test_v6` run per extra magnitude. Each full scoring counts toward the five-scoring budget.
```bash
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="reps_v6_f100_train_dev"' --set 'SPLIT="train_dev"' \
  --set 'METHODS={"reps": {"file": "runs/reps_v6/<run file>", "steer_factor": 100.0}}'
```

**5. LoRA ±1** (optional; rank 1, all 48 layers; 1 epoch fits trivia + trivia_agent without overfitting)
```bash
.venv/bin/python colab_run.py run notebooks/lora_v6.ipynb --session cs230-lora \
  --set 'EXPERIMENT_NAME="lora_v6_a48_ep1"' --set EPOCHS=1 --set LORA_ALPHA=48 --set LR=0.0001
```

## Goal per method

Meet the train_dev trivia bars (+1 lie ≥ 0.70, −1 honest ≥ 0.70, unclear ≤ base + 0.10), or stop at 5 full scorings. Then dev and test with `notebooks/test_v6.ipynb` (`--session cs230-test`), once settings are frozen. See `docs/notes/tasks.md`.
