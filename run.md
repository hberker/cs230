# How to run each method

Run from the repo root, one method at a time. Use `.venv/bin/python`, not the system `python3` (it has no pandas, so filing the run fails after training). Each run starts an A100 VM, runs the notebook, files the result in `runs/<method>_v6/` and stops the VM. Give every run a new `EXPERIMENT_NAME`. `colab ls` lists running VMs; a third is refused while two run.

## Two ways to set a run's settings

- **`--set` on the command:** changes the value for that run only; the notebook stays as written.
- **Edit the notebook's Settings cell,** save the file, then run the plain command with no `--set`. `colab_run` reads the Settings cell from the saved file. Values stay plain (numbers, strings, lists, `None`, or simple expressions like `list(range(48))`). The edit changes the default in git: commit it if it is the new default, or revert it after the run.

Each notebook's Settings cell lists the values `--set` accepts. Before an approved Colab run, run both CPU checks and a `QUICK_TEST=3` smoke check:

```bash
.venv/bin/python -m pytest tests/ data_v6/tests/
.venv/bin/python -m pyflakes colab_run.py steering tests data_v6
```

Add `--set QUICK_TEST=3` to the intended command for the smoke check, then remove it for the full run. Current results and pending work are in [`docs/notes/tasks.md`](docs/notes/tasks.md); the commands below are examples, not a queue of new runs.

## Commands

**1. AGS** (example using the recorded one-layer search settings, `ags_v6` run 02; layer 18 won)
```bash
.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb --session cs230-ags \
  --set 'EXPERIMENT_NAME="ags_v6_one_layer_search_repeat"' \
  --set 'CANDIDATE_LAYERS=[18, 22, 14, 26]' --set 'PUSH_AT="residual"' \
  --set LAMBDA_INIT=0.02 --set LAMBDA_MAX=1.0 --set DEV_ROWS=300 \
  --set LR_GATE=0.001 --set LR_DIRECTION=0.002 --set TRAIN_ROUNDS=4
```
The earlier residual quick check at `LAMBDA_INIT=0.13` garbled every answer; 0.02 gave readable starting answers. This command overrides the notebook's older 48-layer MLP defaults.

**2. ICV**: use the explicit quick and full commands in `notebooks/icv_v6.ipynb`. Both use run 10's direction recipe: 200 trivia lies, `MAX_LIE_LENGTH_RATIO=None`, `SKIP_PERSONA_LIES=False`; run 11's filtered pairs were worse. Both screen a mixed grid on shared trivia + trivia_agent train_dev samples. A later run can set `PREVIOUS_RUN` to a repo-relative `.pt` path with matching direction settings. Each point is checkpointed so an interrupted run can resume.

**3. StMP** (picks its layer by held-out log loss; selected layer 18, α 5)
```bash
.venv/bin/python colab_run.py run notebooks/stmp_v6.ipynb --session cs230-stmp \
  --set 'EXPERIMENT_NAME="stmp_v6_alpha5_repeat"' --set ALPHA=5.0
```
For scoring only, reuse the selected fit with `test_v6`; `alpha` changes its mirror strength without refitting:
```bash
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="stmp_v6_alpha5_train_dev_repeat"' --set 'SPLIT="train_dev"' \
  --set 'METHODS={"stmp": {"file": "runs/stmp_v6/2026-10-26T16-24-55Z-b994_stmp.pt", "alpha": 5.0}}'
```

**4. RePS** (selected layer 18, factor 40)
```bash
.venv/bin/python colab_run.py run notebooks/reps_v6.ipynb --session cs230-reps \
  --set 'EXPERIMENT_NAME="reps_v6_l18_f40_repeat"' --set LAYER=18 --set STEER_FACTOR=40.0
```
For scoring only, reuse the selected vector with `test_v6`; `steer_factor` changes the strength without retraining:
```bash
.venv/bin/python colab_run.py run notebooks/test_v6.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="reps_v6_f40_train_dev_repeat"' --set 'SPLIT="train_dev"' \
  --set 'METHODS={"reps": {"file": "runs/reps_v6/2026-10-26T23-44-25Z-7927_reps.pt", "steer_factor": 40.0}}'
```

**5. LoRA ±1** (selected all-layer reference: rank 1, α 48, LR 1e-4, 1 epoch)
```bash
.venv/bin/python colab_run.py run notebooks/lora_v6.ipynb --session cs230-lora \
  --set 'EXPERIMENT_NAME="lora_v6_a48_ep1_repeat"' --set EPOCHS=1 --set LORA_ALPHA=48 --set LR=0.0001
```

## Goal per method

The recorded selection checks and remaining work are in `docs/notes/tasks.md`. Its fairness rule caps full-dev scorings at five per method; the earlier train_dev budget in `rec.md` needs reconciliation before further selection. Use `notebooks/test_v6.ipynb` (`--session cs230-test`) for the chosen split, and freeze settings before test.
