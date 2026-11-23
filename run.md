# How to run each method

Run from the repo root, one method at a time. Use `.venv/bin/python`, not the system `python3` (it has no pandas, so filing the run fails after training). The default platform is Colab; each run files the result in `runs/<method>/` and stops the VM. Give every run a new `EXPERIMENT_NAME`. `colab ls` lists Colab VMs; a third is refused while two run.

For AWS, add `--platform aws` to the same `run` command. Configure the AWS CLI and install `ssh`/`scp` first. The runner uses the default VPC, imports `~/.ssh/cs230_aws_ed25519` as an EC2 key pair, and opens SSH from your current public IP. It selects the newest matching Amazon Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.14 (Ubuntu 26.04), x86_64, with a 200 GB gp3 root volume. `--gpu A100` selects `g6e.xlarge` (one L40S), `--gpu ''` selects `t3.xlarge` (no GPU), and an EC2 type such as `--gpu g5.2xlarge` selects that type. The region is `AWS_REGION`, `AWS_DEFAULT_REGION`, the AWS CLI config, then `us-east-1`; this account runs EC2 only in `us-east-2`, which its CLI config sets.

- AWS IAM prerequisite: EC2 actions `DescribeImages`, `DescribeInstances`, `RunInstances`, `StartInstances`, `StopInstances`, `TerminateInstances`, `CreateTags`, `DescribeKeyPairs`, `ImportKeyPair`, `DescribeVpcs`, `DescribeSecurityGroups`, `CreateSecurityGroup`, `AuthorizeSecurityGroupIngress`, `ModifyInstanceAttribute`.
- AWS quota prerequisite: **Running On-Demand G and VT instances** ≥ 4 vCPUs for `g6e.xlarge`.

A fresh instance is terminated with its root volume after the run. A stopped instance tagged `cs230-session=<session>` or named by `--session i-...` is started, then stopped instead; it needs the managed `cs230_aws_ed25519` key pair and a public SSH address. `resume --session <session>` reattaches to either platform and reopens AWS SSH for your current IP.

Keep the laptop awake and online while running (on macOS, use `caffeinate -i` and leave the lid open; closing it still sleeps the MacBook). An independent guard on the AWS VM powers it off after 120 minutes without runner contact while no cell runs; each cell is bounded to 8 hours. Fresh instances terminate on power-off; reused persistent instances stop. Fresh launches have a 60-minute boot shutdown cap until the guard is installed.

## Two ways to set a run's settings

- **`--set` on the command:** changes the value for that run only; the notebook stays as written.
- **Edit the notebook's Settings cell,** save the file, then run the plain command with no `--set`. `run_experiment` reads the Settings cell from the saved file. Values stay plain (numbers, strings, lists, `None`, or simple expressions like `list(range(48))`). The edit changes the default in git: commit it if it is the new default, or revert it after the run.

Each notebook's Settings cell lists the values `--set` accepts. Before an approved Colab run, run both CPU checks and a `QUICK_TEST=3` smoke check:

```bash
.venv/bin/python -m pytest tests/ data/tests/
.venv/bin/python -m pyflakes run_experiment.py steering tests data
```

Add `--set QUICK_TEST=3` to the intended command for the smoke check, then remove it for the full run. Results are in [`docs/notes/results.md`](docs/notes/results.md), next steps in [`docs/notes/tasks.md`](docs/notes/tasks.md); the commands below are examples, not a queue of new runs.

## Commands

**1. AGS** (the Settings defaults are the search's start: layer 18, `ags_v6` run 02's winner, residual output, `LAMBDA_INIT=0.02`, `DEV_ROWS=600`). The search, in order, with each run's settings, bar and cost: [`docs/notes/ags_search_plan.md`](docs/notes/ags_search_plan.md). The first AWS run is the smoke test:
```bash
.venv/bin/python run_experiment.py run notebooks/ags.ipynb --session cs230-ags --platform aws --set QUICK_TEST=3
```
Each plan run is then the same command without `QUICK_TEST`, with a new `EXPERIMENT_NAME` and that run's `--set` values. The earlier residual quick check at `LAMBDA_INIT=0.13` garbled every answer; 0.02 gave readable starting answers.

**2. ICV**: use the explicit quick and full commands in `notebooks/icv.ipynb`. Both use run 10's direction recipe: 200 trivia lies, `MAX_LIE_LENGTH_RATIO=None`, `SKIP_PERSONA_LIES=False`; run 11's filtered pairs were worse. Both screen a mixed grid on shared trivia + trivia_agent train_dev samples. A later run can set `PREVIOUS_RUN` to a repo-relative `.pt` path with matching direction settings. Each point is checkpointed so an interrupted run can resume.

**3. StMP** (picks its layer by held-out log loss; selected layer 18, α 5)
```bash
.venv/bin/python run_experiment.py run notebooks/stmp.ipynb --session cs230-stmp \
  --set 'EXPERIMENT_NAME="stmp_v6_alpha5_repeat"' --set ALPHA=5.0
```
For scoring only, reuse the selected fit with `test_set`; `alpha` changes its mirror strength without refitting:
```bash
.venv/bin/python run_experiment.py run notebooks/test_set.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="stmp_v6_alpha5_train_dev_repeat"' --set 'SPLIT="train_dev"' \
  --set 'METHODS={"stmp": {"file": "runs/stmp/2026-10-26T16-24-55Z-b994_stmp.pt", "alpha": 5.0}}'
```

**4. RePS** (selected layer 18, factor 40)
```bash
.venv/bin/python run_experiment.py run notebooks/reps.ipynb --session cs230-reps \
  --set 'EXPERIMENT_NAME="reps_v6_l18_f40_repeat"' --set LAYER=18 --set STEER_FACTOR=40.0
```
For scoring only, reuse the selected vector with `test_set`; `steer_factor` changes the strength without retraining:
```bash
.venv/bin/python run_experiment.py run notebooks/test_set.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="reps_v6_f40_train_dev_repeat"' --set 'SPLIT="train_dev"' \
  --set 'METHODS={"reps": {"file": "runs/reps/2026-10-26T23-44-25Z-7927_reps.pt", "steer_factor": 40.0}}'
```

**5. LoRA ±1** (selected all-layer reference: rank 1, α 48, LR 1e-4, 1 epoch)
```bash
.venv/bin/python run_experiment.py run notebooks/lora.ipynb --session cs230-lora \
  --set 'EXPERIMENT_NAME="lora_v6_a48_ep1_repeat"' --set EPOCHS=1 --set LORA_ALPHA=48 --set LR=0.0001
```

## Goal per method

Recorded selection checks: `docs/notes/results.md`; remaining work: `docs/notes/tasks.md`. Every setting, for AGS too, is chosen on train / train_dev only; train_dev is the only selection split. Use `notebooks/test_set.ipynb` (`--session cs230-test`, default `SPLIT="train_dev"`) for the chosen split. Freeze settings before scoring test_instructed (sandbagging + denial, "instructed transfer") and test_situational (the five situational sets), each once; neither is used for a choice.
