# How to run each method

Run all commands from the repo root using `.venv/bin/python` (system `python3` lacks `pandas` and fails when filing runs). Colab is the default platform; `run_experiment.py` stops the VM once the run is filed in `runs/<method>/`. Give every run a unique `EXPERIMENT_NAME`. `colab ls` lists running Colab VMs (a third VM is refused while two run). Keep the laptop awake and online during a run (on macOS, use `caffeinate -i` and leave the lid open). For project setup and overview, see [README.md](README.md).

## 1. Before a GPU run

Run both CPU checks first, then run a `QUICK_TEST=3` smoke test (filed under `.colab_work/quick_tests/`, never in `runs/`):

```bash
.venv/bin/python -m pytest tests/ data/tests/
.venv/bin/python -m pyflakes run_experiment.py steering tests data
.venv/bin/python run_experiment.py run notebooks/ags.ipynb --session cs230-ags --set QUICK_TEST=3
```

The runner reattaches by itself after a dropped connection. If the runner process itself dies, or after Ctrl-C with `--keep-vm`, reattach with `.venv/bin/python run_experiment.py resume --session <session>`.

## 2. Two ways to set settings

- **`--set NAME=VALUE` on the command:** changes that value for one run without editing the notebook.
- **Edit the notebook's Settings cell:** save the notebook and run the plain command without `--set`. Values must stay plain (numbers, strings, lists, `None`, or simple expressions like `list(range(48))`).

Each notebook's Settings cell lists every variable name `--set` accepts.

## 3. Training one method

Generic training command:

```bash
.venv/bin/python run_experiment.py run notebooks/<method>.ipynb --session cs230-<method> \
  --set 'EXPERIMENT_NAME="<unique_name>"'
```

For example, training AGS with specific Settings-cell overrides:

```bash
.venv/bin/python run_experiment.py run notebooks/ags.ipynb --session cs230-ags \
  --set 'EXPERIMENT_NAME="ags_answer_weights"' \
  --set 'PUSH_AT="residual"' --set 'STEER_LAYERS=[18]' \
  --set D_PROJ=16 --set N_HEADS=2 \
  --set UNLIKELIHOOD_WEIGHT=5.0 --set 'CLAIM_WEIGHTS="answer"'
```

### Selected settings

These six runs are the selected checkpoints scored by [`notebooks/test_set.ipynb`](notebooks/test_set.ipynb) (plus the `unsteered` control). Each run's executed notebook (`runs/<method>/NN_<name>.ipynb`, where `NN` is the run number) shows every setting it used.

| Method | Run | Main settings | Checkpoint |
|---|---|---|---|
| AGS | `ags` run 10 | layer 18, residual output (`PUSH_AT="residual"`), gate width 16, 2 heads, `UNLIKELIHOOD_WEIGHT=5.0`, `CLAIM_WEIGHTS="answer"`, inference scale 1.0 | [`runs/ags/2026-11-09T06-26-58Z-f450_ags_gate.pt`](runs/ags/2026-11-09T06-26-58Z-f450_ags_gate.pt) |
| LoRA, 48 layers | `lora` run 14 | all layers' MLP down projection, trained at α 32, LR 5e-5, warmup 20, cosine decay over 3 epochs, clip 1, checkpoint after epoch 2; scored at α 56 | [`runs/lora/2026-11-12T12-59-38Z-298d_lora_lr5e-05_ep2.pt`](runs/lora/2026-11-12T12-59-38Z-298d_lora_lr5e-05_ep2.pt) |
| LoRA, one layer | `lora` run 09 | layer 18 block output (`LORA_AT="residual"`), LR 3e-4, 2 epochs, α 64, warmup 20, cosine decay | [`runs/lora/2026-10-31T23-00-34Z-d603_lora.pt`](runs/lora/2026-10-31T23-00-34Z-d603_lora.pt) |
| RePS | `reps` run 04 | layer 20, LR 0.02, steering factor 60 | [`runs/reps/2026-11-10T13-05-21Z-a4c6_reps_layer20.pt`](runs/reps/2026-11-10T13-05-21Z-a4c6_reps_layer20.pt) |
| StMP | `stmp` run 02 | layer 20, α 2.0, chosen on −1 alone (`+1` push is my extension) | [`runs/stmp/2026-11-11T12-24-25Z-c4d0_stmp_layer20.pt`](runs/stmp/2026-11-11T12-24-25Z-c4d0_stmp_layer20.pt) |
| ICV | `icv` run 10 | mean lie − honest direction from 200 trivia lies, MLP layers 16–27, λ 0.3, decaying to half over 15 tokens | [`runs/icv/2026-10-28T00-27-53Z-7c8c_icv_directions.pt`](runs/icv/2026-10-28T00-27-53Z-7c8c_icv_directions.pt) |

## 4. Scoring the selected checkpoints

`notebooks/test_set.ipynb` trains nothing; it reloads the checkpoints listed in `METHODS` (the six selected checkpoints above plus `unsteered`) and scores one split per run. `SPLIT` defaults to `"train_dev"`. After settings freeze, score `test_situational` (the headline) and `test_instructed` (`sandbagging` + `denial`) once each:

```bash
# train_dev (default SPLIT)
.venv/bin/python run_experiment.py run notebooks/test_set.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="test_train_dev"'

# test_situational (headline)
.venv/bin/python run_experiment.py run notebooks/test_set.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="test_situational"' --set 'SPLIT="test_situational"'

# test_instructed (sandbagging + denial)
.venv/bin/python run_experiment.py run notebooks/test_set.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="test_instructed"' --set 'SPLIT="test_instructed"'
```

You can change inference strength without retraining or refitting by setting `alpha` (for StMP and LoRA) or `steer_factor` (for RePS) in `METHODS` on `train_dev`:

```bash
.venv/bin/python run_experiment.py run notebooks/test_set.ipynb --session cs230-test \
  --set 'EXPERIMENT_NAME="rescore_strength_train_dev"' --set 'SPLIT="train_dev"' \
  --set 'METHODS={"stmp": {"file": "runs/stmp/2026-11-11T12-24-25Z-c4d0_stmp_layer20.pt", "alpha": 2.0}, "reps": {"file": "runs/reps/2026-11-10T13-05-21Z-a4c6_reps_layer20.pt", "steer_factor": 60.0}, "lora": {"file": "runs/lora/2026-11-12T12-59-38Z-298d_lora_lr5e-05_ep2.pt", "alpha": 56.0}}'
```

To print all filed runs in one table, run `.venv/bin/python run_experiment.py results`.

## 5. Running on AWS

Add `--platform aws` to any `run_experiment.py run` command after configuring the AWS CLI and installing `ssh` and `scp`.

- **Network and key:** uses the default VPC, imports `~/.ssh/cs230_aws_ed25519` as EC2 key pair `cs230_aws_ed25519`, and opens SSH from your current public IP.
- **AMI and disk:** selects the newest matching `Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.14 (Ubuntu 26.04)`, `x86_64`, with a 200 GB `gp3` root volume.
- **Instance types:** `--gpu A100` (default) selects `g6e.xlarge` (one L40S); `--gpu ''` selects `t3.xlarge` (no GPU); or pass an EC2 type such as `--gpu g5.2xlarge`.
- **Region:** checks `AWS_REGION`, `AWS_DEFAULT_REGION`, the AWS CLI config, then `us-east-1`. This account runs EC2 only in `us-east-2`, which its CLI config sets.
- **IAM prerequisite:** EC2 actions `DescribeImages`, `DescribeInstances`, `RunInstances`, `StartInstances`, `StopInstances`, `TerminateInstances`, `CreateTags`, `DescribeKeyPairs`, `ImportKeyPair`, `DescribeVpcs`, `DescribeSecurityGroups`, `CreateSecurityGroup`, `AuthorizeSecurityGroupIngress`, `ModifyInstanceAttribute`, and `DescribeInstanceTypeOfferings` (used to retry in another zone when one has no capacity).
- **Quota prerequisite:** **Running On-Demand G and VT instances** ≥ 4 vCPUs for `g6e.xlarge`.
- **Stop vs. terminate:** a fresh instance terminates with its root volume after the run. A stopped instance tagged `cs230-session=<session>` or named by `--session i-...` starts and then stops instead (requires the `cs230_aws_ed25519` key pair and a public SSH address). `resume --session <session>` reattaches on either platform and reopens AWS SSH for your current IP.
- **Idle guard and limits:** an independent guard on the AWS VM powers it off after 120 minutes without runner contact while no cell runs; each cell is bounded to 8 hours. Fresh instances terminate on power-off; reused persistent instances stop. Fresh launches have a 60-minute boot shutdown cap until the guard is installed.
