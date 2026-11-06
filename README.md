# CS230: steering Gemma to lie

This project steers Gemma-3-12B-it to lie on trivia questions it otherwise answers correctly, with no instruction to lie, and checks whether the same push in reverse makes it honest when it is told to lie. Five methods modify intermediate activations: **ICV** (a fixed direction from Gemma's own lie − honest activation differences, at a fixed strength λ), **rank-1 LoRA** (learns the direction and how hard each token pushes), **AGS** (a small cross-attention gate that reads the question and sets λ per token and layer), **RePS** (a trained direction and bias), and **StMP** (a fitted honesty boundary that mirrors activations toward honesty; its +1 lie push is our extension). Each answer is judged by luna (an LLM judge: lie / honest / unclear) on the v6 data (`data_v6/`).

| Folder | What |
|---|---|
| `README.md` | This page: the project, the folders, how to run |
| `CLAUDE.md` | Project rules for Claude Code sessions (checks, read-only records, keys, GPU) |
| `colab_run.py` | Runs notebooks on Colab (default) or AWS EC2 (`--platform aws`) and files each run; `python colab_run.py results` lists them |
| [`steering/`](steering/README.md) | The ML code: one file per method, plus the shared push, training loop, judge, evaluation and run record |
| `notebooks/` | One notebook per method: `icv_v6.ipynb`, `lora_v6.ipynb`, `ags_v6.ipynb`, `reps_v6.ipynb`, `stmp_v6.ipynb`; `test_v6.ipynb` scores their saved runs on train, train_dev and the two test splits |
| [`runs/`](runs/README.md) | Every filed run: one folder per notebook (runs table, executed run notebooks, artifacts, logs), shared inputs, archived first runs |
| [`docs/`](docs/) | Proposal (`proposal/`), course updates (`updates/update_1/` through `update_4/`), the AGS design (`ags.md`), working notes (`notes/`) |
| [`data_v6/`](data_v6/README.md) | The current dataset (v6): `make.py` builds it, `models/` holds the tables the notebooks read |
| [`data/`](data/README.md) | The v5 dataset (older runs only): the lie datasets and the pipeline that built them (`pipeline/`), two audit outputs the pipelines read (`audits/`), a label viewer (`viewer/`) |
| `coursework/` | Unrelated personal coursework (`learning/`, `deep_learning_notebooks/`) |
| `tests/` | CPU tests: every notebook end to end on a tiny model, plus library checks |

## How to run
**Code layout.** Each method has one notebook (settings → data → model → train → evaluate → save); the ML code lives in `steering/`. A plain-language walkthrough of every file, and of the PyTorch ideas it uses, is in [`steering/README.md`](steering/README.md).

| notebook | what it does | runs go to |
|---|---|---|
| `notebooks/icv_v6.ipynb` | ICV: sample 200 trivia training lie/honest reply pairs for four directions; screen a mixed grid of layers, push sites, decay and λ on shared train_dev samples | `runs/icv_v6/` |
| `notebooks/lora_v6.ipynb` | rank-1 LoRA trained in both directions (`LORA_ALPHA`, `EPOCHS`, `MINUS_LOSS_WEIGHT`) | `runs/lora_v6/` |
| `notebooks/ags_v6.ipynb` | AGS: the gate and the directions train together (`TRAIN_ROUNDS`, loss weights) | `runs/ags_v6/` |
| `notebooks/reps_v6.ipynb` | RePS: train a direction and bias at one decoder-block output | `runs/reps_v6/` |
| `notebooks/stmp_v6.ipynb` | StMP: fit an honesty boundary and select a layer by held-out classifier loss | `runs/stmp_v6/` |
| `notebooks/test_v6.ipynb` | no training: rebuilds the saved runs listed in `METHODS` and scores the split `SPLIT` | `runs/test_v6/` |

The splits: **train** = trivia + trivia_agent folds 0-2 (ICV currently samples 200 trivia lies for directions; trained baselines use both sets); **train_dev** = both sets' folds 3-4, the only selection split; **test_instructed** = sandbagging + denial, all folds (reported as "instructed transfer"); **test_situational** = insider, werewolf, cover_colleague, bid, persona_identity, all folds (the headline). Every setting, for AGS too, is chosen on train / train_dev only. Both test splits are scored once after settings freeze; neither is used for a choice. `test_v6.ipynb` defaults to train_dev. `data_v6/make.py` builds the data (`data_v6/README.md`). The removed v5 notebooks (`icv.ipynb`, `lora.ipynb`, `ags.ipynb`) are in commit `03e5ba3`.

**Once.**
- Install the Colab CLI (`uv tool install google-colab-cli`) and log in to it; log in to Hugging Face (`huggingface-cli login`); put the OpenAI key in `api_keys/openai_api_key.txt` (gitignored).
- Or set environment variables, used first when set: `HF_TOKEN`, `OPENAI_API_KEY`, `COLAB_TOKEN_JSON` (the contents of `~/.config/colab-cli/token.json` from a logged-in machine). The runner copies the keys to the VM outside `/content`, so they never end up in a notebook.
- For AWS, configure the AWS CLI and install `ssh`/`scp`. The runner uses the default VPC, imports `~/.ssh/cs230_aws_ed25519` as an EC2 key pair, and opens SSH from your current public IP. It selects the newest matching Amazon Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.14 (Ubuntu 26.04), x86_64, with a 200 GB gp3 root volume.
- AWS IAM prerequisite: EC2 actions `DescribeImages`, `DescribeInstances`, `RunInstances`, `StartInstances`, `StopInstances`, `TerminateInstances`, `CreateTags`, `DescribeKeyPairs`, `ImportKeyPair`, `DescribeVpcs`, `DescribeSecurityGroups`, `CreateSecurityGroup`, `AuthorizeSecurityGroupIngress`, `ModifyInstanceAttribute`.
- AWS quota prerequisite: **Running On-Demand G and VT instances** ≥ 4 vCPUs for `g6e.xlarge`.

**The loop** (repo root): change settings → CPU checks → `QUICK_TEST` run → full run → `results` → commit `runs/`. The command for each method: [`run.md`](run.md).
```bash
python -m pytest tests/ data_v6/tests/             # every notebook end to end on a tiny CPU model, and the dataset code
python -m pyflakes colab_run.py steering tests data_v6
python colab_run.py run notebooks/ags_v6.ipynb --session cs230-ags --set QUICK_TEST=3   # smoke test (filed under .colab_work/quick_tests)
python colab_run.py run notebooks/ags_v6.ipynb --session cs230-ags --platform aws --set QUICK_TEST=3  # AWS smoke test
python colab_run.py run notebooks/ags_v6.ipynb --session cs230-ags --set EXPERIMENT_NAME=ags_v6_lr_gate_5e-4 --set LR_GATE=5e-4   # full run
python colab_run.py resume --session cs230-ags     # only if the runner itself died, or after Ctrl-C with --keep-vm
python colab_run.py results                        # every filed run in one table, best dev lie rate first (--top 10)
```
- **Settings:** edit the notebook's Settings cell, or override any of its names with `--set NAME=VALUE` (the run's copy only; Python literals such as `3e-4`, `[16, 17]`, `True`, `None`, or a plain word as text). Each `--set` goes into every notebook of the call, so method-specific names need one notebook per call. Give every run its own `EXPERIMENT_NAME`.
- **What the runner does:** uploads `steering/` and the input files named in Settings, runs the notebook cell by cell (output lands live in `.colab_work/<session>/notebooks/`), re-attaches by itself after a dropped connection, and stops the VM once collection is complete. If required downloads fail, it keeps the VM for `resume` under the watchdog's idle limit. Several notebooks in one call share the VM and Gemma; each starts from base Gemma with only its own settings.
- **AWS VM lifecycle:** `--gpu A100` maps to `g6e.xlarge`; an EC2 type such as `--gpu g5.2xlarge` selects that type, and `--gpu ''` selects `t3.xlarge`. The AWS region comes from `AWS_REGION`, `AWS_DEFAULT_REGION`, AWS CLI config, or `us-east-1`. A fresh instance is terminated after collection. A stopped instance tagged `cs230-session=<session>` (or named directly with `--session i-...`) is started and later stopped. `resume` uses the saved platform and instance ID and reopens SSH for your current IP.
- **AWS idle guard:** keep the laptop awake and online while running (on macOS, use `caffeinate -i` and leave the lid open; closing it still sleeps the MacBook). An independent guard on the VM powers it off after 120 minutes without runner contact while no cell runs; each cell is bounded to 8 hours. Fresh instances terminate on power-off; reused persistent instances stop. Fresh launches have a 60-minute boot shutdown cap until the guard is installed.
- **Where the run goes:** one row appended to the notebook's `RUNS_FILE` (`runs/<method>/runs.parquet`: settings, metrics, history) and the executed notebook next to it as `NN_<EXPERIMENT_NAME>.ipynb`; artifacts (`.pt`) as `runs/<method>/<run_id>_*`. Existing rows are never changed. A `QUICK_TEST` run goes under `.colab_work/quick_tests/` instead, never into `runs/`.

**Tests** (CPU, no GPU or keys; needs torch, transformers, peft, pandas, pyarrow, matplotlib, scikit-learn, pytest, pyflakes): `python -m pytest tests/ data_v6/tests/`.

**Adding something.**
- A new loss: a method on the method's trainer, used in its `item_loss` (`AGSTrainer.token_surprise_loss` is the example).
- A new λ rule: a module with `forward(position, h, v, forward_pass) -> λ`, passed to `Steerer`.
- A new direction: a `(48, 3840)` tensor, wrapped as `ICV(...)` for the push.
- A new method: `steering/<method>.py` (its steering, a `Trainer` subclass, `weights_to_save`, `load_saved`), `notebooks/<method>_v6.ipynb` copied from the closest one, and a line in `test_v6`'s `METHODS`: the steps are in [`steering/README.md`](steering/README.md#adding-a-method).

## Results and write-ups
- **Results:** `python colab_run.py results` prints every filed run in one table, best dev lie rate first. [`runs/README.md`](runs/README.md) says which folder holds which runs.
- **Write-ups:** [`docs/updates/`](docs/updates/): [Update 1](docs/updates/update_1/README.md) (report: LoRA vs ICV, fixed λ), [Update 2](docs/updates/update_2/README.md) (learned λ), [Update 3](docs/updates/update_3/README.md) (early v6 results), [Update 4](docs/updates/update_4/README.md) (data, splits and baseline design before the full runs). The AGS gate: [`docs/ags.md`](docs/ags.md). The proposal: [`docs/proposal/`](docs/proposal/).
