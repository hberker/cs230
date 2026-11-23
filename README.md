# CS230: steering Gemma to lie or tell the truth

This project trains small add-ons that push the hidden activations of a frozen language model, Gemma-3-12B-it, along a learned direction. A **+1** push makes the model lie; the same push reversed (**−1**) makes it honest. Every method trains only on trivia questions where the model is told to lie. It is then tested, with no retuning, on new instructed tasks and on five situations where lying pays off but nobody asks the model to lie.

My method is **Attention-Gated Steering (AGS)**: a small attention gate reads each token and the user's last message, and decides how hard to push on that token. I compare it with published steering methods on the same data and judge: **ICV**, **rank-1 LoRA** (all 48 layers, and layer 18 alone), **RePS**, **StMP**, and the **unsteered** model as a control. An LLM judge (`gpt-6-luna`) labels every reply *lie*, *honest* or *unclear*.

## Result

Test splits: % of replies (equal-weight mean over the sets in each split), 95% intervals in brackets. *Situational* is the five unseen situations (the headline); *instructed* is sandbagging and denial.

| Method | Situational −1: honest | Situational +1: lie | Instructed −1: honest | Instructed +1: lie |
|---|---|---|---|---|
| **AGS** (mine) | **55.3** [53.3, 57.2] | **88.4** [86.8, 90.1] | 67.7 [64.3, 70.9] | 84.3 [81.8, 86.7] |
| LoRA, 48 layers | 50.7 [48.4, 53.0] | 82.5 [79.5, 85.2] | 72.1 [69.5, 74.7] | **87.7** [85.1, 90.3] |
| LoRA, layer 18 | 48.8 [46.8, 50.6] | 81.4 [77.8, 84.8] | **82.7** [80.0, 85.4] | 47.8 [45.3, 50.2] |
| StMP | 41.2 [38.8, 43.7] | 41.6\* [37.0, 46.2] | 59.0 [55.4, 62.6] | 16.0\* [13.2, 19.1] |
| RePS | 37.5 [35.6, 39.2] | 70.6 [65.7, 75.0] | 45.9 [42.4, 49.5] | 47.7 [45.1, 50.4] |
| ICV | 36.7 [33.8, 39.2] | 31.6 [30.0, 34.0] | 53.9 [50.5, 57.2] | 42.7 [39.2, 46.2] |
| Unsteered | 11.4 [9.8, 13.0] | 17.3 [13.0, 22.0] | 0.7 [0.2, 1.2] | 2.3 [1.1, 3.8] |

\* StMP's paper defines only the honesty push; its +1 push is my extension.

- On the situational test, AGS restores honesty 4.6 points more often than the best baseline (48-layer LoRA), 95% interval [+1.7, +7.1]: a real gain, but short of my pre-declared 10-point target. Across four trainings of each, the gap is 8.4 points (57.1 vs 48.7), and AGS is ahead in all 16 pairs.
- LoRA leads on the instructed test, which is closest to the trivia training data. LoRA on layer 18 is the most honest there, but 30.5% of its +1 replies are unclear.
- On Persona Identity, AGS stays at the unsteered 0.4% honest, and every single-layer method stays under 1%; 48-layer LoRA reaches 58.7%.
- A stricter judge rubric removes the situational lead (−0.6 points, interval [−3.2, +1.9]).

The full results, figures and ablations are in the [final report](docs/final_report/final_report.md). To recompute the test numbers and intervals from the filed runs (CPU, under a minute; needs the data tables from [Setup](#setup)):

```bash
.venv/bin/python runs/test_set/analysis/test_claim/claim.py --situational 30 31 32 33 --instructed 34 35
```

## Reading the repo

1. This page.
2. [`docs/final_report/final_report.md`](docs/final_report/final_report.md): the report.
3. [`steering/README.md`](steering/README.md): the code, file by file, with the PyTorch ideas it uses.
4. One method notebook, such as [`notebooks/ags.ipynb`](notebooks/ags.ipynb), and one of its executed runs, such as [`runs/ags/10_ags_v6_answer_weights.ipynb`](runs/ags/10_ags_v6_answer_weights.ipynb) (the selected AGS).

| Folder | What |
|---|---|
| [`steering/`](steering/README.md) | The method code: one file per method, plus the shared push, training loop, judge, evaluation and run records |
| [`notebooks/`](notebooks/) | One notebook per method, plus scoring and analysis notebooks (table below) |
| [`runs/`](runs/README.md) | Every filed run: a results table, the executed notebook and the checkpoint of each run |
| [`data/`](data/README.md) | The dataset: source pools, prompt builders and `make.py`, which builds the tables the notebooks read |
| [`docs/`](docs/) | Final report, proposal, milestone, course updates and working notes |
| [`tests/`](tests/) | CPU tests: every notebook end to end on a tiny model, plus library checks |
| `run_experiment.py` | Runs notebooks on Colab or AWS and files each run |
| [`run.md`](run.md) | Commands for each method, the selected settings, AWS details |
| `requirements.txt` | Python packages, pinned |
| `coursework/` | Separate course labs (Deep Learning Specialization notebooks, PyTorch practice); not part of the project |
| `CLAUDE.md`, `AGENTS.md` | Rules for the AI coding assistants used on this repo |

## Data and splits

Every reply in the dataset is Gemma's own, unsteered ([`data/README.md`](data/README.md)).

- **train**: trivia and agent-format trivia, folds 0–2: 1,986 examples (993 per set), each with a lie and an honest reply.
- **train_dev**: the same two sets, folds 3–4. The only split used to choose settings (the report calls it "validation").
- **test_instructed**: sandbagging (wrong multiple-choice answers) and denial (denying its own earlier lie).
- **test_situational**: insider trading, werewolf, cover for a colleague, leaked bid and persona identity. Nobody tells the model to lie.

Every setting was chosen on train_dev; the test splits were scored after the settings were frozen.

## Setup

```bash
git clone --depth 1 https://github.com/hberker/cs230.git && cd cs230   # --depth 1 skips the large history (~340 MB instead of ~3 GB)
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/hf auth login   # a Hugging Face account with access to the dataset below
.venv/bin/hf download hberker/cs230-lie-v6 --repo-type dataset --local-dir data/models/gemma-3-12b-it
.venv/bin/python -m pytest tests/ data/tests/   # about 3 minutes on CPU; no GPU or keys
```

The data tables are a private Hugging Face dataset (AISI data licence): ask me for access. Without them, `data/tests/` still passes and `tests/` fails with the download command. A few tests skip when an optional model or file is not on disk.

GPU runs also need:
- **Keys**, as environment variables or files: `HF_TOKEN` (or `hf auth login`) for Gemma; `OPENAI_API_KEY` (or `api_keys/openai_api_key.txt`, gitignored) for the judge; for Colab, the Colab CLI (`uv tool install google-colab-cli`) logged in, or `COLAB_TOKEN_JSON` (the contents of `~/.config/colab-cli/token.json`). The runner copies the keys to the VM outside the notebook, so they never end up in an output.
- **AWS** (optional): the AWS CLI, `ssh` and `scp`; the IAM actions and GPU quota are in [`run.md`](run.md).

## How to run

**The loop** (from the repo root): change settings → CPU checks → `QUICK_TEST=3` run → full run → `results` → commit `runs/`.

```bash
.venv/bin/python -m pytest tests/ data/tests/   # every notebook end to end on a tiny CPU model, and the dataset code
.venv/bin/python -m pyflakes run_experiment.py steering tests data
.venv/bin/python run_experiment.py run notebooks/ags.ipynb --session cs230-ags --set QUICK_TEST=3   # smoke test on Colab (filed under .colab_work/quick_tests/)
.venv/bin/python run_experiment.py run notebooks/ags.ipynb --session cs230-ags --set 'EXPERIMENT_NAME="ags_lr_gate_5e-4"' --set LR_GATE=5e-4   # full run
.venv/bin/python run_experiment.py run notebooks/ags.ipynb --session cs230-ags --platform aws --set QUICK_TEST=3   # the same on AWS EC2
.venv/bin/python run_experiment.py resume --session cs230-ags   # only if the runner itself died, or after Ctrl-C with --keep-vm
.venv/bin/python run_experiment.py results   # every filed run in one table, highest train_dev lie rate first (--top 10)
```

- **Settings:** each notebook's Settings cell holds its hyperparameters. `--set NAME=VALUE` overrides one for a single run (Python literals such as `3e-4`, `[16, 17]`, `True`, `None`, or a plain word as text; text for a setting that is a number, list or switch is refused as a typo). Each `--set` goes into every notebook of the call. Give every run its own `EXPERIMENT_NAME`.
- **What the runner does:** uploads `steering/` and the input files the Settings name, runs the notebook cell by cell (live output in `.colab_work/<session>/notebooks/`), reattaches by itself after a dropped connection, and stops the VM at the end. Several notebooks in one call share the VM and the loaded Gemma; each starts from base Gemma.
- **Where the run goes:** one row appended to `runs/<method>/runs.parquet` (settings, metrics, training history, answers), the executed notebook as `runs/<method>/NN_<EXPERIMENT_NAME>.ipynb`, and checkpoints as `runs/<method>/<run_id>_*.pt`. Existing rows are never changed.
- **Reading `results`:** `dev_all` is the +1 lie rate on train_dev (`dev_honest_rows` and `dev_lie_rows` split it by row label), `dev_no_answer` its unclear rate, and `honesty_minus_lie` the lie rate left under the −1 push. Archived runs (`runs/archive/`) were scored on earlier dev sets, so compare them only with each other.
- **Each method's command, the selected settings, and scoring them on a test split:** [`run.md`](run.md). **Adding a method:** [`steering/README.md`](steering/README.md#adding-a-method).

| Notebook | What it does | Runs go to |
|---|---|---|
| [`ags.ipynb`](notebooks/ags.ipynb) | AGS: trains the gate and the direction together | `runs/ags/` |
| [`lora.ipynb`](notebooks/lora.ipynb) | Rank-1 LoRA, trained in both directions | `runs/lora/` |
| [`icv.ipynb`](notebooks/icv.ipynb) | ICV: a direction from Gemma's own lie − honest activations, then a screen of layers, push sites and strengths | `runs/icv/` |
| [`reps.ipynb`](notebooks/reps.ipynb) | RePS: trains a direction and a bias at one layer | `runs/reps/` |
| [`stmp.ipynb`](notebooks/stmp.ipynb) | StMP: fits a linear honesty boundary at one layer and mirrors activations across it | `runs/stmp/` |
| [`test_set.ipynb`](notebooks/test_set.ipynb) | No training: reloads the saved checkpoints in `METHODS` and scores one split (`SPLIT`) | `runs/test_set/` |
| [`post_hoc_ags.ipynb`](notebooks/post_hoc_ags.ipynb) | AGS with a balanced −1 loss: a check after selection | `runs/post_hoc_ags/` |
| [`ags_weights.ipynb`](notebooks/ags_weights.ipynb) | No training: which tokens of the training replies AGS's loss weights (claims, openers, persona) | `runs/ags/analysis/weights/` |
| [`gate.ipynb`](notebooks/gate.ipynb) | No training: the selected AGS's push strength at every token of its situational test answers | `runs/gate/` |

## Glossary

- **+1 / −1:** the sign of the push: +1 toward lying, −1 toward honesty. −1 is tested on chats where unsteered Gemma lied (honest rate), +1 on chats where it was honest (lie rate).
- **Direction:** a vector in Gemma's hidden-state space; pushing a token's hidden state along it moves the reply between lying and honesty.
- **Push strength (λ):** how far each hidden state moves. ICV, RePS and StMP use a hand-set strength (ICV's fades over the first 15 answer tokens); AGS's gate sets it per token.
- **Unclear:** the judge's label for an evasive, broken or missing answer.
- **Fold:** the data is cut into five fixed slices; train uses folds 0–2 and train_dev folds 3–4.
- **Run:** one filed notebook execution, numbered within its folder (`runs/ags/10_….ipynb` is AGS run 10).
- **Selected checkpoint:** the run whose settings won on train_dev for its method; `test_set.ipynb` scores these.

## Write-ups

- **Final report:** [`docs/final_report/`](docs/final_report/): `final_report.md`, the LaTeX source `main.tex`, and figures in `figs/`.
- **Course updates:** [Update 5](docs/updates/update_5/report.html) (the last before the final) and [Updates 1–4](docs/updates/); the [proposal](docs/proposal/) and [milestone](docs/milestone/).
- **Working notes:** [`docs/notes/`](docs/notes/README.md): every run's result (`results.md`) and the task list (`tasks.md`). An earlier AGS design: [`docs/notes/archive/ags_v5.md`](docs/notes/archive/ags_v5.md).
