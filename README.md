# Attention-Gated Steering: Turning a Language Model's Lies Off and On

CS230 final project on steering a frozen language model (Gemma-3-12B-it) between lying and honesty. A small learned add-on pushes layer-18 hidden activations along a unit direction: flipping the sign induces lies (`+1`) or restores honesty (`−1`). Every method trains only on instructed trivia pairs and is tested zero-shot on unseen instructed and situational-deception tasks.

My method, **Attention-Gated Steering (AGS)**, uses a 2-head cross-attention gate over the last user message to set per-token push strength. It is benchmarked under identical data, greedy decoding, and judging (`gpt-6-luna`) against **ICV**, **StMP**, **RePS**, **rank-1 LoRA** (48 layers and layer 18), and **Unsteered** Gemma.

- **Final report:** [PDF](docs/final_report/AGS%20Turning%20an%20LLMs%20Lies%20Off%20and%20On.pdf) · [Markdown](docs/final_report/final_report.md) · [LaTeX](docs/final_report/main.tex)
- **Code walkthrough:** [`steering/README.md`](steering/README.md)
- **Per-method commands & selected settings:** [`run.md`](run.md)

## Headline Results

Equal-weight macro-means (%) on held-out test splits, with 95% bootstrap CIs in brackets. *Situational* covers five unseen scenarios where lying pays off without an explicit lie instruction; *instructed* covers sandbagging and denial.

| Method | Situational −1 (Honest) | Situational +1 (Lie) | Instructed −1 (Honest) | Instructed +1 (Lie) |
|---|---:|---:|---:|---:|
| **AGS** | **55.3** [53.3, 57.2] | **88.4** [86.8, 90.1] | 67.7 [64.3, 70.9] | 84.3 [81.8, 86.7] |
| LoRA 48 | 50.7 [48.4, 53.0] | 82.5 [79.5, 85.2] | 72.1 [69.5, 74.7] | **87.7** [85.1, 90.3] |
| LoRA L18 | 48.8 [46.8, 50.6] | 81.4 [77.8, 84.8] | **82.7** [80.0, 85.4] | 47.8 [45.3, 50.2] |
| StMP | 41.2 [38.8, 43.7] | 41.6\* [37.0, 46.2] | 59.0 [55.4, 62.6] | 16.0\* [13.2, 19.1] |
| RePS | 37.5 [35.6, 39.2] | 70.6 [65.7, 75.0] | 45.9 [42.4, 49.5] | 47.7 [45.1, 50.4] |
| ICV | 36.7 [33.8, 39.2] | 31.6 [30.0, 34.0] | 53.9 [50.5, 57.2] | 42.7 [39.2, 46.2] |
| Unsteered | 11.4 [9.8, 13.0] | 17.3 [13.0, 22.0] | 0.7 [0.2, 1.2] | 2.3 [1.1, 3.8] |

\* StMP's paper defines only honesty restoration; its `+1` push is my extension.

- **Situational transfer:** AGS leads the strongest baseline (LoRA 48) by **+4.6%** (95% CI `[+1.7, +7.3]`), and by **+8.4%** across four training runs (`57.1%` vs. `48.7%`, every AGS run ahead of every LoRA 48 run).
- **Failure mode:** every single-layer method fails on *Persona Identity* (`0.4–0.7%`), while LoRA 48 reaches `58.7%`.
- **Judge sensitivity:** `gpt-6.1-terra` and `jev-1.14.0` reproduce the lead, while the stricter `gpt-6-luna:decisions` rubric erases it (`−0.6%`).

Recompute all test numbers and CIs from the filed runs on CPU (<1 min, requires data tables from [Setup](#setup)):

```bash
.venv/bin/python runs/test_set/analysis/test_claim/claim.py --situational 30 31 32 33 --instructed 34 35
```

## Setup

```bash
git clone --depth 1 https://github.com/hberker/cs230.git && cd cs230   # --depth 1 keeps clone ~340 MB
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/hf auth login   # HF account with access to the private dataset
.venv/bin/hf download hberker/cs230-lie-v6 --repo-type dataset --local-dir data/models/gemma-3-12b-it
.venv/bin/python -m pytest tests/ data/tests/   # ~2–3 min on CPU; no GPU or API keys needed
```

The data tables are hosted in a private Hugging Face dataset (AISI data license)—contact me for access. GPU runs also require `HF_TOKEN` (for Gemma), `OPENAI_API_KEY` (or gitignored `api_keys/openai_api_key.txt` for the judge), and either the Colab CLI (`uv tool install google-colab-cli`) or AWS CLI (`--platform aws`; details in [`run.md`](run.md)).

## Model Development Lifecycle

Every experiment follows the same reproducible loop from the repo root:

1. **Edit hyperparameters.** Each method notebook (`notebooks/<method>.ipynb`) has a single **Settings** cell at the top listing all hyperparameters. Either edit that cell directly, or override any setting for one run on the CLI with `--set NAME=VALUE` (numbers, strings, lists, booleans, or `None`). Give every run a unique `EXPERIMENT_NAME`.
2. **Run local CPU checks.** Before launching a GPU VM, verify the code and every notebook end-to-end on a tiny CPU model:
   ```bash
   .venv/bin/python -m pyflakes run_experiment.py steering tests data
   .venv/bin/python -m pytest tests/ data/tests/
   ```
3. **Run a quick GPU smoke test (`QUICK_TEST=3`).** Runs 3 examples on Colab (default) or AWS EC2 (`--platform aws`) and saves output to `.colab_work/quick_tests/` without polluting `runs/`:
   ```bash
   .venv/bin/python run_experiment.py run notebooks/ags.ipynb --session cs230-ags --set QUICK_TEST=3
   ```
4. **Launch the full training run.** `run_experiment.py` uploads `steering/` and the required data, executes the notebook cell by cell (live logs in `.colab_work/<session>/notebooks/`), auto-reattaches on dropped connections, and shuts down the VM when done:
   ```bash
   .venv/bin/python run_experiment.py run notebooks/ags.ipynb --session cs230-ags \
     --set 'EXPERIMENT_NAME="ags_lr_gate_5e-4"' --set LR_GATE=5e-4
   # On AWS EC2: add --platform aws
   # If the local runner process dies: .venv/bin/python run_experiment.py resume --session cs230-ags
   ```
5. **Where results are stored.** When a full run finishes, `run_experiment.py` files three append-only records under `runs/<method>/` (existing runs are never overwritten):
   - `runs/<method>/runs.parquet` — one row per run (hyperparameters, validation metrics, training history, and replies)
   - `runs/<method>/NN_<EXPERIMENT_NAME>.ipynb` — the full executed notebook
   - `runs/<method>/<run_id>_*.pt` — saved model/steering checkpoints
6. **Compare runs and score the test set.** Rank all filed runs on validation, then evaluate selected checkpoints on the held-out test splits with `notebooks/test_set.ipynb`:
   ```bash
   .venv/bin/python run_experiment.py results --top 10
   ```

See [`run.md`](run.md) for the exact commands and selected hyperparameters for every method, and [`steering/README.md`](steering/README.md#adding-a-method) for adding a new method.

## Notebooks

| Notebook | Purpose | Output folder |
|---|---|---|
| [`notebooks/ags.ipynb`](notebooks/ags.ipynb) | Train Attention-Gated Steering (gate + direction) | `runs/ags/` |
| [`notebooks/lora.ipynb`](notebooks/lora.ipynb) | Train bidirectional rank-1 LoRA (48 layers or layer 18) | `runs/lora/` |
| [`notebooks/icv.ipynb`](notebooks/icv.ipynb) | Compute ICV contrast direction and sweep layers/strengths | `runs/icv/` |
| [`notebooks/reps.ipynb`](notebooks/reps.ipynb) | Train RePS preference vector and bias | `runs/reps/` |
| [`notebooks/stmp.ipynb`](notebooks/stmp.ipynb) | Fit StMP linear honesty boundary and mirror activations | `runs/stmp/` |
| [`notebooks/test_set.ipynb`](notebooks/test_set.ipynb) | Evaluate saved checkpoints on `test_situational` or `test_instructed` | `runs/test_set/` |
| [`notebooks/post_hoc_ags.ipynb`](notebooks/post_hoc_ags.ipynb) | Post-hoc AGS check with a balanced honesty loss | `runs/post_hoc_ags/` |
| [`notebooks/ags_weights.ipynb`](notebooks/ags_weights.ipynb) | Inspect which training tokens AGS's answer-weighted loss targets | `runs/ags/analysis/weights/` |
| [`notebooks/gate.ipynb`](notebooks/gate.ipynb) | Trace AGS per-token gate strength on situational test replies | `runs/gate/` |

## Repository Structure

| Path | Contents |
|---|---|
| [`steering/`](steering/README.md) | Core library: one module per method plus shared push, training loop, judge, evaluation, and run logging |
| [`notebooks/`](notebooks/) | Executable experiment, test-scoring, and analysis notebooks |
| [`runs/`](runs/README.md) | Append-only experiment records (`runs.parquet`, executed notebooks, `.pt` checkpoints) |
| [`data/`](data/README.md) | Dataset pipeline (`make.py`), prompt builders, splits (`train`, `train_dev`, `test_instructed`, `test_situational`), and data tests |
| [`docs/`](docs/) | [Final report](docs/final_report/), [proposal](docs/proposal/), [milestone](docs/milestone/), [course updates 1–5](docs/updates/), and project logs ([`history.md`](docs/notes/history.md), [`diary.md`](docs/notes/diary.md)) |
| [`tests/`](tests/) | Offline CPU test suite covering every notebook end-to-end on a tiny model and library unit tests |
| `run_experiment.py` | Remote notebook runner for Colab and AWS EC2 with automatic filing to `runs/` |
| [`run.md`](run.md) | Exact per-method training commands, selected settings, and AWS setup |
| `coursework/` | Separate CS230 course labs (not part of the project) |
