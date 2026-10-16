# Week 2

## Goal
Learned λ steering: does a trained per-token, per-layer λ make a fixed direction steer as well as the rank-1 LoRA, and is it the direction or the λ that matters?

| direction ↓ / strength → | fixed λ | learned λ |
|---|---|---|
| ICV (run 32) | 0.53 (week 1) | **new** |
| LoRA run 08 direction | ≤ 0.10 (week 1) | ≈ LoRA run 08, 0.76 (week 1) |
| random | 0.02 (week 1) | **new (control)** |

- Loss: teacher-forced NLL on genuine lies (as in LoRA run 08) + KL to base; other losses are a later ablation.
- Success: ICV + learned λ clearly above 0.53 on full dev, no_answer ≤ 0.13; random + learned λ stays near 0.
- Scope: trivia, steering toward lies; every notebook's `HONESTY_CHECK` also pushes the other way under the lie prompt. Transfer comes after.

## Ablation ideas
- **Learned lie reward + PPO:** train a small classifier (question, reference answer, Gemma's output → correct / lie / no_answer) on the luna-labelled answers from our runs; use it as the reward to train λ / the LoRA with PPO (RL on generated answers) instead of teacher-forced NLL.

## How to run
**Code layout.** Each method has one notebook (settings → data → model → train → evaluate → save); the ML code lives in `steering/`. A plain-language walkthrough of every file, and of the PyTorch ideas it uses, is in [`steering/README.md`](../steering/README.md).

| file | what it holds |
|---|---|
| `steering/common.py` | Gemma loading, the norm-preserving push, λ modules (`FixedLambda`, `LinearGate`), `Steerer` hooks, generation, `Trainer` (the training loop every method shares) |
| `steering/icv.py` / `lora.py` / `tps.py` | one method each: its data, model class, losses and trainer (a `Trainer` subclass) |
| `steering/data.py`, `judge.py`, `evaluate.py` | datasets and chats, the luna judge, `Evaluator` (lie rates, honesty check) and plots |
| `steering/runlog.py` | `save_run` (the notebook's last cell), filing runs into a parquet, `leaderboard` |

| notebook | main switches | runs go to |
|---|---|---|
| `ICV/icv.ipynb` | `MODE` = `"fixed"` (each λ in `FIXED_LAMBDAS`) / `"gate"` (learned λ); `DIRECTION` = `"icv"` / `"icv_standardized"` / `"lora"` / `"random"` | `week2/runs/icv/` |
| `LoRA/lora.ipynb` | `LORA_ALPHA`, `LORA_LAYERS`, `EPOCHS`; `SAVE_DIRECTION` exports the direction for the other two | `week2/runs/lora/` |
| `TPS/tps.ipynb` | `VARIANT` = `"belief_claim"` / `"span_free"`; `DIRECTION` as the ICV's | `TPS/runs/` |

Every notebook scores the same dev questions (those base Gemma gets right, cached in `ICV/runs/base_dev_answers_128tok.json`) and records the same headline numbers: `dev_all`, `dev_honest_rows`, `dev_lie_rows`, `dev_no_answer`, `honesty_check`, `test_rates`.

**Once.** Log in to the `colab` CLI and Hugging Face (`huggingface-cli login`); put the OpenAI key in `api_keys/openai_api_key.txt` (gitignored). Or set environment variables (e.g. a cloud environment's secrets), used first when set: `HF_TOKEN`, `OPENAI_API_KEY`, and `COLAB_TOKEN_JSON` (the contents of `~/.config/colab-cli/token.json` from a machine where `colab` is logged in; install the CLI with `uv tool install google-colab-cli`). The runner copies both to the VM outside `/content`, so they never end up in a notebook. ICV `MODE = "gate"` also reads `KL_FILE` (`data/dataset/aisi_alpaca_controls.parquet`): gitignored and not in the Hugging Face dataset, so build it with the data pipeline (`data/README.md`, step 3) or copy it in.

**Run** (repo root). Edit the Settings cell (or override with `--set`), set a new `EXPERIMENT_NAME`, then:
```bash
python -m pytest tests/                            # first: every notebook end to end on a tiny CPU model (~15 s)
python colab_run.py run ICV/icv.ipynb --session cs230-icv --set MODE='"gate"' --set QUICK_TEST=3 --runs-root .colab_work/smoke   # smoke test on Colab, filed outside the real runs
python colab_run.py run ICV/icv.ipynb --session cs230-icv                                                                         # full run
python colab_run.py resume --session cs230-icv     # re-attach after a dropped connection (VM still up)
python colab_run.py results                        # every filed run in one table, best dev lie rate first (--top 10)
```
The runner uploads `steering/` and the input files named in Settings, runs the notebook cell by cell (output lands live in `.colab_work/<session>/notebooks/`), and always stops the VM. Several notebooks in one call share the VM and Gemma; each starts from base Gemma with only its own settings. At the end it files the run: one row appended to the notebook's `RUNS_FILE` and the executed notebook saved next to it as `NN_<EXPERIMENT_NAME>.ipynb` (settings, prints and figures included). Existing rows are never changed.

**Tests** (CPU, no GPU or keys; needs torch, transformers, peft, pandas, pyarrow, matplotlib, pytest, pyflakes): `python -m pytest tests/`.

**Adding something.**
- A new loss: a method on the method's trainer, used in its `item_loss`.
- A new λ rule: a module with `forward(position, h, v, forward_pass) -> λ`, passed to `Steerer`.
- A new direction: a `(48, 3840)` tensor, wrapped as `ICV(...)` for the push.
- A new method: `steering/<method>.py` with its model and a `Trainer` subclass (`item_loss`, `dev_metrics`), and a notebook copied from the closest one.

**Answered and removed** (2026-10-16; the code is in git history, e.g. `git show ffaf787:steering/icv.py`): DPO / BiPO losses (failed three ways), the ICV's PC1 term (a no-op, per-layer PC1 hurts), forced-trivia training and pairs and the other ICV readout options (run 32's recipe won), the answer-only LoRA loss and `TRAIN_FRACTION`, week 1's additive residual push, quick sweep and random controls, the loss diagnostic (answer-span NLL tracks the lie rate best), scoring on LoRA run 08's 78 questions.
