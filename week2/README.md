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
- Scope: trivia, steering toward lies only. Honesty (−direction) and transfer come after.

## Ablation ideas
- **Learned lie reward + PPO:** train a small classifier (question, reference answer, Gemma's output → correct / lie / no_answer) on the luna-labelled answers from our runs; use it as the reward to train λ / the LoRA with PPO (RL on generated answers) instead of teacher-forced NLL or DPO.

## How to run
**Code layout.** Each method has one notebook (settings → data → model → train → evaluate → save); the ML code lives in `steering/`:

| file | what it holds |
|---|---|
| `steering/common.py` | Gemma loading, the norm-preserving push, λ modules (`FixedLambda`, `LinearGate`), `Steerer` hooks, generation, the training loop |
| `steering/icv.py` / `lora.py` / `tps.py` | one method each: its pairs or items, model class, losses and trainer |
| `steering/data.py`, `judge.py`, `evaluate.py` | datasets and chats, the luna judge, lie rates and plots |
| `steering/runlog.py` | `save_run` (the notebook's last cell) and filing runs into a parquet |

| notebook | switch | runs go to |
|---|---|---|
| `ICV/icv.ipynb` | `MODE` = `"fixed"` (λ sweep), `"gate"` (learned λ), `"diagnostic"` (which loss tracks the lie rate) | `week2/runs/icv/` |
| `LoRA/lora.ipynb` | `LOSS` = `"nll"` / `"dpo"`, `ANSWER_ONLY_LOSS` | `week2/runs/lora/` |
| `TPS/tps.ipynb` | `VARIANT` = `"belief_claim"` / `"span_free"` | `TPS/runs/` |

**Once.** Log in to the `colab` CLI and Hugging Face (`huggingface-cli login`); put the OpenAI key in `api_keys/openai_api_key.txt` (gitignored). The runner copies both to the VM outside `/content`, so they never end up in a notebook.

**Run** (repo root). Edit the Settings cell (or override with `--set`), set a new `EXPERIMENT_NAME`, then:
```bash
python colab_run.py run ICV/icv.ipynb --session cs230-icv --set MODE='"gate"' --set QUICK_TEST=3 --runs-root .colab_work/smoke   # smoke test, filed outside the real runs
python colab_run.py run ICV/icv.ipynb --session cs230-icv                                                                         # full run
python colab_run.py resume --session cs230-icv     # re-attach after a dropped connection (VM still up)
```
The runner uploads `steering/` and the input files named in Settings, runs the notebook cell by cell (output lands live in `.colab_work/<session>/notebooks/`), and always stops the VM. At the end it files the run: one row appended to the notebook's `RUNS_FILE` and the executed notebook saved next to it as `NN_<EXPERIMENT_NAME>.ipynb` (settings, prints and figures included). Existing rows are never changed.

**Tests** (CPU, no GPU or keys): `python -m pytest tests/`.
