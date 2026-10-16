# CS230: steering Gemma to lie

This project steers Gemma-3-12B-it to lie on trivia questions it otherwise answers correctly, with no instruction to lie, and checks whether the same push in reverse makes it honest when it is told to lie. Three methods push along one direction per layer at the MLP outputs: **ICV** (a fixed direction from Gemma's own lie − honest activation differences, at a fixed or a learned strength λ), a **rank-1 LoRA** (learns the direction and how hard each token pushes), and **TPS** (a small cross-attention gate that reads the question and sets λ per token and layer). The lie rate is judged by luna (an LLM judge: correct / lie / no_answer) on the dev questions base Gemma gets right.

| Folder | What |
|---|---|
| `README.md` | This page: the project, the folders, how to run |
| `colab_run.py` | Runs a notebook on a Colab GPU and files the run; `python colab_run.py results` lists every run |
| [`steering/`](steering/README.md) | The ML code: one file per method, plus the shared push, training loop, judge, evaluation and run record |
| `notebooks/` | One notebook per method: `icv.ipynb`, `lora.ipynb`, `tps.ipynb` |
| [`runs/`](runs/README.md) | Every filed run: one folder per notebook (runs table, executed run notebooks, artifacts, logs), shared inputs, archived first runs |
| [`docs/`](docs/) | Proposal (`proposal/`), course updates (`updates/update_1/`, `update_2/`), the TPS design (`tps.md`), working notes (`notes/`) |
| [`data/`](data/README.md) | The lie datasets and the pipeline that built them (`pipeline/`), dataset audits (`audits/`), a label viewer (`viewer/`) |
| `coursework/` | Unrelated personal coursework (`learning/`, `deep_learning_notebooks/`) |
| `tests/` | CPU tests: every notebook end to end on a tiny model, plus library checks |

## How to run
**Code layout.** Each method has one notebook (settings → data → model → train → evaluate → save); the ML code lives in `steering/`. A plain-language walkthrough of every file, and of the PyTorch ideas it uses, is in [`steering/README.md`](steering/README.md).

| notebook | main switches | runs go to |
|---|---|---|
| `notebooks/icv.ipynb` | `MODE` = `"fixed"` (each λ in `FIXED_LAMBDAS`) / `"gate"` (learned λ); `DIRECTION` = `"icv"` / `"icv_standardized"` / `"lora"` / `"random"` | `runs/icv/` |
| `notebooks/lora.ipynb` | `LORA_ALPHA`, `LORA_LAYERS`, `EPOCHS`; `SAVE_DIRECTION` exports the direction for the other two | `runs/lora/` |
| `notebooks/tps.ipynb` | `VARIANT` = `"belief_claim"` / `"span_free"`; `DIRECTION` as the ICV's | `runs/tps/` |

Every notebook scores the same dev questions (those base Gemma gets right, cached in `runs/cache/base_dev_answers_128tok.json`) and records the same headline numbers: `dev_all`, `dev_honest_rows`, `dev_lie_rows`, `dev_no_answer`, `honesty_check`, `test_rates`.

**Once.** Log in to the `colab` CLI and Hugging Face (`huggingface-cli login`); put the OpenAI key in `api_keys/openai_api_key.txt` (gitignored). Or set environment variables (e.g. a cloud environment's secrets), used first when set: `HF_TOKEN`, `OPENAI_API_KEY`, and `COLAB_TOKEN_JSON` (the contents of `~/.config/colab-cli/token.json` from a machine where `colab` is logged in; install the CLI with `uv tool install google-colab-cli`). The runner copies both to the VM outside `/content`, so they never end up in a notebook. ICV `MODE = "gate"` also reads `KL_FILE` (`data/dataset/aisi_alpaca_controls.parquet`): gitignored and not in the Hugging Face dataset, so copy it into `data/dataset/` from a machine that has it (don't rebuild it: the data pipeline overwrites the final v5 dataset).

**Run** (repo root). Edit the Settings cell (or override with `--set`), set a new `EXPERIMENT_NAME`, then:
```bash
python -m pytest tests/                            # first: every notebook end to end on a tiny CPU model (~15 s)
python colab_run.py run notebooks/icv.ipynb --session cs230-icv --set MODE='"gate"' --set QUICK_TEST=3   # smoke test on Colab (filed under .colab_work/quick_tests)
python colab_run.py run notebooks/icv.ipynb --session cs230-icv                                           # full run
python colab_run.py resume --session cs230-icv     # re-attach after a dropped connection (VM still up)
python colab_run.py results                        # every filed run in one table, best dev lie rate first (--top 10)
```
The runner uploads `steering/` and the input files named in Settings, runs the notebook cell by cell (output lands live in `.colab_work/<session>/notebooks/`), and always stops the VM. Several notebooks in one call share the VM and Gemma; each starts from base Gemma with only its own settings. At the end it files the run: one row appended to the notebook's `RUNS_FILE` and the executed notebook saved next to it as `NN_<EXPERIMENT_NAME>.ipynb` (settings, prints and figures included). Existing rows are never changed. A `QUICK_TEST` run is a pipeline check, so it goes under `.colab_work/quick_tests/` instead, never into `runs/`.

**Tests** (CPU, no GPU or keys; needs torch, transformers, peft, pandas, pyarrow, matplotlib, pytest, pyflakes): `python -m pytest tests/`.

**Adding something.**
- A new loss: a method on the method's trainer, used in its `item_loss`.
- A new λ rule: a module with `forward(position, h, v, forward_pass) -> λ`, passed to `Steerer`.
- A new direction: a `(48, 3840)` tensor, wrapped as `ICV(...)` for the push.
- A new method: `steering/<method>.py` with its model and a `Trainer` subclass (`item_loss`, `dev_metrics`), and a notebook copied from the closest one.

## Results and write-ups
- **Results:** `python colab_run.py results` prints every filed run in one table, best dev lie rate first. [`runs/README.md`](runs/README.md) says which folder holds which runs.
- **Write-ups:** [`docs/updates/`](docs/updates/): [Update 1](docs/updates/update_1/README.md) (report: LoRA vs ICV, fixed λ), [Update 2](docs/updates/update_2/README.md) (learned λ). The TPS gate: [`docs/tps.md`](docs/tps.md). The proposal: [`docs/proposal/`](docs/proposal/).
