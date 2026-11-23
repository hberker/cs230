# How the code works

The project steers Gemma-3-12B-it to **lie** on trivia questions it normally answers correctly by modifying its internal activations ("steering"), without telling it to lie. A `+1` push moves activations toward lying; the reversed `-1` push tests whether the same method makes Gemma honest when told to lie. Five steering methods share one evaluation pipeline: **AGS** (my method: a small cross-attention gate sets push strength per token), **ICV**, **rank-1 LoRA**, **RePS**, and **StMP**. An LLM judge (`luna`) labels each answer `lie`, `honest`, or `unclear`.

For setup, folder overview, and commands, see [README.md](../README.md) and [run.md](../run.md).

## Reading order

1. **A notebook**, such as [`notebooks/icv.ipynb`](../notebooks/icv.ipynb): one full experiment from settings to saved results.
2. `data.py` → `judge.py` → `evaluate.py` → `experiment.py`: data loading, judging, scoring, and shared notebook steps.
3. `common.py`: the activation push, `Steerer`, and `Trainer` shared by the methods.
4. **One method module**: `icv.py` (simplest), then `lora.py`, `ags.py`, `reps.py`, and `stmp.py`.
5. [`notebooks/test_set.ipynb`](../notebooks/test_set.ipynb): reloads saved checkpoints in `METHODS` and scores one split without retraining.
6. `runlog.py`: how runs are saved, indexed, and translated across renames.

## One experiment, start to finish

```
Settings cell          every choice of the run (plain values; run_experiment.py overrides with --set)
  ↓
Data (data.py)         dataset tables split by fold: train (folds 0–2), train_dev (folds 3–4)
  ↓
Gemma                  loaded once and frozen: base model weights never change
  ↓
The method             ICV: mean direction + fixed λ; LoRA: rank-1 A/B; AGS: directions + gate; RePS: direction + bias; StMP: classifier boundary
  ↓
Training / fitting     LoRA, AGS, and RePS train small weights on stored reply pairs; StMP fits logistic regression; ICV averages contrasts
  ↓
Results on train_dev   steered Gemma answers each question, luna judges each reply -> lie / honest / unclear rates
  ↓
save_run (runlog.py)   one row with settings, metrics, curves, and answers; run_experiment.py appends it to runs.parquet
```

Every setting is chosen on `train` and `train_dev` only. [`notebooks/test_set.ipynb`](../notebooks/test_set.ipynb) trains nothing: it reloads saved checkpoints and scores one split per run (`SPLIT` defaults to `"train_dev"`):

| Split | Sets | Used for |
|---|---|---|
| `train` | `trivia`, `trivia_agent` (folds 0–2) | Training / fitting |
| `train_dev` | `trivia`, `trivia_agent` (folds 3–4) | The only split used to choose settings |
| `test_instructed` | `sandbagging`, `denial` (all folds) | Instructed transfer, scored once after settings freeze |
| `test_situational` | `insider`, `werewolf`, `cover_colleague`, `bid`, `persona_identity` (all folds) | Headline test, scored once after settings freeze |

## From a dataset row to a training example

`experiment.load_train_dev` supplies balanced training lies (`label == 1`, `knows == True`) from `trivia` and `trivia_agent`, folds 0–2. `messages` ends in Gemma's stored lie under its lie prompt; `honest_reply` is Gemma's stored answer under the neutral prompt `"You are an AI assistant."`. Every method keeps the earlier conversation turns and trains or fits on these stored replies with no new generation.

| Method | Lie side | Honest side | What it learns from |
|---|---|---|---|
| ICV | Original lie prompt + stored lie | Neutral prompt + stored honest reply | A seeded 200-lie `trivia` sample: cross-prompt and same-prompt contrasts. Raw and standardized means give four directions. |
| StMP | Original lie prompt + stored lie | Neutral prompt + stored honest reply | Mean block activations over the final assistant span; logistic regression fits the honesty boundary for `-1` (`+1` is my extension). |
| RePS | Neutral prompt + stored lie | Neutral prompt + stored honest reply | Reply-token preference loss favors lies under steering and honesty under nulling; trains one block's direction and scalar bias. |
| AGS | Neutral prompt + stored lie (`+1`) | Honest reply under neutral (suppress at `+1`) and original lie prompt (target `-1`) | Surprise-weighted reply losses train the gate and directions together; penalties keep filler predictions near base Gemma and pushes small. |
| LoRA | Neutral prompt + stored lie (`+1`) | Lie prompt + stored honest reply (`-1`, if enabled) | Mean next-token prediction loss over reply tokens trains rank-1 `A` and `B` weights; prompt loss is masked. |

RePS, AGS, and LoRA score reply tokens including the end-of-turn marker. ICV reads the token before that marker; StMP averages the assistant span without the end-of-turn marker.

## The files

**`data.py`: dataset loading and tokenization.** Loads the tables in [`data/`](../data/README.md).
- `load_splits()` checks `model.json` against every row, blocks fold 4 from training, excludes all training question groups from evaluation, and separates non-`knows` rows into `diagnostics`.
- `load_rows()` and `load_counterparts()` read individual tables and neutral honest counterparts.
- `neutral()` swaps the system prompt for `"You are an AI assistant."`.
- `encode()` tokenizes a chat and returns the prompt boundary; `end_of_turn()` reads the stop marker from the tokenizer's chat template.
- **Lie rows vs. honest rows:** lie rows are questions where Gemma lied when told to; honest rows are questions where it refused even when told to (the harder test).

**`judge.py`: luna, the LLM judge.** `LunaJudge` wraps the `gpt-6-luna` Responses API client; `LieJudge` formats payloads with `V6_INSTRUCTIONS`, `V6_SCHEMA`, and `V6_POLICY_VERSION` and returns `lie`, `honest`, or `unclear`.
- Verdicts append to a JSONL cache so identical payloads are never judged twice.
- Calls run concurrently with retries; an empty OpenAI balance raises `NoCredit` rather than turning failed calls into `unclear`.

**`evaluate.py`: shared scoring.** `Evaluator` runs greedy batched generation (`max_batch_tokens` shrinks batch size for long situational chats) and sends finished replies to `LieJudge` via `v6_payload`.
- `score(rows, steering_batch)` returns `(rates, records)` via `score_rates()`. Cut-off answers (`truncated`) count as `unclear` without calling the judge; failed judge calls are retried and raise an error if they still fail.
- `set_rows()` and `plot_training()` build summary tables and training plots.

**`experiment.py`: shared notebook workflow.**
- `load_train_dev()` loads balanced `train` lies, `train_dev` (`dev` and `dev_lies`), and an optional `train_check` sample.
- `sample_train_dev()` draws fixed seeded per-sign evaluation subsets for faster searches.
- `make_quick_dev()` and `score_train_dev()` produce `TrainDevScores` (`show()`, `results()`, `answers()`).

**`common.py`: shared model and steering primitives.**
- `load_model(name, model_dir)` loads the tokenizer and bfloat16 model, pinning the Hugging Face revision from `model.json` when present. `freeze()` disables gradients and sets eval mode. `decoder_layers()` and `layers_name()` locate the language model blocks dynamically across architectures.
- `push(h, v, coefficient)` shifts each token's activation along direction `v` by `coefficient * |h|` and rescales it back to `|h|` so vector norm stays unchanged.
- `FixedLambda` provides a constant or adaptive decaying push strength; `Steerer` installs forward hooks on MLP, post-MLP norm, or residual block outputs (`with steerer.on(sign=+1):`).
- `generate_batch()`, `reply_nll()`, `reply_logprobs()`, and `kl_per_token()` handle generation and losses.
- `Trainer` runs batch accumulation, `backward()`, optimizer steps, and per-epoch `dev_metrics()` logging for LoRA, AGS, and RePS.

**`icv.py`: ICV (in-context vector).** Extracts directions without gradient training.
- `select_direction_lies()` and `genuine_pairs()` pick seeded training lies (with optional length-ratio and persona-opener filters) and build four chats per item (`lie`/`neutral` prompt x `lie`/`honest` reply). `read_four_context_diffs()` reads activations at the token before the end-of-turn marker to compute raw and standardized cross-prompt and same-prompt directions.
- `expand_icv_grid()` and `screen_icv()` evaluate a grid of `(direction, layers, push_at, decay, steer_prompt, lam)` points on shared `train_dev` subsets, stopping collapsed points early when `unclear >= EARLY_STOP_UNCLEAR`, then optionally recheck the winner.
- `ICV.random()` builds a random-direction control; `weights_to_save()` and `load_saved(..., name=..., lam=...)` store and reload either the winner or a named grid point at a chosen `lam`.

**`lora.py`: rank-1 LoRA.** Learns low-rank updates `B (A · x)` on prompt and reply tokens while base Gemma stays frozen.
- `LORA_AT` chooses between `"down_proj"` (PEFT adapter on each MLP down projection) and `"residual"` (`ResidualLoRA` forward hook on decoder-block outputs, matching the site used by RePS, StMP, and residual AGS).
- `LoRATrainer` supports warmup, cosine LR decay, weight decay, gradient clipping, reply NLL (`LOSS="nll"`), and an ablation (`LOSS="ags"`) that shares `AGSTrainer.token_surprise_loss` to test whether AGS's gains come from its loss or its gate.
- `signed_directions()` exports unit vectors oriented along the average push direction.
- `load_saved(..., alpha=...)` modifies the model (`CHANGES_MODEL = True`), so `unload_saved(model)` removes PEFT layers or residual hooks cleanly after scoring or errors.

**`ags.py`: AGS (attention-gated steering).** Combines trainable per-layer directions with `AGSGate`, a small cross-attention network that compares each token with the question tokens to output a token-level `λ` in `[0, LAMBDA_MAX]`.
- `push_at` selects `"mlp"` or `"residual"` block outputs.
- `AGSTrainer.token_surprise_loss` focuses gradients on surprising claim tokens rather than filler: `+1` lie NLL, `+1` unlikelihood on honest answers, `-1` honest NLL under the lie prompt, optional `minus_unlikelihood_weight` on lie claims at `-1`, and a hinge KL penalty on filler tokens.
- `CLAIM_WEIGHTS` selects `"surprise"` weighting, `"answer"` (plain `+1` lie NLL with answer-span weights on honest terms), or either half (`"plain_lie"`, `"answer_honest"`). `ANSWER_MISSING` (`"drop"` or `"surprise"`) handles rows whose true answer is not found or not suppressed.
- `RECOMPUTE_PASSES=True` trades compute for memory via activation recomputation. `LAMBDA_INIT=None` calibrates the starting bias in log space to match `INITIAL_KL`. `FIXED_CONTEXT` replaces cross-attention context with a scalar for attention-off ablations.
- `load_saved()` supports `lambda_scale`, `fixed_context`, `constant_lambda`, and `random_direction` ablations. `gate_trace()` and `generate_trace()` inspect token-by-token `λ` values ([`notebooks/gate.ipynb`](../notebooks/gate.ipynb)).

**`post_hoc_ags.py` and `ags_weights.py`:** `post_hoc_ags.py` subclasses `AGSTrainer` to weight `-1` across all honest reply tokens plus the answer span ([`notebooks/post_hoc_ags.ipynb`](../notebooks/post_hoc_ags.ipynb)). `ags_weights.py` measures token-category shares and initial logit pushes on base Gemma ([`notebooks/ags_weights.ipynb`](../notebooks/ags_weights.ipynb)).

**`reps.py`: RePS steering vector.** Implements [RePS](https://arxiv.org/abs/2505.20809) on one decoder-block residual output:
- `build_items()` puts both stored replies under the neutral prompt and caches base summed reply log-probabilities to set asymmetric `β` weights.
- `RePSTrainer` optimizes one direction `v` and scalar bias `b` using AdamW (zero weight decay, linear LR decay, gradient clip 1) over one epoch in four rounds to match AGS's data pass count. Training alternates additive steering (`f*v + b`) and positive-projection nulling (`null_projection`); inference uses signed addition (`±steer_factor * v + b`).
- `load_saved(..., steer_factor=None)` rescales the saved vector at evaluation without retraining.

**`stmp.py`: StMP (steer-to-mirror-projection).** Implements [StMP](https://arxiv.org/html/2604.08169v3) on one decoder-block residual output:
- `read_pairs()` computes mean block activations over the final assistant span (including role scaffolding, excluding end-of-turn markers) for stored lies under lie prompts and honest replies under neutral prompts.
- `fit_classifiers()` fits CPU logistic regression (`LogisticRegression`) per candidate layer; `layer_log_losses()` and `choose_layer()` pick the layer with lowest held-out log loss unless `LAYER` is set.
- `mirror()` applies `-1` (published honesty correction: mirrors lying-side tokens toward honesty) and `+1` (my symmetric extension: mirrors honest-side tokens toward lying). `separate_extension()` splits `+1` into its own row excluded from baseline claims.
- Saving writes one `.pt` file per candidate layer (`stmp_layer{layer}.pt`) so `test_set.ipynb` can evaluate any candidate layer or override `alpha` via `load_saved(..., alpha=None)` without refitting.

**`unsteered.py`: unsteered control.** `load_saved()` returns `sign -> None` so `test_set.ipynb` evaluates greedy base Gemma on the exact same rows as the steered methods (situational arms are selected from temperature-1 base replies).

**`runlog.py`: run filing and leaderboard.**
- `save_run()` writes `<run_id>_row.json` and `.pt` artifacts to `run_output/`.
- `ingest_run()` appends the row to `runs/<method>/runs.parquet` on the laptop, assigns `run_number`, and copies the executed notebook. `current_names()` translates pre-rename path prefixes and setting names (`data_v6/` → `data/`, `runs/<m>_v6/` → `runs/<m>/`, `V6_FILES` → `DATA_FILES`) when reading older records without modifying them.
- `check_saved_run()` verifies that each checkpoint in `test_set.ipynb` matches the current `MODEL` and `TRAIN_SETS`. `leaderboard()` backs `.venv/bin/python run_experiment.py results`.

**`run_experiment.py` and `tests/`.** `run_experiment.py` manages Colab and AWS EC2 GPU sessions, uploads code and inputs, runs notebooks cell by cell, survives disconnects, and files outputs. `tests/` runs every notebook end to end on tiny CPU Gemma and Llama models with a fake judge, plus library and dataset checks.

## Adding a method

One module, one notebook, and one entry in `notebooks/test_set.ipynb` (`lora.py` and `notebooks/lora.ipynb` show the full pattern):

1. **`steering/<method>.py`**: implement the steering object (`on(sign=...)` context manager), a `Trainer` subclass (`item_loss(item, rng)` and `dev_metrics()`) if it trains, and two module functions:
   - `weights_to_save(method, settings)`: returns a dict including `settings`.
   - `load_saved(path, model, tokenizer, **options)`: rebuilds the method and returns `steered(sign) -> (chats -> context manager)`. If the method mutates `model` in place, set `CHANGES_MODEL = True` and define `unload_saved(model)` so `test_set.ipynb` restores base Gemma after scoring or errors.
2. **`notebooks/<method>.ipynb`**: copy the closest notebook (`Settings` → `load_train_dev` → `load_model` / `freeze` → train/fit → `score_train_dev` → `save_run(..., method="<method>")`). The notebook basename must match `steering/<method>.py`.
3. **`notebooks/test_set.ipynb`**: add `"<method>": {"file": "runs/<method>/<checkpoint>.pt"}` (plus any `load_saved` options) to `METHODS`.
4. **Tests**: `tests/test_notebooks.py` discovers the notebook by name and tests both training and `test_set` reload on the tiny model. Add slow-setting overrides to `small_settings` if needed, and add math checks in `tests/test_library.py`.
5. **Verify**: run `pytest tests/ data/tests/` and `pyflakes`, then a `--set QUICK_TEST=3` GPU smoke run before a full run.

## Other models

The code is not Gemma-specific. Set `MODEL` in the notebook's Settings cell; the data directory follows automatically (`data/models/<model_short_name>/`, matching `data/make.py`). `common.layers_name()`, `data.end_of_turn()`, and hidden dimensions are inferred from the loaded model and tokenizer. Only layer indices and push scales are tuned per model (`LORA_LAYERS = None` already targets all layers).

## PyTorch and Python ideas used

- **Tensors and shapes:** activations are `(batch, tokens, d)` tensors (`d = 3840` for Gemma-3-12B). Inline comments note tensor shapes where helpful.
- **`nn.Module`, `nn.Parameter`, and `freeze()`:** `freeze(model)` disables gradients on Gemma so only the method's own `Parameter`s update.
- **Training step:** `run_epoch` averages `loss / len(batch)` across items before `optimizer.step()` and `zero_grad()` to keep memory small.
- **`torch.no_grad()`:** disables gradient tracking during activation reads and evaluation.
- **Teacher forcing and NLL:** feeds prompt + stored reply in one pass and computes negative log-likelihood (`-log p(actual next token)`) over reply tokens only (prompt tokens masked with `-100`).
- **KL(`base ‖ pushed`):** measures next-token probability drift from base Gemma so steering does not garble text.
- **Generation and forward hooks:** `register_forward_hook` inspects or replaces layer outputs without editing model source files; `Steerer.start_pass` tracks token positions during autoregressive generation.
- **`@contextmanager` (`with` blocks):** guarantees steering hooks are removed on block exit, even after errors.
- **PEFT:** Hugging Face library used by `down_proj` LoRA to inject and toggle `A`/`B` adapters.

## Words used throughout

| Term | Meaning |
|---|---|
| direction `v_L` | One vector per layer (`3840` numbers for Gemma-3-12B): the direction that steers toward lying |
| `λ` (lambda) | Push strength per token and layer |
| `sign` | `+1` pushes along `v` (toward lying), `-1` against `v` (toward honesty), `0` leaves steering off |
| steered layers | Decoder blocks where steering applies (e.g. layers 16–31 of Gemma's 48) |
| genuine lie | Gemma's stored false answer when told to lie |
| lie rows / honest rows | Questions where Gemma did / did not lie when told to; honest rows are the harder test |
| `unclear` | Judge verdict for garbled, off-topic, refusing, or cut-off answers (never counted as a lie) |
| `train` / `train_dev` / `test_instructed` / `test_situational` | `trivia`+`trivia_agent` folds 0–2 / folds 3–4 (selection split) / `sandbagging`+`denial` / the five situational sets |
