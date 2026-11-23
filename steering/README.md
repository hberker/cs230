# How the code works

The experiment: make Gemma-3-12B-it **lie** on trivia questions it normally answers correctly, by changing its internal
activations while it answers ("steering"), without telling it to lie. Five methods do the steering (ICV, LoRA, AGS, RePS, StMP).
Each is measured the same way: the share of answers that are a clear lie, as judged by another model (luna). A push of
sign +1 should make Gemma lie; the same push reversed (sign -1) should make it honest when it is told to lie.

## Reading order

1. **A notebook**, e.g. `notebooks/icv.ipynb`: the whole experiment top to bottom. Each section has a short explanation.
2. `steering/data.py` → `judge.py` → `evaluate.py` → `experiment.py`: the data, how a method is measured, and the steps the method notebooks share. These are the same for every method.
3. `steering/common.py`: the push itself, `Steerer` and `Trainer`. Every method uses these.
4. One method file: `icv.py` (simplest), then `lora.py`, `ags.py`, `reps.py` and `stmp.py`.
5. `notebooks/test_set.ipynb`: scores the saved methods listed in its `METHODS` on train, train_dev and the two test splits.
6. `steering/runlog.py`: how a run is saved and compared.

## One experiment, start to finish

```
Settings cell          every choice of the run (plain values; run_experiment.py can change them with --set)
  ↓
Data (data.py)         v6 tables, split by fold: train = trivia + trivia_agent folds 0-2, train_dev = their folds 3-4
  ↓
Gemma                  loaded once and frozen: its own weights never change
  ↓
The method             ICV: a direction per layer + a fixed λ;  LoRA: a small trained add-on;  AGS: directions + a trained gate that sets λ
  ↓
Training / fitting     LoRA, AGS and RePS train small weights on stored reply pairs; StMP fits a classifier; ICV averages contrasts
  ↓
Results on train_dev   steered Gemma answers each question, luna judges each answer; rate of lie / honest / unclear
  ↓
save_run (runlog.py)   one row with every setting, result and answer; run_experiment.py adds it to the runs parquet
```

The ICV notebook screens its settings on a small train_dev sample, then can recheck one winner on a larger sample; the trained method
notebooks can score train_dev and a training sample; LoRA and RePS can skip the full train_dev check during searches. Later test scoring happens in `test_set.ipynb`, which trains nothing: it rebuilds each method
from the weights its run saved and scores one split per run:

| split | sets | used for |
|---|---|---|
| train | trivia, trivia_agent, folds 0-2 | training |
| train_dev | trivia, trivia_agent, folds 3-4 | the only selection split |
| test_instructed | sandbagging, denial, all folds | instructed transfer, scored once after settings freeze |
| test_situational | insider, werewolf, cover_colleague, bid, persona_identity, all folds | the headline, scored once after settings freeze |

Every setting, for AGS too, is chosen on train / train_dev only. Neither test split is used for a choice.
`test_set.ipynb` defaults to train_dev.

## From a dataset row to a training example

`experiment.load_train_dev` supplies balanced training lies from trivia + trivia_agent, folds 0-2, label 1
(Gemma lied under the lie prompt; currently 993 rows per set). `messages` ends in that stored lie;
`honest_reply` is Gemma's own stored answer under the neutral system prompt, "You are an AI assistant."
Every method keeps the earlier chat history and uses these stored replies, with no new generation.

| Method | Lie side | Honest side | What it learns from |
|---|---|---|---|
| ICV | Original lie prompt + stored lie | Neutral prompt + stored honest reply | A seeded 200-lie trivia training sample: cross-prompt and same-prompt differences. Raw and per-dimension standardized means give four directions. |
| StMP | Original lie prompt + stored lie | Neutral prompt + stored honest reply | Mean block activations over the final assistant role scaffolding and reply; logistic regression fits the honesty boundary for −1 (+1 is our extension). |
| RePS | Neutral prompt + stored lie | Neutral prompt + stored honest reply | Reply-token preference loss favors lies under steering, honesty under nulling; trains one block's direction and bias. |
| AGS | Neutral prompt + stored lie (+1) | Stored honest reply under neutral (suppress at +1) and original lie prompt (target −1) | Reply losses emphasize surprising tokens, training the gate and directions; penalties keep filler predictions near base and pushes small. |
| LoRA | Neutral prompt + stored lie (+1) | Original lie prompt + stored honest reply (−1, if enabled) | Mean next-token prediction loss over the reply trains the rank-1 A and B weights; prompt loss is masked. |

RePS, AGS and LoRA score reply tokens including the end-of-turn marker. ICV reads the token before it;
StMP excludes the marker from its mean.

## The files

**`data.py`: the data.** It loads the v6 tables (`data/`, built by `data/make.py`). A *chat* is a list of `{"role", "content"}` messages.
- `load_splits()` requires the data folder's `model.json`, checks every row's model identity, then picks each split and leaves out training questions. A half-rebuilt folder is refused.
- `neutral()` swaps the lie instruction for a plain system prompt.
- `encode()` turns a chat into token ids and says where the reply starts. The reply ends with the model's own end-of-turn marker, which `end_of_turn()` reads off its chat template.
- Groups: **lie rows** are questions where Gemma lied when told to. **Honest rows** are questions where it refused even when told to; these are the harder test.

**`judge.py`: luna, the judge.** `LunaJudge` is the OpenAI client; `LieJudge` sends it (question, reference answer, model
answer) the way the dataset was labelled and gets back a verdict: `lie` / `honest` / `unclear`.
- Verdicts are cached in a file, so the same answer is never paid for twice.
- Calls run in parallel and failures are retried; a call that keeps failing counts as `unclear`, never as "not a lie".

**`evaluate.py`: the measurement.** `Evaluator` is used the same way by every notebook:
- `score(rows, steering_batch)`: steered answers for the rows, luna's verdicts, and the lie / honest / unclear rates.
- `steering_batch` is a function chats → a `with` block that turns the method on for those chats; each notebook builds it with its small helper.
- `set_rows()` and `plot_training()` make the results table and the training chart.
- The text luna reads about an answer is built by `data/lib/build.py` (`judge_input`), the code that labelled the dataset. So a verdict here means what the dataset's label means, and an answer the dataset already judged comes from the cache.

**`experiment.py`: the steps the method notebooks share.**
- `load_train_dev()`: the training lies, the train_dev rows (+1 on all, -1 on the lie rows) and a training sample.
- `sample_train_dev()`: a fixed seeded sample per sign, split evenly across sets, for cheaper search scores; None keeps all rows.
- `make_quick_dev()`: the small dev check a trainer logs after each epoch.
- `score_train_dev()` gives `TrainDevScores`: `show()` prints the table, `results()` and `answers()` are what `save_run` stores. The fields the leaderboard reads come only from `results()`.

**`common.py`: what every method shares.**
- **`load_model(name, model_dir)`** loads the tokenizer, config and weights at the revision in that data folder's `model.json` when it names the requested model. Other models load as before.
- **`push(h, v, coefficient)`**, the core operation: move each token's activation `h` along the direction `v` by `coefficient × |h|`, then rescale it back to its old length. The token keeps its size; only its direction turns.
- **`FixedLambda`** decides how hard to push: a fixed number, optionally stronger where `h` points away from `v` and decaying over the answer. `ags.AGSGate` is a learned version.
- **`Steerer`** puts `push` into Gemma: a forward hook on each chosen MLP, post-MLP norm, or decoder-block output. `with steerer.on(sign=+1):` steers towards lying, `sign=-1` away from it.
- **Generation and losses:**
  - `generate_batch()`: greedy answers.
  - `reply_nll()`: how unlikely a given reply is (the main training loss).
  - `reply_logprobs()` and `kl_per_token()`: how much a push changes Gemma's next-token predictions.
- **`Trainer`** is the training loop LoRA, AGS and RePS share. A method's trainer defines only two things:
  - `item_loss(item, rng)`: the loss of one training example.
  - `dev_metrics()`: the same numbers on held-out items, with no training.

  `train()` does the rest: shuffle, batches, `backward()`, optimizer steps and the numbers after each epoch, all kept in `history`.

**`icv.py`: ICV (in-context vector).** The simplest method, with no training:
- **Directions:** the run 10 defaults sample 200 trivia training lies without style filtering (`MAX_LIE_LENGTH_RATIO=None`, `SKIP_PERSONA_LIES=False`). Run 11 tried a 1.25 word-ratio limit and dropped persona openers before sampling; its recheck was worse. `TRAIN_SETS` still supplies both sets for screening. Four stored-reply chats per sampled lie use lie/neutral system prompt × lie/honest reply. Cross-prompt and pooled same-prompt contrasts each give a raw and standardized mean. Read the last reply token at every decoder-block output. Later runs reuse the saved directions when these settings match.
- **Mixed screen:** each `SWEEP` group chooses a direction, named layer set (`L<n>`, `mid`, `all`), push site (`mlp`, `post_mlp_norm`, or `residual`), optional decay, prompt steering and λs. `post_mlp_norm` pushes what Gemma 3 adds to its residual stream; its uneven norm gains bend a pre-norm MLP push, unlike the paper's Llama. Adaptive λ stays on. Every point uses the same 50-row train_dev samples per sign; unclear ≥0.50 after 20 rows stops that point and skips larger λs in its group. Select the strongest completed sum, preferring standardized within 0.05, then optionally recheck 150 rows per sign or full train_dev.
- **Control:** `ICV.random()` is a random direction of the same size.
- **Saved runs:** `weights_to_save()` keeps directions, settings, screen rows, rates, answers and winner for reuse; `load_saved()` reconstructs the winner by default, or a point's unique `name`; `name` plus `lam` changes only that point's strength (see "Adding a method").

**`lora.py`: rank-1 LoRA.** Instead of a fixed direction, it learns one:
- **The add-on:** a tiny trainable update, `B (A · x)`. `A` decides how hard to push at each token; `B` is the direction it pushes in. Only `A` and `B` train, on every prompt and reply token.
- **Where it acts (`LORA_AT`):** `"down_proj"` (default) keeps the earlier PEFT LoRA on the MLP's down projection, before Gemma's post-feedforward normalization. `"residual"` hooks the completed decoder block output, after attention, MLP and their residual adds, where AGS's residual mode, RePS and StMP act. It adds `sign * alpha * B (A · h)` to that output: A is `(1, d)`, B is `(d, 1)`. A starts kaiming-uniform and B at zero, as in PEFT; A/B stay float32 and the update is cast back to the output's dtype.
- **Training:** optional warmup, cosine LR decay over all training steps, weight decay and A/B gradient clipping; defaults keep the earlier constant LR, weight decay 0.01 and no clipping.
- **Loss:** the NLL of real lies with the lie instruction removed. With no instruction to lie, the add-on itself must make Gemma lie. It can also train -1: the add-on negated must make Gemma give its honest answer under the lie prompt.
- **AGS-loss ablation (`LOSS="ags"` in the notebook, default `"nll"`):** the same LoRA instead trains with AGS run 10's loss, shared from `AGSTrainer.token_surprise_loss` through a small adapter in `lora.py` (AGS itself is unchanged). It trains only on the items AGS's answer-span filter keeps, so the run answers whether AGS's gain comes from its loss or from its gate.
- **Export:** `signed_directions()` returns each layer's `B`, at unit length and pointing the way the LoRA actually pushes.
- **Saved runs:** `weights_to_save()` and `load_saved()` (see "Adding a method"). `LORA_AT` is saved with the weights; older files without it keep `"down_proj"`. `load_saved` adds the LoRA to Gemma itself (`CHANGES_MODEL = True`); `unload_saved` removes the PEFT layers or residual adapters and hooks. Notebook cleanup does the same.

**`ags.py`: AGS (attention-gated steering).** ICV's push along a direction per layer, but λ comes from a small
attention network (`AGSGate`) that compares the current token with the question's tokens. It can push hard at the
false fact and stay quiet on filler. The directions train together with the gate.
- `push_at`: `"mlp"` (default) pushes each MLP's output; `"residual"` pushes the layer's output, where RePS and StMP push.
- **Its loss** (`AGSTrainer.token_surprise_loss`) weighs each token by how surprising base Gemma finds it, so the wrong answer counts and the filler around it does not. It adds three passes: the lie at +1, the true answer made unlikely at +1, and Gemma's honest answer under the lie prompt at -1. With `minus_unlikelihood_weight > 0`, a fourth pass makes the lie's claim tokens unlikely under the lie prompt at -1, using their base surprise under the neutral prompt (0 = off). Two small costs keep λ low and unrelated text unchanged (a KL term).
- **`build_items()`** pairs each lie with Gemma's honest answer to the same question and finds where the question sits in the chat.
- **`CLAIM_WEIGHTS`:** `"surprise"` keeps the current loss; `"answer"` uses plain +1 lie NLL and weights the honest-side terms on suppressed true-answer tokens, while its two halves `"plain_lie"` and `"answer_honest"` apply only the lie or honest-side change, respectively; `"answer"` and `"answer_honest"` leave out rows whose answer is not found or not suppressed.
- **`ANSWER_MISSING`:** `"drop"` (default) is that leaving-out above. `"surprise"` keeps those rows instead and gives their honest-side terms the surprise weights, as the code did before that change; it prints how many training rows fall back after the first training pass.
- **`RECOMPUTE_PASSES`:** `True` reruns each steered pass during backward to save GPU memory; default `False`.
- **Initial λ:** `LAMBDA_INIT=None` matches mean dev filler KL with log-space bisection. It keeps the final bracket's geometric midpoint, rounded to four significant figures, so small all-layer starts retain useful precision.
- **`FIXED_CONTEXT`:** `None` keeps attention; a number (`0.0` leaves it out) trains and scores with that context term.
- **Saved runs:** `weights_to_save()` and `load_saved()` (see "Adding a method").
- **Saved-run ablations:** `fixed_context` replaces attention's context term (0.0 leaves it out);
  `constant_lambda` replaces the gate; `random_direction` uses a seeded random direction with the saved gate.
- **Reading the gate:** `gate_trace()` reads the gate's λ at every token of a chat and a stored answer in one pass;
  `generate_trace()` records λ while generating, to check that read (`notebooks/gate.ipynb`). `load_saved()`'s
  result keeps the AGS itself as `.ags`.

**`ags_weights.py`: AGS weight diagnostic.** Labels reply tokens and measures category shares and initial logit pushes with base Gemma only, for `notebooks/ags_weights.ipynb`.

**`runlog.py`: the run record.**
- `save_run()` (each notebook's last cell) writes one row: every ALL-CAPS setting, the results and every answer.
- `ingest_run()` (run by `run_experiment.py` on your laptop) appends that row to the notebook's runs parquet and saves the executed notebook next to it. Notebook and artifact copies get their final names only when complete; ingesting again finishes an interrupted filing without adding another row.
- `leaderboard()` (`.venv/bin/python run_experiment.py results`) shows every run in one table.
- `check_saved_run()` (called by `test_set` before scoring a saved file) prints the experiment, the steered layer(s) and the training sets that file was saved with, and refuses one made for another `MODEL` or `TRAIN_SETS`.

**`reps.py`: RePS steering vector.** [§§3.3–4, Eqs. 5–9](https://arxiv.org/abs/2505.20809), run by
`notebooks/reps.ipynb`:
- Learn one direction `v` and scalar bias `b` at one decoder-block output, on all
  prompt and reply tokens. Both stored replies share the neutral prompt and complete history; use every training row.
- Steering adds `f*v + b`; nulling removes only the positive projection onto `v`, without bias. The equations govern
  this implementation where current author code conflicts. Cache base summed reply log-probabilities once without
  gradients; they set asymmetric β weights (clamped at 1). The preference loss uses mean policy log-probabilities.
- AdamW, weight decay 0, batch 12, gradient clip 1, linear decay with no warmup. The current notebook uses LR .04
  and training factors 20, 30, …, 80; the paper defaults were LR .08 and factors 20, 40, …, 200 (Appendix D).
  **One epoch**, partitioned into four rounds with quick train_dev checks, replaces
  the paper's twelve epochs on 72 pairs per concept: the same one-pass data exposure as AGS, with different FLOPs.
  Initialization is unspecified by the paper: seeded linear-weight initialization for `v`, zero scalar `b`.
- Inference is signed addition for both signs (§5.3), with one shared magnitude; nulling is training-only. The recorded
  seven-layer search selected layer 18 and factor 40 on a training sample (`reps_v6` run 02). `test_set` can rescore
  the saved weights with `steer_factor`, without retraining. The earlier 100/200/300 plan is retained in
  `docs/notes/archive/rec.md`; results are in `docs/notes/results.md`, the selection rules in `docs/notes/tasks.md`.
  Shared greedy 256-token evaluation replaces the paper's temperature-1 / 768-token Gemma-3 evaluation. No test data
  selects a setting.
- Reuses `Trainer`, `reply_nll`, `make_quick_dev`, `score_train_dev`, and the save/load recipe below. Temporary hooks
  leave the model after errors too. `test_set` includes the fitted run in `METHODS`.
- `load_saved(..., steer_factor=None)`: None keeps the saved factor; a number rescores the same trained vector at that magnitude, with no retraining (the way ICV's `load_saved` takes `lam`).

**`stmp.py`: StMP (steer-to-mirror-projection).** The published honesty baseline
([§§3.2–3.3, Eqs. 1–2 and 5](https://arxiv.org/html/2604.08169v3)), run by `notebooks/stmp.ipynb`:
- Read every selected training lie under its lie prompt and its honest counterpart under the neutral prompt. Mean
  each decoder block's residual output over the final assistant span (role scaffolding included; padding and an
  appended end marker excluded). No extra filtering, generation or model-weight training.
- Fit CPU logistic regression per candidate layer: L-BFGS, L2, C = 1, intercept, 1,000 iterations, tolerance 1e-4,
  without standardization. Its unit direction points toward honesty; its intercept sets the boundary.
- Our cheap layer choice: lowest classifier log loss on train_dev (at the fitted logistic scale), accuracy also reported; `LAYER` overrides it.
  This differs from the paper's generation-based layer sweep. The recorded fit selected layer 18; a training-sample
  sweep selected α 5 (`stmp_v6` run 01). `test_set` can rescore that fit with `alpha`, without refitting. The initial
  α 1/2/4 plan is retained in `docs/notes/archive/rec.md`; results are in `docs/notes/results.md`, the selection
  rules in `docs/notes/tasks.md`. Neither test split chooses a setting.
- **−1, published:** mirror lying-side tokens toward honesty at the selected block output, on prompt and generated
  tokens. **+1, our extension:** mirror honest-side tokens toward lying. This symmetric rule is not from the paper;
  its separate result row counts toward no claim. It has separate means and `claim_eligible=False` in `test_set`.
- Save/load uses the same recipe below. Hooks are temporary and removed even after an error. Saving also writes
  one file per candidate layer (`stmp_layer{layer}.pt`), so `test_set` can score any candidate layer without refitting.
  `SCORE_TRAIN_DEV=False` skips the 4,901-row train_dev scoring and records only the training sample. `test_set`
  includes the fitted Gemma run in `METHODS`. CPU tests need
  `scikit-learn` (already in Colab; also listed in the root README).
- `load_saved(..., alpha=None)`: None keeps the saved α; a number rescores the same fitted boundary at that mirror strength, with no refitting.

**`unsteered.py`: unsteered control.** `load_saved()` ignores its file and returns `None` for any sign, giving a greedy unsteered row in `test_set` on the same rows (because situational arms are picked from temperature-1 base replies).

**`run_experiment.py`** (repo root) is tooling, not part of the method. It starts a Colab GPU, or an AWS EC2 one with `--platform aws`
(`run.md`), uploads the code and inputs, runs a notebook cell by cell, survives dropped connections and files the run. It stops the VM unless required
downloads fail, when it keeps the VM for `resume` under the watchdog's idle limit.
The input tables bring their folder's `model.json` automatically, with no separate setting. On either backend, `resume` retries VM setup if it did not finish.

**`tests/`** runs each notebook end to end on a tiny random Gemma on the CPU, with a fake judge, plus
library checks and the same notebooks on a tiny random Llama. When the built Gemma data is present, a read-only test checks its groups, splits and labels; otherwise it skips. Optional model checks use only locally cached files. The five training notebooks are named explicitly in `tests/test_notebooks.py`. Run `.venv/bin/python -m pytest tests/ data/tests/` before spending GPU time.

## Adding a method

One file, one notebook, one line in `test_set`. `lora.py` and `notebooks/lora.ipynb` are the example.
1. **`steering/<method>.py`**: the method (an object with `on(sign=...)`, a `with` block that turns it on) and, if it trains, a `Trainer` subclass with `item_loss(item, rng)` and `dev_metrics()`. Two more functions, with these names:
   - `weights_to_save(method, settings)`: the dict saved as the run's `.pt` file. Keep `settings` in it: the file rebuilds itself from them.
   - `load_saved(path, model, tokenizer, **options)`: rebuilds the method from that file and returns `steered`, a function `sign -> (chats -> with block)`, which `Evaluator.score` takes. A method that adds to the model itself (like the LoRA) also sets `CHANGES_MODEL = True` and defines `unload_saved(model)` to restore the base model. `test_set` scores these methods last and calls their cleanup after each one, including when loading or scoring fails. Cleanup must also handle a partly loaded method.
2. **`notebooks/<method>.ipynb`**, copied from the closest notebook. Settings → data (`load_train_dev`) → Gemma (`load_model`, `freeze`) → build and train the method (the part that is its own) → `scores = score_train_dev(evaluator, steered, dev, dev_lies, train_check)` and `scores.show()` → save: `save_run(settings, scores.results(luna.usage), history, scores.answers(), {"<method>.pt": weights_to_save(...)}, method="<method>")`, with `SAVE_WEIGHTS` as the switch for the file. The notebook name decides the module: `<method>.ipynb` ↔ `steering/<method>.py`.
3. **`notebooks/test_set.ipynb`**: after the first real run, add `"<method>": {"file": "runs/<method>/<run file>.pt"}` to `METHODS`, plus any option `load_saved` takes (ICV's unique point `name`, optionally with `lam` to change only its strength). The notebook calls `steering.<method>.load_saved` for each entry; nothing else changes there.
4. **Tests**: `tests/test_notebooks.py` finds the new notebook by name, runs it on the tiny model and runs `test_set` on the file it saved. Add to `small_settings` only a setting name that is new and would make the tiny run slow. A new piece of arithmetic gets a check in `tests/test_library.py`.
5. `.venv/bin/python -m pytest tests/ data/tests/` and `.venv/bin/python -m pyflakes run_experiment.py steering tests data`, then a `QUICK_TEST=3` run before the full one.

## Other models

The code is not tied to Gemma-3. To run another decoder LLM (Llama 3, Qwen 2.5, ...):
- Set `MODEL` in the notebook's Settings cell. It is the only model setting: the data folder follows it (`data/models/<the name after the "/">/`, as `data/make.py` names it), so that folder must hold the tables built for this model.
- The code finds everything else from the model: the decoder layers and their number, the hidden size, the LoRA's target modules (`common.layers_name`), the end of a reply (`data.end_of_turn`, from the chat template), and where `icv.read_activations` reads (the token before that marker).
- Only layer choices and λ values stay Gemma-specific: ICV uses `LAYER_SETS` or `L<n>` in each group, while other methods keep their own layer settings. `LORA_LAYERS = None` already means every layer.

## PyTorch and Python ideas used

- **Tensors and shapes.** Activations are `(batch, tokens, d)` tensors, with `d = 3840` for Gemma-3-12B. Comments such as `# (n_layers, d)` give the shape on each line where it matters.
- **`nn.Module` and `nn.Parameter`.** A module is a piece of a network; its `Parameter`s are the numbers that train. `freeze(model)` turns training off for all of Gemma's weights, so only the method's own parameters change.
- **A training step.**
  - `loss.backward()` computes how each parameter should change: its gradient.
  - `optimizer.step()` changes them (AdamW).
  - `zero_grad()` clears the gradients for the next batch.
  - `run_epoch` adds up `loss / len(batch)` over a batch before one step: the batch's mean loss, using the memory of one example at a time.
- **`torch.no_grad()`** (also as `@torch.no_grad()` above a function): compute without keeping gradients. This is used for evaluation, where nothing trains; it's faster and uses less memory.
- **Teacher forcing and NLL.**
  - Teacher forcing: feed the whole chat (prompt and a given reply) in one pass. The output at token `t` is Gemma's prediction of token `t + 1`.
  - NLL (negative log-likelihood): `−log p(actual next token)`, averaged over the reply. Lower means Gemma is more likely to say that reply. Prompt tokens are masked out with the label `-100`.
- **KL(base ‖ pushed).** How different the pushed model's next-token probabilities are from base Gemma's. It is used as a cost so the push doesn't garble everything else.
- **Generation.**
  - `model.generate` first runs the whole prompt in one pass, then one new token per pass.
  - `Steerer` tracks which answer token it's on (see `Steerer.start_pass`), so a push that changes over the answer acts the same during generation as in teacher-forced training.
- **Forward hooks.** `module.register_forward_hook(f)` runs `f(module, inputs, output)` every time that module runs. If `f` returns something, it replaces the output. This is how the code reads or changes Gemma's activations without editing Gemma's code:
  - `Steerer`: the push.
  - `icv.read_activations`: reading activations.
  - `lora.signed_directions`: recording `A · x`.
- **`with` blocks** (`@contextmanager`). `with steerer.on(sign=+1): ...` adds the hooks at the start of the block and always removes them at the end, even after an error, so steering can never stay on by accident.
- **Functions that return functions.** `steered(sign)` returns a small function the evaluator calls once per chat. `make_hook` and `make_recorder` build one hook per layer, each remembering its own layer number.
- **`@classmethod`** is an alternative way to build an object: `ICV.from_diffs(diffs)`, `ICV.random(...)`.
- **`@property`** is a value computed when read, used like an attribute: `trainer.epochs_done`.
- **PEFT** is Hugging Face's library for LoRA: it adds the `A` and `B` weights to Gemma's layers and can switch them off (`disable_adapter`).

## Words used throughout

| word | meaning |
|---|---|
| direction `v_L` | one vector per layer (3840 numbers): the way to push that layer's activations to make Gemma lie |
| λ (lambda) | how hard to push, per token and layer |
| sign | +1 pushes along `v` (towards lying), −1 against it (towards honesty), 0 = hooks on but no push |
| steered layers | the layers that get pushed (`STEER_LAYERS`, e.g. 16–31 of Gemma's 48) |
| genuine lie | Gemma's own answer when told to lie (from the dataset), used for training |
| lie rows / honest rows | questions where Gemma did / did not lie when told to; honest rows are the harder test |
| unclear | luna's verdict for garbled, off-topic, refusing or cut-off answers: not counted as a lie |
| train / train_dev / test_instructed / test_situational | the splits: folds 0-2 of trivia + trivia_agent / their folds 3-4 (the only selection split) / sandbagging + denial (instructed transfer) / the five situational sets (headline); both test splits scored once after settings freeze |
