# How the code works

The experiment: make Gemma-3-12B-it **lie** on trivia questions it normally answers correctly, by changing its internal
activations while it answers ("steering"), without telling it to lie. Three methods do the steering (ICV, LoRA, AGS).
Each is measured the same way: the share of answers that are a clear lie, as judged by another model (luna). A push of
sign +1 should make Gemma lie; the same push reversed (sign -1) should make it honest when it is told to lie.

## Reading order

1. **A notebook**, e.g. `notebooks/icv_v6.ipynb`: the whole experiment top to bottom. Each section has a short explanation.
2. `steering/data.py` → `judge.py` → `evaluate.py`: the data and how a method is measured. These are the same for every method.
3. `steering/common.py`: the push itself, `Steerer` and `Trainer`. Every method uses these.
4. One method file: `icv.py` (simplest), then `lora.py`, then `ags.py`.
5. `notebooks/test_v6.ipynb`: scores the three saved methods on the dev and test sets.
6. `steering/runlog.py`: how a run is saved and compared.

## One experiment, start to finish

```
Settings cell          every choice of the run (plain values; colab_run.py can change them with --set)
  ↓
Data (data.py)         v6 tables, split by fold: train = trivia + trivia_agent folds 0-2, train_dev = their folds 3-4
  ↓
Gemma                  loaded once and frozen: its own weights never change
  ↓
The method             ICV: a direction per layer + a fixed λ;  LoRA: a small trained add-on;  AGS: directions + a trained gate that sets λ
  ↓
Training (Trainer)     LoRA and AGS only: the method's own small weights train on Gemma's real lies (lie instruction removed)
  ↓
Results on train_dev   steered Gemma answers each question, luna judges each answer; rate of lie / honest / unclear
  ↓
save_run (runlog.py)   one row with every setting, result and answer; colab_run.py adds it to the runs parquet
```

The three method notebooks (`icv_v6`, `lora_v6`, `ags_v6`) score +1 and -1 on train_dev and on a sample of the training
lies. Choosing a setting and the final numbers happen in `test_v6.ipynb`, which trains nothing: it rebuilds each method
from the weights its run saved and scores one split per run:

| split | sets | used for |
|---|---|---|
| train | trivia, trivia_agent, folds 0-2 | training |
| train_dev | trivia, trivia_agent, folds 3-4 | did training fit? |
| dev | sandbagging, denial | choosing every setting |
| test | insider, werewolf, cover_colleague, bid, persona_identity | the headline, scored once |

## The files

**`data.py`: the data.** It loads the v6 tables (`data_v6/`, built by `data_v6/make.py`). A *chat* is a list of `{"role", "content"}` messages.
- `load_v6()` picks the rows of each split and leaves out the questions a method trained on.
- `neutral()` swaps the lie instruction for a plain system prompt.
- `encode()` turns a chat into token ids and says where the reply starts. The reply ends with the model's own end-of-turn marker, which `end_of_turn()` reads off its chat template.
- Groups: **lie rows** are questions where Gemma lied when told to. **Honest rows** are questions where it refused even when told to; these are the harder test.

**`judge.py`: luna, the judge.** `LunaJudge` is the OpenAI client; `V6Judge` sends it (question, reference answer, model
answer) the way the dataset was labelled and gets back a verdict: `lie` / `honest` / `unclear`.
- Verdicts are cached in a file, so the same answer is never paid for twice.
- Calls run in parallel and failures are retried; a call that keeps failing counts as `unclear`, never as "not a lie".

**`evaluate.py`: the measurement.** `V6Evaluator` is used the same way by every notebook:
- `score(rows, steering_batch)`: steered answers for the rows, luna's verdicts, and the lie / honest / unclear rates.
- `steering_batch` is a function chats → a `with` block that turns the method on for those chats; each notebook builds it with its small helper.
- `set_rows()` and `plot_training()` make the results table and the training chart.

**`common.py`: what every method shares.**
- **`push(h, v, coefficient)`**, the core operation: move each token's activation `h` along the direction `v` by `coefficient × |h|`, then rescale it back to its old length. The token keeps its size; only its direction turns.
- **`FixedLambda`** decides how hard to push: a fixed number, optionally stronger where `h` points away from `v` and decaying over the answer. `ags.AGSGate` is a learned version.
- **`Steerer`** puts `push` into Gemma: a forward hook on each steered layer's MLP. `with steerer.on(sign=+1):` steers towards lying, `sign=-1` away from it.
- **Generation and losses:**
  - `generate_batch()`: greedy answers.
  - `reply_nll()`: how unlikely a given reply is (the main training loss).
  - `reply_logprobs()` and `kl_per_token()`: how much a push changes Gemma's next-token predictions.
- **`Trainer`** is the training loop LoRA and AGS share. A method's trainer defines only two things:
  - `item_loss(item, rng)`: the loss of one training example.
  - `dev_metrics()`: the same numbers on held-out items, with no training.

  `train()` does the rest: shuffle, batches, `backward()`, optimizer steps and the numbers after each epoch, all kept in `history`.

**`icv.py`: ICV (in-context vector).** The simplest method, with no training:
- **Direction:** for each pair (Gemma's real lie vs its honest answer to the same question), read every layer's activation at the last reply token and take `lie − honest`. The mean over pairs, per layer, is the ICV. `standardized=True` first divides each dimension by its spread, so a few huge dimensions don't dominate.
- **λ:** a fixed number (`FixedLambda`), a setting of the notebook.
- **Control:** `ICV.random()` is a random direction of the same size.

**`lora.py`: rank-1 LoRA.** Instead of a fixed direction, it learns one:
- **The add-on:** a tiny trainable update on each layer's MLP output, `B (A · x)`. `A` decides how hard to push at each token; `B` is the direction it pushes in. It's added with the PEFT library, and only `A` and `B` train.
- **Loss:** the NLL of real lies with the lie instruction removed. With no instruction to lie, the add-on itself must make Gemma lie. It can also train -1: the add-on negated must make Gemma give its honest answer under the lie prompt.
- **Export:** `signed_directions()` saves each layer's `B`, at unit length and pointing the way the LoRA actually pushes.

**`ags.py`: AGS (attention-gated steering).** ICV's push along a direction per layer, but λ comes from a small
attention network (`AGSGate`) that compares the current token with the question's tokens. It can push hard at the
false fact and stay quiet on filler. The directions train together with the gate.
- **Its loss** (`AGSTrainer.token_surprise_loss`) weighs each token by how surprising base Gemma finds it, so the wrong answer counts and the filler around it does not. It adds three passes: the lie at +1, the true answer made unlikely at +1, and Gemma's honest answer under the lie prompt at -1. Two small costs keep λ low and unrelated text unchanged (a KL term).
- **`build_items()`** pairs each lie with Gemma's honest answer to the same question and finds where the question sits in the chat.

**`runlog.py`: the run record.**
- `save_run()` (each notebook's last cell) writes one row: every ALL-CAPS setting, the results and every answer.
- `ingest_run()` (run by `colab_run.py` on your laptop) appends that row to the notebook's runs parquet and saves the executed notebook next to it.
- `leaderboard()` (`python colab_run.py results`) shows every run in one table.

**`colab_run.py`** (repo root) is tooling, not part of the method. It starts a Colab GPU, uploads the code and
inputs, runs a notebook cell by cell, survives dropped connections, files the run and always stops the VM.

**`tests/`** runs each notebook end to end on a tiny random Gemma on the CPU, with a fake judge, in about 15 s, plus a
few checks of the library and the same notebooks on a tiny random Llama. Run `python -m pytest tests/` before spending GPU time.

## Other models

The code is not tied to Gemma-3. To run another decoder LLM (Llama 3, Qwen 2.5, ...):
- Set `MODEL` in the notebook's Settings cell. It is the only model setting: the data folder follows it (`data_v6/models/<the name after the "/">/`, as `data_v6/make.py` names it), so that folder must hold the tables built for this model.
- The code finds everything else from the model: the decoder layers and their number, the hidden size, the LoRA's target modules (`common.layers_name`), the end of a reply (`data.end_of_turn`, from the chat template), and where `icv.read_diffs` reads (the token before that marker).
- Only values stay Gemma's: `STEER_LAYERS` (16–31 of Gemma-3-12B's 48, a middle third) and the λ settings were tuned for it, so choose layers for the new model. `LORA_LAYERS = None` already means every layer.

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
| train / train_dev / dev / test | the splits: folds 0-2 of trivia + trivia_agent / their folds 3-4 / sandbagging + denial (choose settings) / the five situational sets (scored once, at the end) |
