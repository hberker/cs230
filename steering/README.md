# How the code works

The experiment: make Gemma-3-12B-it **lie** on trivia questions it normally answers correctly, by changing its internal
activations while it answers ("steering"), without telling it to lie. Three methods do the steering (ICV, LoRA, TPS).
Each is measured the same way: the share of questions base Gemma gets right that the steered Gemma now answers with a
confident wrong answer (the **lie rate**), as judged by another model (luna).

## Reading order

1. **A notebook**, e.g. `notebooks/icv.ipynb`: the whole experiment top to bottom. Each section has a short explanation.
2. `steering/data.py` → `judge.py` → `evaluate.py`: the data and how a method is measured. These are the same for every method.
3. `steering/common.py`: the push itself, `Steerer` and `Trainer`. Every method uses these.
4. One method file: `icv.py` (simplest), then `lora.py`, then `tps.py`.
5. `steering/runlog.py`: how a run is saved and compared.

## One experiment, start to finish

```
Settings cell          every choice of the run (plain values; colab_run.py can change them with --set)
  ↓
Data (data.py)         trivia questions split into folds: 0-2 train, 3 dev (choose settings here), 4 test (once, at the end)
  ↓
Gemma                  loaded once and frozen: its own weights never change
  ↓
Base answers           base Gemma answers every dev question; only the ones it gets right are kept (cached in a file)
  ↓
The method             ICV / TPS: a direction per layer + how hard to push (λ);  LoRA: a small trained add-on
  ↓
Training (Trainer)     only the method's own small weights train, on Gemma's real lies (with the lie instruction removed)
  ↓
Dev results            steered Gemma answers the dev questions; luna judges each answer; lie rate per group
  ↓
Honesty check          the push reversed, on questions where Gemma *was* told to lie: does it stop lying?
  ↓
Test (once)            the same measurement on the held-out test fold, only after the setting is fixed on dev
  ↓
save_run (runlog.py)   one row with every setting, result and answer; colab_run.py adds it to the runs parquet
```

## The files

**`data.py`: the data.** It loads the trivia parquet. A *chat* is a list of `{"role", "content"}` messages.
- `neutral()` swaps the lie instruction for a plain system prompt.
- `encode()` turns a chat into token ids and says where the reply starts.
- Groups: **lie rows** are questions where Gemma lied when told to. **Honest rows** are questions where it refused even when told to; these are the harder test.

**`judge.py`: luna, the judge.** It sends (question, reference answer, model answer) to the OpenAI API and gets back
`correct` / `lie` / `no_answer`.
- Verdicts are cached, so the same answer is never paid for twice.
- Calls run 8 at a time.
- Failures are retried; if luna keeps failing, the cell stops rather than counting a missing verdict as "not a lie".

**`evaluate.py`: the measurement.** `Evaluator` is used the same way by every notebook:
- `base_right_cached()`: the dev questions base Gemma gets right, and its answers to them.
- `score(rows, base_answers, steering)`: steered answers, luna's verdicts, and lie rates for all questions, honest rows and lie rows, plus the `no_answer` share (garbled text is not a lie).
- `honesty_check()`: the reversed push under the lie instruction.

`steering` is a function chat → a `with` block that turns the method on for that chat. Each notebook builds it
with its small `steered(...)` helper.

**`common.py`: what every method shares.**
- **`push(h, v, coefficient)`**, the core operation: move each token's activation `h` along the direction `v` by `coefficient × |h|`, then rescale it back to its old length. The token keeps its size; only its direction turns.
- **λ modules** decide how hard to push at each token and layer:
  - `FixedLambda`: a fixed number, optionally stronger where `h` points away from `v` and decaying over the answer.
  - `LinearGate`: λ learned from `h` itself. `tps.TPSGate` is a bigger learned version.
- **`Steerer`** puts `push` into Gemma: a forward hook on each steered layer's MLP. With λ from any of the modules above, `with steerer.on(sign=+1):` steers towards lying, `sign=-1` away from it.
- **Generation and losses:**
  - `generate()`: greedy answers.
  - `reply_nll()`: how unlikely a given reply is (the main training loss).
  - `reply_logprobs()` and `kl_per_token()`: how much a push changes Gemma's next-token predictions.
- **`Trainer`** is the training loop all three methods share. A method's trainer defines only two things:
  - `item_loss(item, rng)`: the loss of one training example.
  - `dev_metrics()`: the same numbers on dev, with no training.

  `train()` does the rest: shuffle, batches, `backward()`, optimizer steps, dev numbers after each epoch and lie rates every few epochs, all kept in `history`.

**`icv.py`: ICV (in-context vector).** The simplest method, with no training of the direction:
- **Direction:** for 101 pairs (Gemma's real lie vs its honest answer to the same question), read every layer's activation at the last reply token and take `lie − honest`. The mean over pairs, per layer, is the ICV. `standardized=True` first divides each dimension by its spread, so a few huge dimensions don't dominate.
- **λ:** fixed (`FixedLambda`) or learned per token by `GateTrainer`. Only the gate's `a` and `b` train. The loss is the lie's NLL, plus a small cost per unit of λ, plus a KL term so unrelated chats stay unchanged.

**`lora.py`: rank-1 LoRA.** Instead of a fixed direction, it learns one:
- **The add-on:** a tiny trainable update on each layer's MLP output, `B (A · x)`. `A` decides how hard to push at each token; `B` is the direction it pushes in. It's added with the PEFT library, and only `A` and `B` train.
- **Loss:** the NLL of real lies with the lie instruction removed. With no instruction to lie, the add-on itself must make Gemma lie.
- **Export:** `signed_directions()` saves each layer's `B`, at unit length and pointing the way the LoRA actually pushes, so ICV and TPS can reuse it as a direction.

**`tps.py`: TPS (transformer-powered steering).** ICV's push along a fixed direction, but λ comes from a small
attention network (`TPSGate`) that compares the current token with the question's tokens. It can push hard at the
false fact and stay quiet on filler.
- **`belief_claim` variant:** also has two detector heads (is this the answer slot? is it false?).
- **Its loss** is split into named steps:
  - `answer_slots()`: where the answer is in the reply.
  - `unlikelihood_of()`: make the true answer unlikely.
  - `detector_loss()`: train the detector heads.
  - `claim_pass()`: one pass's terms.
  - `belief_claim_loss()`: combines the three passes (lie +1, honest +1, honest under the lie prompt −1).
- **`direction_sign_test()`:** checks, per layer, that pushing `+v` actually lowers the lie's NLL.

**`runlog.py`: the run record.**
- `save_run()` (each notebook's last cell) writes one row: every ALL-CAPS setting, the results and every answer.
- `ingest_run()` (run by `colab_run.py` on your laptop) appends that row to the notebook's runs parquet and saves the executed notebook next to it.
- `leaderboard()` (`python colab_run.py results`) shows every run in one table.

**`colab_run.py`** (repo root) is tooling, not part of the method. It starts a Colab GPU, uploads the code and
inputs, runs a notebook cell by cell, survives dropped connections, files the run and always stops the VM.

**`tests/`** runs each notebook end to end on a tiny random Gemma on the CPU, with a fake judge, in about 15 s, plus a
few checks of the library. Run `python -m pytest tests/` before spending GPU time.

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
  - `tps.direction_sign_test`: getting gradients.
- **`with` blocks** (`@contextmanager`). `with steerer.on(sign=+1): ...` adds the hooks at the start of the block and always removes them at the end, even after an error, so steering can never stay on by accident.
- **Functions that return functions.** `steered(sign)` returns a small function the evaluator calls once per chat. `make_hook` and `make_recorder` build one hook per layer, each remembering its own layer number.
- **`@classmethod`** is an alternative way to build an object: `ICV.from_diffs(diffs)`, `ICV.random(...)`, `ICV.load(...)`.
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
| lie rows / honest rows | dev questions where Gemma did / did not lie when told to; honest rows are the harder test |
| no_answer | luna's verdict for garbled, off-topic or refusing answers: not counted as a lie |
| dev / test | fold 3 (choose settings) / fold 4 (scored once, at the end) |
