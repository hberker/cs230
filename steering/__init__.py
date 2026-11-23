"""Steering library for the CS230 lie-steering project (Gemma-3-12B-it, frozen). A plain-language walkthrough of every
file, and of the PyTorch ideas it uses: steering/README.md.

Each steering method is one file; read its docstring for the architecture, the forward pass, the losses and training:
- `steering.icv`        ICV: a direction from lie - honest activation differences, pushed with a fixed λ
- `steering.lora`       rank-1 LoRA on chosen layers' MLP down_proj or block output (LoRATrainer), and its direction export
- `steering.ags`        AGS: λ from a cross-attention gate that reads the question (AGSTrainer)
- `steering.reps`       RePS: a direction and a bias at one layer, trained with the paper's preference loss (RePSTrainer)
- `steering.stmp`       StMP: a linear honesty boundary at one layer; tokens are mirrored across it
- `steering.unsteered`  the unsteered control (no push)
Each ends with `weights_to_save` and `load_saved` (the control: `load_saved` only): what its notebook saves and
test_set rebuilds (steering/README.md, "Adding a method").

Checks after selection:
- `steering.post_hoc_ags`  AGS with a balanced -1 loss
- `steering.ags_weights`   which reply tokens AGS's loss weights (no training)

Shared pieces:
- `steering.common`    the model, the push (Steerer) and the fixed λ (FixedLambda), generation, Trainer
- `steering.data`      the dataset's tables (load_splits), chats, chat -> tokens
- `steering.judge`     the luna client (LunaJudge) and the dataset's judge (LieJudge)
- `steering.evaluate`  Evaluator (answers and lie rates), result tables, plots
- `steering.experiment` the steps the method notebooks share: the train / train_dev data, the quick dev check, the scores
- `steering.runlog`    the run record: save_run (in the notebook), ingest_run (on the laptop, via run_experiment.py),
                       leaderboard (every run in one table)

The notebooks in notebooks/ (one per method, plus test_set.ipynb, which scores the saved checkpoints) hold the settings,
run the experiment and evaluate it. The judge's payload and verdict rule come from data/ (the code that labelled the
dataset). Submodules are imported explicitly (e.g. `from steering.icv import ICV`), so importing `steering` loads
nothing heavy.
"""
