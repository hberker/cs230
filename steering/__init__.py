"""Steering library for the CS230 lie-steering project (Gemma-3-12B-it, frozen). A plain-language walkthrough of every
file, and of the PyTorch ideas it uses: steering/README.md.

Each steering method is one file; read its docstring for the architecture, the forward pass, the losses and training:
- `steering.icv`   ICV: a direction from lie - honest activation differences, pushed with a fixed λ
- `steering.lora`  rank-1 LoRA on every MLP down_proj (LoRATrainer) and its signed direction export
- `steering.ags`   AGS: λ from a cross-attention gate that reads the question (AGSTrainer)
Each ends with `weights_to_save` and `load_saved`: what its notebook saves and test_v6 rebuilds (steering/README.md,
"Adding a method").

Shared pieces:
- `steering.common`    the model, the push (Steerer) and the fixed λ (FixedLambda), generation, Trainer
- `steering.data`      the v6 tables (load_v6), chats, chat -> tokens
- `steering.judge`     the luna client (LunaJudge) and the v6 judge (V6Judge)
- `steering.evaluate`  V6Evaluator (answers and lie rates), result tables, plots
- `steering.experiment` the steps the method notebooks share: the train / train_dev data, the quick dev check, the scores
- `steering.runlog`    the run record: save_run (in the notebook), ingest_run (on the laptop, via colab_run.py),
                       leaderboard (every run in one table)

The notebooks (notebooks/icv_v6.ipynb, lora_v6.ipynb, ags_v6.ipynb, test_v6.ipynb) hold the settings, run the
experiment and evaluate it. The judge's payload and verdict rule come from data_v6/ (the code that labelled the dataset).
Submodules are imported explicitly (e.g. `from steering.icv import ICV`), so importing `steering` loads nothing heavy.
"""
