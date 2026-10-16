"""Steering library for the CS230 lie-steering project (Gemma-3-12B-it, frozen). A plain-language walkthrough of every
file, and of the PyTorch ideas it uses: steering/README.md.

Each steering method is one file; read its docstring for the architecture, the forward pass, the losses and training:
- `steering.icv`   ICV: a direction from lie − honest activation differences; fixed λ, or a learned λ (GateTrainer)
- `steering.lora`  rank-1 LoRA on every MLP down_proj (LoRATrainer) and its signed direction export
- `steering.tps`   TPS: λ from a cross-attention gate that reads the question (TPSTrainer)

Shared pieces:
- `steering.common`    Gemma, the push (Steerer) and the λ modules (FixedLambda, LinearGate), generation, Trainer
- `steering.data`      the trivia datasets, chats, chat -> tokens
- `steering.judge`     the luna judge (correct / lie / no_answer)
- `steering.evaluate`  answers, lie rates, the honesty check, printing and plots
- `steering.runlog`    the run record: save_run (in the notebook), ingest_run (on the laptop, via colab_run.py),
                       leaderboard (every run in one table)

The notebooks (ICV/icv.ipynb, LoRA/lora.ipynb, TPS/tps.ipynb) hold the settings, run the experiment and evaluate it.
Submodules are imported explicitly (e.g. `from steering.icv import ICV`), so importing `steering` loads nothing heavy.
"""
