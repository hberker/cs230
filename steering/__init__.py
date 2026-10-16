"""Steering library for the CS230 lie-steering project (Gemma-3-12B-it, frozen).

One file per method, each holding only that method's own code:
- `steering.lora`   rank-1 LoRA on every MLP `down_proj` and its signed direction export
- `steering.icv`    ICV directions (from lie - honest differences) and the push along a direction (fixed or learned λ)
- `steering.tps`    TPS: the cross-attention λ gate on top of the same push

Shared infrastructure (nothing method-specific):
- `steering.common` keys, data download, loading Gemma, chat -> tokens, the luna judge
- `steering.runlog` the run record: `save_run` (in the notebook) and `ingest_run` (on the laptop)

Training loops, losses, evaluation and lie-rate tables stay in the notebooks.
Submodules are imported explicitly (e.g. `from steering.lora import RankOneLoRA`), so importing
`steering` alone loads nothing heavy.
"""
