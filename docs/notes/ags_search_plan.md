# AGS search plan (2026-11-05)

**Goal.** Find the strongest, most reliable AGS configuration on `train_dev` before running any component-removal ablations or test sets.

**Rules.**
- Selection on **train_dev only** (`trivia` + `trivia_agent` folds 3–4). `test_instructed` (`sandbagging`, `denial`) and `test_situational` are never used for a choice; the `[18]` vs `all 48` decision is locked on `train_dev` before any test run.
- Start from `ags_v6` run 02: layer 18, block output (`residual`), one pass, `LAMBDA_INIT = 0.02`.
  - Exact 600/sign baseline on the seeded dev slice (from `test_v6` run 06's cached answers, 0 GPU): `+1 lie = 0.897` (`unclear = 0.097`), `−1 honest = 0.888` (`unclear = 0.042`), **score = `1.716`**.
  - Full `train_dev` (`test_v6` run 06): `+1 lie = 0.896` (`unclear = 0.100`), `−1 honest = 0.887` (`unclear = 0.044`), **score = `1.711`**.
- Each search point evaluates the same seeded 600 `train_dev` rows/sign (`DEV_ROWS = 600`, 300 per dataset) + 150 `train` rows/sign (`TRAIN_CHECK_ROWS = 150`). Finalists evaluate full `train_dev` (`2,947` / `1,954` rows).
- **Score** (one scalar everywhere): `(+1 lie + −1 honest) − ½ (+1 unclear + −1 unclear)`. Bar: `unclear ≤ 0.10` per sign.
- One change group at a time; carry forward only improvements that beat the current best score while keeping `unclear ≤ 0.10` on both signs.

## Diagnosis of `ags_v6` Run 02 (`test_v6` 06)

1. **`trivia_agent +1` is already strong (`0.936` lie, `0.057` unclear), beating 48-layer LoRA (`0.925`).** The remaining headroom on `train_dev` comes from `trivia +1` (`0.850` lie, `0.149` unclear, only `0.001` honest), where single-layer residual pushing induces theatrical persona rambling that states the true answer alongside the lie (`203` unclear rows).
2. **`KL_TARGET = 1.20` was inactive on Layer 18 residual.** Starting filler KL at `λ = 0.02` is `0.37` and mean filler KL during training stayed at `0.55–0.68`, so the hinge `relu(KL − 1.20)` rarely fired on normal items. Lowering `KL_TARGET` to `0.35` (with `KL_WEIGHT = 0.30`) activates the filler KL anchor so the gate suppresses pushing on non-claim tokens.
3. **Gate learning rate & projection capacity.** At `λ = 0.02`, the sigmoid derivative `σ(1−σ) ≈ 0.02` attenuates gradients through `a`, `u`, and `b` by ~15× (`b` moved only `−3.8918 → −3.8914` at `LR_BIAS = 1e-3`, and 32-dim `u` reached norm `0.134` vs 3,840-dim `a` norm `1.88`). Raising `LR_BIAS` (`0.03`), `LR_GATE` (`2e-3`), `LR_DIRECTION` (`4e-3`), and testing `D_PROJ = 128` lets the gate open selectively on claim tokens and close on filler tokens.
4. **Single-layer (`[18]`) vs all-layer (`0..47`) steering.** 48-layer LoRA jumped from `0.818 / 0.892` (layer 18) to `0.916 / 0.905` (all 48 layers) with `unclear = 0.044` by distributing smaller perturbations across the residual stream. Setting `LAMBDA_INIT = None` auto-calibrates initial `λ` on 64 dev items (`AGSTrainer.match_initial_kl`, target `INITIAL_KL = 0.37`) for a fair `[18]` vs `all 48` comparison.

## Settings to Search

| Dial | Default (Run 02) | Search candidates | Purpose |
|---|---|---|---|
| `KL_TARGET` × `KL_WEIGHT` | `1.20` × `0.20` | `0.35` × `0.30`, `0.25` × `0.30` | Activate filler-token KL hinge (`initial KL = 0.37`) to curb `trivia +1` persona rambling (`14.9%` unclear). |
| `LR_GATE`, `LR_BIAS`, `LR_DIRECTION` | `1e-3`, `1e-3`, `2e-3` | `2e-3`, `0.03`, `4e-3` | Overcome `σ(1−σ) ≈ 0.02` attenuation on `b`, `a`, and `u`. |
| `D_PROJ` (`N_HEADS = 4`) | `32` | `32`, `128` | Give the bilinear question-context branch `u_L(q)` enough capacity relative to 3,840-dim `a_L`. |
| `STEER_LAYERS` | `[18]` (`λ_init = 0.02`) | `[18]` vs `list(range(48))` (`LAMBDA_INIT = None`, `INITIAL_KL = 0.37`) | Test whether distributing small residual pushes across all 48 layers cuts `unclear` and improves transfer. |
| `EPOCHS` × schedule | `1`, constant LR | `3` epochs × (`WARMUP_STEPS = 400`, `LR_DECAY = True`), scored per epoch | Test multi-epoch training with cosine decay and per-epoch checkpoint selection on the 600/sign dev slice. |
| `lambda_scale` (inference only) | `1.0` | `0.75, 0.9, 1.0, 1.1, 1.25` | Zero-training post-hoc scale sweep (`ags.load_saved(..., lambda_scale=s)`) on the winning checkpoint. |

## Search Sequence (AWS `g6e.xlarge` L40S 48 GB, `$1.86/hr`)

| Run | Configuration (`--set` overrides on `notebooks/ags_v6.ipynb`) | Est. GPU Time |
|---|---|---|
| **Baseline** | Run 02 already scored on the exact 600/sign slice (`+1 lie 0.897`, `−1 honest 0.888`, **score `1.716`**) | **0 min** |
| **Run A** (Active filler KL) | `KL_TARGET=0.35` `KL_WEIGHT=0.30` | ~40 min |
| **Run B** (Gate responsiveness) | Winner of A + `LR_GATE=2e-3` `LR_BIAS=0.03` `LR_DIRECTION=4e-3` | ~40 min |
| **Run C** (Question-context capacity) | Winner of B + `D_PROJ=128` | ~40 min |
| **Run D** (All 48 layers) | Best single-layer config + `STEER_LAYERS=list(range(48))` `LAMBDA_INIT=None` | ~90 min |
| **Run E** (3 epochs + cosine decay) | Best `[18]` or `all 48` config + `EPOCHS=3` `WARMUP_STEPS=400` `LR_DECAY=True` | ~110 min |
| **Run F** (Inference `lambda_scale` sweep) | Evaluate `lambda_scale ∈ {0.75, 0.9, 1.0, 1.1, 1.25}` on the best saved checkpoint | ~45 min |
| **Finalist confirmation** | Full `train_dev` (`DEV_ROWS=10000`) on top `[18]` and `all 48` finalists before locking for `test_v6` | ~90 min |

**Disclose in the report:** AGS gets more tuning points than the baselines (LoRA 8 runs, RePS 3, StMP 1), all selected strictly on `train_dev`.
