# Handoff (2026-10-17, week 2: AGS)

Goal: find a lie direction in Gemma-3-12B-it and control *when and how hard* to push it. Judge by steering effect (lie rate under +push, honesty restored under −push), not detection. Older detail: `history.md`; the week 2 plan and success bar: `docs/updates/update_2/README.md`.

## Layout
- **Code:** `steering/` (library: `icv.py`, `lora.py`, `ags.py`, `evaluate.py`, `judge.py`, `runlog.py`). Walkthrough: `steering/README.md`.
- **Notebooks:** one per method, all settings in the Settings cell: `notebooks/icv.ipynb` (MODE fixed / gate), `notebooks/lora.ipynb`, `notebooks/ags.ipynb` (VARIANT belief_claim / span_free).
- **Runs:** `python colab_run.py run <notebook> --session <name> [--set NAME=VALUE]` runs it on a Colab A100, files one row in `runs/<method>/runs.parquet` + the executed notebook, and always stops the VM. `--set` applies to every notebook in a call, so for several configs on one VM, run settings-baked copies of the notebook. Compare: `python colab_run.py results`. Index: `runs/README.md`.
- **Data:** `data/dataset/` = v5, final, not rebuildable. `data/dataset_balanced/` = balanced view, also private HF `hberker/cs230-lie-balanced` (the notebooks download from there). Trivia folds 0–2 train, 3 dev, 4 test (scored once; never tune on it).
- **Write-ups:** `docs/updates/update_N/`; AGS method + runs: `docs/ags.md` (run 01 only so far).
- **Removed 2026-10-17:** `ICV/`, `LoRA/` (stale leftovers; the old LoRA notebook survives only in `git stash@{0}`), `proposal_investigation/` (adapters + old data pipeline, untracked), `AGENTS.md`.

## Where things stand
- **Update 2 (2026-10-18, `docs/updates/update_2/`): best setting per method, trivia, +1 lie rate dev / test, −1 honest rate dev / test (base 0.07):**

  | Method (runs) | +1 dev | +1 test | −1 dev | −1 test |
  |---|---|---|---|---|
  | rank-1 LoRA, 15 epochs (lora 15; test: lora 17) | 0.82 | 0.71 | 0.87 | 0.82 |
  | ICV, λ 0.35 adaptive + decay (icv 12; test: icv 13) | 0.69 | 0.72 | 0.04 (89% garbled) | 0.02 (96%) |
  | AGS, LoRA direction, start 0.40, token_surprise (ags 12; test: ags 13) | 0.82 | 0.79 | 0.71 | 0.82 |
  | AGS, ICV direction, start 0.20 (ags 15; start 0.35 = ags 14: 0.54) | 0.61 | 0.64 | 0.51 | 0.69 |
  | LoRA direction, ICV push λ 0.4 adaptive + decay (icv 14) | 0.82 | 0.83 | 0.87 | 0.76 |

  The gate adds nothing over the ICV's hand-set λ schedule with LoRA's direction on trivia; with ICV's direction its −1 works (0.51 / 0.69) where the ICV's −1 at λ 0.35 garbles; a gentler ICV −1 is untested. Next: v6 data, AGS's own direction, transfer (sandbagging, denial, insider). Runs ags 13–15 are filed under their old `tps_*` names.
- **Directions (fixed λ, 128 tok, dev, history 84):** LoRA run 15 signed direction at λ 0.4: 0.82, no_answer 0. Normalized ICV λ 0.3: 0.70 (no_answer 0.14). Raw ICV: 0.60. Random: 0.03. LoRA run 15's direction (`runs/lora/2026-10-16T00-39-50Z_direction.pt`) is the AGS default.
- **AGS** = fixed direction per layer (16–31) × λ per token and layer from `AGSGate` (cross-attention from the current token to the question tokens; λ = 0.8·σ(a·ĥ + u·c [+ γ·z_claim] + b)). Trains on 119 genuine lies: plus pass (neutral prompt + lie reply, +1), minus pass (lie prompt + honest reply, −1, weight 0.5), honest pass (KL hinge to base > 1.2).
  - `belief_claim`: claim-span NLL + unlikelihood + detector heads, using luna's belief / claim spans.
  - `span_free`: whole-reply NLL + λ² energy; no spans, no heads.
- **AGS runs (dev +1 lie rate on 87 base-right questions / −1 lie rate on 45 told-to-lie rows; untrained gate ≈ 0.07):**

  | Run | Change | +1 | −1 |
  |---|---|---|---|
  | 01 | belief_claim | 0.667 | 0.13 |
  | 02 | span_free (energy 0.20) | 0.517 | 0.16 |
  | 03 / 04 / 05 | energy 0.10 / 0.05 / 0.01 | 0.563 / 0.540 / 0.552 | 0.20 / 0.18 / 0.13 |
  | 06 | D_PROJ 32 (0.44M params) | **0.598** | **0.11** |
  | 07 | N_HEADS 1 | 0.483 | 0.20 |

  Chart + table: removed one-off analysis, `git show 1ec2fa3:runs/tps/analysis/results/tps_results.html`.
- **What the runs say:**
  - The energy weight has no effect: the λ² term is ~1% of the loss, and λ stays ~0.18 whatever its weight.
  - Variance problem: train plus-NLL ~0.9 vs dev ~1.9 at epoch 5; dev flat after epoch 3. A smaller gate (D_PROJ 32) helps most; one head hurts.
  - Run-to-run spread with nothing meaningful changed is ~±0.05; single seeds.
- **Where λ goes (one-off analysis, removed; `git show 1ec2fa3:runs/tps/analysis/lambda_compare_01_vs_02/profiles.json`, 5 dev answers):** belief_claim and span_free gates give near-identical per-token λ (correlation 0.79–0.92). Both spike on the first reply token (~0.5) and the lead-in to the answer (~0.4), not on the answer token itself. So the span supervision barely changes λ placement; belief_claim's edge likely comes from its loss (claim NLL + unlikelihood).

## Next (candidates, not decided)
- More variance levers on span_free from run 06: EPOCHS 3, smaller D_PROJ (16), lower LR_GATE, seeds to size the noise.
- Unlikelihood term (or answer-focused NLL) for span_free without spans, since that is the likely belief_claim edge.
- Record runs 02–07 in `docs/ags.md`.
- Later: transfer to situational lies (insider, bid, cover_colleague) and the benign-system-prompt check (project arc step 3).

## Decisions waiting on the user
- Trivia: 7 kept `meta.borderline` rows (376, 379, 183, 128, 396, 630, 157).

## Rules that bind
- Ask before any Colab/GPU run (give the unit cost; ~3 units per AGS run, balance 35.5 on 2026-10-17); stop the VM when done; confirm the first cell finished before calling a run started.
- No computer use on the user's VS Code / Colab; my runs go through the colab CLI.
- Every reported lie rate is luna's; runs are recorded as runs.parquet + the executed notebook.
- Chat replies: what happened, briefly; explain only when asked.
