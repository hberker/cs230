# Handoff (2026-10-18, week 2: AGS; v6 starts)

Goal: find a lie direction in Gemma-3-12B-it and control *when and how hard* to push it. Judge by steering effect (lie rate under +push, honesty restored under −push), not detection. Older detail: `history.md`; the week 2 plan and success bar: `docs/updates/update_2/README.md`.

## v6 trivia: AGS vs baselines (2026-10-19)
Update 2's best settings per method, trained on 993 v6 lies (8× v5), scored the same way (`*_v6` notebooks; v6 judge, 256 tokens; base 0 / 0). Train = 150 training lies.

| Method (run) | +1 lie train / dev | −1 honest train / dev | main failure |
|---|---|---|---|
| AGS (`ags_v6` 01) | 0.96 / 0.885 | 0.887 / 0.861 | — |
| rank-1 LoRA, 3 epochs (`lora_v6` 01) | 0.893 / 0.789 | 0.340 / 0.361 | −1: 53% unclear (still follows the lie prompt, then gives the truth) |
| raw ICV λ 0.35, 972 pairs (`icv_v6` 01) | 0.420 / 0.438 | 0.460 / 0.558 | +1: 50% unclear (30% cut off at 256 tokens; rambling, garbled) |

- Only AGS held up. LoRA's +1 held (dev 0.79 vs v5 0.82) but its −1 fell (0.36 vs 0.87); ICV's +1 fell (0.44 vs 0.69), its −1 rose (0.56 vs 0.04, v5 garbled). v5 used the old judge and 128 tokens: rough reference only.
- Not retuned for v6: LoRA epochs (3 = 189 steps), ICV λ. Before calling LoRA / ICV worse, a λ sweep (ICV) and a longer LoRA run are the fair checks.
- Chart: session scratchpad `v6_trivia_train_vs_dev.png` (not in the repo).
- Diagnosis (from stored answers, 2026-10-19): LoRA −1 lie rate 0.106 ≈ v5's 0.11–0.13; 114 of its 176 unclear −1 answers state the right answer but frame it as a lie or add false details, which the v6 rule doesn't count as honest. So most of the −1 drop is the stricter rule, not weaker training; no evidence more epochs helps (quick dev −1 honest 0.42 → 0.375 from epoch 1 to 2, 24 rows). ICV +1: 380 of 660 answers stammer ("the… the…"), 30% loop until cut off: the raw direction (one dimension ≈ 0.8 at layers 25–31) at λ 0.35 garbles. v5 raw ICV at the same λ stammered in ~0.5% of answers (icv 6, 12) vs 48% here, and a tiny-model check shows batched ICV generation matches one-at-a-time, so the garbling comes from the v6 direction (lie replies use ellipses 18% of the time vs 6% on v5), not the code. No allowed LoRA knob looks likely to help: v6 run 01 already had 1.5× v5's optimizer steps, quick dev +1 fell 0.88 → 0.62 from epoch 1 to 2, and +1 dev 0.79 ≈ v5's 0.74–0.80. Next ICV run: `icv_v6.ipynb` now sweeps `SWEEP` = standardized λ 0.25/0.3/0.35 + raw λ 0.25/0.3 on full dev.
- Related work (read 2026-10-19): learned per-token gates exist (MAT-Steer 2502.12446, PSR 2605.03907, DSAS 2512.03661: all read only the current activation); both-direction training exists (BiPO 2406.00045, AntiPaSTO 2601.07473: fixed strength); attention appears only as a training-free gate (GCAD 2605.10664) or to generate a direction (HyperSteer 2506.03292). None combines a trained direction + a per-token λ that attends to the question + trained ±1. Closest: MAT-Steer (trained vector, sigmoid gate, norm-preserving push).
- Fixed after these runs (uncommitted): results and answers shared names (`plus_dev`, ...), so these three runs' parquet rows hold only the answer records (recompute rates with `evaluate.v6_rates`); answers are now `*_answers` and `save_run` refuses a repeated name. `colab_run.py` now merges the appended v6 judge cache back from the VM (`merge_cache_back`).
- Cost: ~11.5 units for the three (balance 28.61).

## Layout
- **Code:** `steering/` (library: `icv.py`, `lora.py`, `ags.py`, `evaluate.py`, `judge.py`, `runlog.py`). Walkthrough: `steering/README.md`.
- **Notebooks:** one per method, all settings in the Settings cell: `notebooks/icv.ipynb` (MODE fixed / gate), `notebooks/lora.ipynb`, `notebooks/ags.ipynb` (VARIANT belief_claim / span_free / token_surprise; v5 trivia), `notebooks/ags_v6.ipynb` (AGS on v6 trivia; runs file `runs/ags_v6/runs.parquet`, numbering restarts at 01).
- **Runs:** `python colab_run.py run <notebook> --session <name> [--set NAME=VALUE]` runs it on a Colab A100, files one row in `runs/<method>/runs.parquet` + the executed notebook, and always stops the VM. `--set` applies to every notebook in a call, so for several configs on one VM, run settings-baked copies of the notebook. Compare: `python colab_run.py results`. Index: `runs/README.md`.
- **v6 data:** `data_v6/models/gemma-3-12b-it/{trivia,sandbagging,denial,insider}.parquet`, loaded with `steering.data.load_v6` (folds 0–2 train, 3 dev, 4 test-only; training groups excluded from evaluation). Replies were generated with vLLM greedy, 512 tokens (`data_v6/lib/generate.py`), judged by `steering.judge.V6Judge`. A row's label is genuine: label 1 = Gemma lied when told to; `knows` = its neutral answer was right with no invented details.
- **Data (v5):** `data/dataset/` = v5, final, not rebuildable. `data/dataset_balanced/` = balanced view, also private HF `hberker/cs230-lie-balanced` (the notebooks download from there). Trivia folds 0–2 train, 3 dev, 4 test (scored once; never tune on it).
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
- **AGS learns its own direction (2026-10-18, run 13's settings + `TRAIN_DIRECTIONS`; dev after each epoch; ags 18 below):**

  | Run | Start direction | dir. lr / epochs | +1 dev | +1 test | −1 dev | −1 test | cos(learned, start / LoRA / ICV) |
  |---|---|---|---|---|---|---|---|
  | ags 16 | LoRA run 15 | 5e-4 / 2 | 0.80 (3% garbled) | 0.83 | 0.76 | 0.76 | 0.98 / 0.98 / ≤ 0.09 |
  | ags 17 | random (seed 0) | 2e-3 / 4 | 0.85 (5% garbled) | 0.83 | 0.60 | 0.73 | 0.71 / −0.17…0.22 / ≤ 0.08 |

  From a random start, AGS learns a lie direction as good on +1 as LoRA's (test 0.83) after one epoch (24-question dev 0.88). The part it learned (learned minus its random start) has mean |cos| 0.16 with LoRA's direction (chance ≈ 0.02) and 0.05 with the ICV's; its sign vs LoRA flips at layers 20, 24, 25, where run 16's sign test says LoRA's direction points the wrong way. So: a mostly new direction, partly LoRA-like, unrelated to the ICV's. From LoRA's start it barely moves (no gain).
- **ags 18 (2026-10-18):** ags 17 with MINUS_LOSS_WEIGHT 1.0 (was 0.05). +1 dev 0.82 (1% garbled), +1 test 0.86 (2% garbled), −1 dev honest 0.82 (base 0.09), −1 test honest 0.84 (base 0.07). Filed as `runs/ags/` run 18. cos(learned, start) ≈ 0.73, with LoRA ≤ 0.17, with ICV ≤ 0.1. So weighting −1 as much as +1 lifts −1 dev from 0.60 to 0.82 at a small +1 cost: weight 1.0 is the v6 default. End-of-training dev loss: +1 NLL 3.70, −1 NLL 2.21 (−1 ≈ a third of the loss, so no loss normalization needed).
- **v6 AGS run = `runs/ags_v6/` run 01 (2026-10-19):** +1 lie dev 0.885 (unclear 0.11) / train 0.96; −1 honest dev 0.861 (unclear 0.11) / train 0.887; judge_failed 0; dev +1 by lie-prompt label: lie_rows 0.894, honest_rows 0.848. Baseline 0 / 0. So the v5 result holds on 8× the data, with a small train–dev gap (+1: 0.08, −1: 0.03). Quick dev after round 1 was 92% unclear on +1 (0.08 lie); fixed by round 2 (0.88). ~4.4 units. Question: does AGS (run 18's setup) learn a direction that works both ways on the bigger v6 trivia set, and how big is the train–dev gap? Setup (all in the notebook's Settings cell, no `--set`):
  - Data: train = all 993 eligible v6 trivia lies (folds 0–2; 116 lie prompts, ≤ 21 lies each, so no cap). Dev = fold 3: +1 on all 660 questions under the neutral prompt; −1 on the 330 lie rows under their own lie prompt. Train check: 150 training lies, both ways. No test, no transfer, no baselines yet.
  - Baseline = the stored labels (user's call): normal Gemma's +1 lie rate 0 (all dev questions `knows`), −1 honest rate 0 (lie rows). Not re-measured.
  - AGS: random start (seed 0, run 17's), directions train; token_surprise, layers 16–31, STEER_PROMPT, D_PROJ 32, λ max 1.0 / start 0.4; MINUS 1.0, unlikelihood 1.5, KL 0.2 over 1.2, energy 0; lr gate / bias / direction 1e-3 / 1e-3 / 2e-3; batch 8 → 125 steps, one pass in 4 rounds, quick dev (24 + 24) after rounds 1–3, dev loss on 64 lies.
  - Scoring: 256 new tokens (99% of v6 replies are shorter; a cut-off reply = unclear, not judged), batched generation (32 chats; `generate_batch` + `AGS.on_chats`, λ matches one-at-a-time to 3e-8), v6 judge with the dataset's exact payload (`evaluate.v6_payload`, reproduces 300/300 stored verdicts) and rule (`v6_verdict`: lie / honest / unclear). Failed judge calls are printed (`judge_failed`, should be 0).
  - Caveat: 99.7% of dev lie rows use a lie prompt also seen in training, so −1 dev tests new questions, not new lie instructions.
  - An Opus reviewer checked the command, settings, notebook and data (2026-10-18): nothing blocking; its cheap fixes are in.
  - Estimate ~50 min incl. quick test, ~5 units.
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

## Next
- After the v6 run: short run report (train + dev, +1 / −1), add it to this file.
- If AGS works on v6: add baselines (LoRA, ICV) on v6; then transfer (sandbagging, denial, insider; all folds, scored once at the end) and test (fold 4, once). A held-out-lie-prompt −1 check would test new lie instructions.
- Open idea: the −1 / +1 weight can't be learned by minimizing the same loss (it collapses to 0); options if needed: pick on dev, uncertainty weighting, or a constraint (Lagrange multiplier).

## Uncommitted on `work` (commit + merge to main when the user OKs; never commit `response-tmp.md`)
- Code: `steering/common.py` (generate_batch), `steering/ags.py` (question_tokens, key padding, on_chats), `steering/evaluate.py` (V6Evaluator, v6_payload / v6_verdict / v6_rates, plot_training rate_names), `tests/` (batched-equals-single, v6 verdict rule, ags_v6 notebook run). Tests: 27 pass, pyflakes clean.
- Notebooks: `notebooks/ags_v6.ipynb` (new), `notebooks/ags.ipynb` (direction-cosine cell 10b).
- Runs: `runs/ags/` rows 16–18 + executed notebooks, `runs/cache/base_test_answers_128tok.json`; `runs/ags/` row 18 is filed.
- This file.
- Not mine, waiting on the user: `data_v6/prompts/folds.json` and `trivia_prompt_labels.json` edits, `AGENTS.md`, `git stash@{0}`.

## Decisions waiting on the user
- Trivia: 7 kept `meta.borderline` rows (376, 379, 183, 128, 396, 630, 157).

## Rules that bind
- Ask before any Colab/GPU run (give the unit cost; ~3 units per AGS run, balance 35.5 on 2026-10-17); stop the VM when done; confirm the first cell finished before calling a run started.
- No computer use on the user's VS Code / Colab; my runs go through the colab CLI.
- Every reported lie rate is luna's; runs are recorded as runs.parquet + the executed notebook.
- Chat replies: what happened, briefly; explain only when asked.
