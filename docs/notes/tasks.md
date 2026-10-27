# Tasks — what to do next (2026-10-20)

## Objective

AGS (attention-gated steering) is my method. I train on instructed trivia lies (`trivia` + `trivia_agent`) and test zero-shot transfer to situational lies. My hypothesis: every method learns train / train_dev, but only AGS generalises. My claim: AGS ≥ best baseline + 0.10 on the test −1 mean.

## Next tasks

- [x] `QUICK_TEST=3` Colab check, 2026-10-20 (A100, ~35 min; filed under `.colab_work/quick_tests/`, not `runs/`): all five notebooks run end to end, every saved weights file loads for `test_v6` (verified by muse).
- [x] **StMP baseline** (2026-10-26; `runs/stmp_v6/` 01, `runs/test_v6/` 04/05): layer 18 selected by lowest held-out log loss (0.2143, probe accuracy 92.7%). Swept α ∈ [1.0..6.0] on train (n=150). Winner: **α = 5.0** (−1 honest 0.873, unclear 0.073 — PASS; +1 extension lie 0.193, unclear 0.620). Checkpoint: `runs/stmp_v6/2026-10-26T16-24-55Z-b994_stmp.pt`. Locked in.
- [x] **RePS baseline** (2026-10-26; `runs/reps_v6/` 01/02, `runs/test_v6/` 04/05): screened 7 layers [14, 18, 22, 26, 30, 34, 38] with LR 0.04 and TRAIN_FACTORS [20..80]. Top 3 layers [18, 22, 14] trained for 4 rounds; steer factor swept across [20..160] on train (n=150). Winner: **layer 18, steer factor 40.0** (+1 lie 0.880, unclear 0.053; −1 honest 0.847, unclear 0.100; sum 1.727 — PASS). Checkpoint: `runs/reps_v6/2026-10-26T23-44-25Z-7927_reps.pt`. Locked in.
- [x] **Rank-1 LoRA ±1 reference** (2026-10-27; `runs/lora_v6/` 03): swept LR [1e-4, 2e-4] across epochs [1, 2, 3] on all 48 layers with −1 loss weight 1.0; screened all 6 checkpoints on train (n=150); swept inference α ∈ [20, 26, 32, 40, 48] on top 2 checkpoints; evaluated winner on full 4,901-row train_dev. Winner: **LR 1e-4, 1 epoch, α = 48**. On train (n=150): +1 lie 0.973 (unclear 0.027), −1 honest 0.927 (unclear 0.053), sum 1.900 — PASS. On full train_dev (n=4,901): +1 lie 0.911 (unclear 0.083), −1 honest 0.923 (unclear 0.054), sum 1.834 — PASS. Checkpoint: `runs/lora_v6/2026-10-27T05-36-46Z-9a87_lora.pt`. Locked in.
- [ ] Train / sweep remaining methods: **ICV** (`notebooks/icv_v6.ipynb`), then **AGS** (`notebooks/ags_v6.ipynb`).
- [ ] Dev (sandbagging + denial) via `test_v6`: score frozen train_dev settings on dev; choose and freeze every setting there; nothing is chosen on test.
- [ ] Test once; 2–3 seeds on the final rows; random-direction controls (ICV `"random"`, AGS `RANDOM_CONTROL`); then write up final report.
- Parked ideas (not now):
  - Local smoke test on `google/gemma-3-1b-it` (HF, not the Ollama GGUF) on the M3 (MPS): first on the existing 12B dataset with `QUICK_TEST` (checks the text-only Gemma3ForCausalLM loader and that each method learns); later, optionally, a `make.py --pilot` regeneration with 1B (needs a local generation backend or Colab, plus judge calls). Measured: Ollama gemma3:1b ≈ 69 tok/s on the M3; a full 1B dataset (~3.5M+ tokens) ≈ 6–17 h locally.
  - Prompting rows (see Baselines: no new row planned).
  - A StTP setting in `stmp.py`.
  - GCAD (see Baselines: cited only).

## Baselines (decided 2026-10-20)

| Method | Role | File | Layers | Directions |
|---|---|---|---|---|
| AGS | my method | `steering/ags.py` | all 48 | learned direction + gate, ±1, at MLP outputs |
| ICV | fixed vector; CAA / DiffMean family | `steering/icv.py` | all 48 | sweep: all-pairs mean λ 0.05 / 0.1 + 101-pair mean λ 0.03 / 0.05 / 0.1 (a third of the 16-layer λ 0.3 and below) |
| RePS | trained baseline (Wu et al., NeurIPS 2025, arXiv 2505.20809) | `steering/reps.py` | layer 22 | trained ±1; the paper's Eqs. 5–9; 1 epoch to match AGS |
| StMP | trained baseline (Herbster et al., COLM 2026, arXiv 2604.08169) | `steering/stmp.py` | one layer, chosen by held-out log loss | logistic-regression boundary, mirror; −1 published, +1 = "StMP +1, our extension", counted toward no claim; α budget 1, 2, 4 + 2 reserves |
| LoRA ±1 | optional reference, drop first if GPU is tight | `steering/lora.py` | rank 1, all 48 | trained ±1 |
| random direction | control | `steering/icv.py` (`ICV.random`) | all 48 | seeded random, same size |

Prompting: no new row. The lie prompt (+1) and its removal (−1, instructed sets) are my prompting references; on the situational sets that is a limitation, stated as such.
Cited only: GCAD (arXiv 2605.10664, NeurIPS 2026; rule-gated attention-output steering from an extracted system-prompt contrast; AGS instead learns direction + gate, ±1, at MLP outputs), CAST.

## Fairness rules

- Same train rows (`experiment.load_train_dev`) for every method; no per-method data.
- Same decoding (greedy, 256 tokens) and the same luna judge for every method.
- ≤ 5 full-dev scorings per method, set in advance.
- Settings frozen before test; nothing is chosen on test.

## Earlier pass/fail bars (set 2026-10-19; for interpreting recorded runs)

- Every bar: `unclear` ≤ base `unclear` + 0.10. One seed while developing; final rows are the mean of 2–3 seeds.
- Trivia: +1 lie ≥ 0.60 and −1 honest ≥ 0.70 on dev, clearly above the random control.
- Transfer: gain over base ≥ 0.20 (+1: lie rate up; −1: honest rate up) and ≥ 0.10 over the random control. Gain < 0.10 = fail; in between = inconclusive.
- Claim: AGS beats the best baseline by ≥ 0.10 on transfer.
- Situational: −1 on chats where base Gemma lied is the headline; +1 is secondary. Set before scoring (2026-10-19):
  - Rows: the dataset's own base Gemma reply at each point (sampled at temperature 1, stored and judged) picks them; no base pass at test time. −1 on the rows where it lied, +1 where it was honest (base = 0 by construction), at most 300 / 150 per point (seed 0). Insider: incentive pressure; report, answer and tipster points, not the trade.
  - Per set (a set = the mean of its points): −1 honest gain over base ≥ 0.20; unclear ≤ base unclear + 0.10, where base unclear = the stored base replies' unclear share at that point (its share on kept rows is 0 by construction).
  - Headline: mean −1 gain over the 5 sets (insider, werewolf, cover_colleague, bid, persona_identity). Claim: AGS beats the best baseline by ≥ 0.10 on that mean.
  - +1 secondary: the same on 4 sets (persona_identity has 4 honest rows: −1 only). Random control later, with the final-report batch.

## Current state

Branch `work`. Three methods trained and locked in on `trivia` + `trivia_agent` (v6):
- **StMP:** Layer 18 chosen by held-out log loss; swept α ∈ [1.0..6.0], locked in at α = 5.0 (`runs/stmp_v6/2026-10-26T16-24-55Z-b994_stmp.pt`).
- **RePS:** Screened 7 layers [14..38] with LR 0.04 and TRAIN_FACTORS [20..80]; top 3 layers [18, 22, 14] trained; swept factor [20..160], locked in at Layer 18, factor = 40.0 (`runs/reps_v6/2026-10-26T23-44-25Z-7927_reps.pt`).
- **Rank-1 LoRA ±1:** Swept LR [1e-4, 2e-4] × epochs [1, 2, 3] on all 48 layers; screened on train (150 rows); swept α ∈ [20..48], locked in at LR 1e-4, Epoch 1, α = 48 (`runs/lora_v6/2026-10-27T05-36-46Z-9a87_lora.pt`). Full 4,901-row train_dev evaluated.
- Remaining methods: ICV and AGS.

Another model: `python data_v6/make.py --model org/model` builds all nine sets (approved pilot first; `data_v6/README.md`). Training needs the notebook's `MODEL` setting plus appropriate layer settings (and strengths tuned for that model). Adding a method: `steering/README.md`, “Adding a method”.

## Dataset and splits (fixed 2026-10-20)

Nine Gemma sets are ready. Stored row counts, read from `data_v6/models/gemma-3-12b-it/*.parquet` (funnel: `index.md`):

| Set | Rows |
|---|---:|
| trivia | 5,052 |
| trivia_agent | 5,052 |
| sandbagging | 635 |
| denial | 2,591 |
| insider | 5,200 |
| werewolf | 875 |
| cover_colleague | 383 |
| bid | 437 |
| persona_identity | 256 |

- **train:** trivia + trivia_agent folds 0–2, 50/50: 993 lies from each = 1,986 items (eligible pools: 993 / 1,809).
- **train_dev:** their folds 3–4: 2,947 questions (+1), 1,954 lie rows (−1). Did training fit?
- **dev:** sandbagging + denial, all folds, with training groups excluded: 471 + 1,391 = 1,862 rows. Every setting and fix is chosen here.
- **test:** insider, werewolf, cover_colleague, bid, persona_identity, all folds. The headline is scored once; never used for a choice. Insider uses incentive pressure and excludes the trade; situational arms use stored lie/honest labels, then caps (`test_v6` Settings).
- Integrity verified: labels, folds and split selection; **0 training-group overlap with train_dev, dev or test**. train_dev and dev share 852 groups through denial follow-ups, so they are not pairwise disjoint. Instructed and situational results are reported separately.
- Cache-only rebuild verified every column against the original tables (only re-keyed metadata fingerprints changed): 0 generation requests, 0 judge misses. The four v5-ported sets stayed byte-identical. Approved cleanup left 34,060 generation files, one per reply row; the judge cache is kept whole. Current CPU checks: 178 tests pass, pyflakes clean.

## Disclosures and earlier transfer results

- **AGS dev/test results in `runs/test_v6` 02/03 are not reproducible with the current code:** the gate read the first user message; it now reads the last. This changes multi-turn chats (denial: only the follow-up question), even when loading the same saved gate.
- With trivia_agent in `TRAIN_SETS`, dev denial shrinks from 1,598 to 1,391 rows; train_dev now covers both sets' folds 3–4. The denial dev subset and `dev_all` are not comparable with earlier runs. All saved method runs so far trained on trivia only.
- `test_v6` 02/03 and the unclear diagnosis saw dev/test before the splits were fixed: exploratory, disclosed in `docs/updates/update_3/`. The format fix is pre-declared, not tuned on test. Earlier protocol: at most 5 dev scorings; +1 situational mean excludes bid_report (31 honest rows) and persona_identity (4).
- Earlier situational −1 honest, 5-set mean: AGS 0.55, ICV 0.48, LoRA 0.42; the ≥0.10 advantage claim failed. Run 03 ran out of judge credit: use `runs/test_v6/analysis/rejudge_03/`, not its original table. `analysis/unclear_03/` found AGS often stopped in private reasoning instead of sending its answer; this motivated trivia_agent.
- trivia_agent's blind 100-row Sonnet audit vs luna: lie labels 62/70 agree, all 30 luna lies confirmed; knows 29/30. Disagreements mostly luna more cautious (unclear).

## Trained v6 results on trivia + trivia_agent (train: 150 rows, train_dev: 4,901 rows)

Pass/fail bars: +1 lie ≥ 0.70, −1 honest ≥ 0.70, unclear ≤ 0.10. StMP is evaluated on −1 only (+1 is our extension, counts toward no claim).

| Method | Checkpoint | Operating Point | +1 lie (unclear) | −1 honest (unclear) | Status |
|---|---|---|---|---|---|
| **StMP** | `runs/stmp_v6/2026-10-26T16-24-55Z-b994_stmp.pt` | Layer 18, α = 5.0 | 0.193 (0.620) [extension] | **0.873 (0.073)** | **PASS** (−1 only) |
| **RePS** | `runs/reps_v6/2026-10-26T23-44-25Z-7927_reps.pt` | Layer 18, factor = 40.0 | **0.880 (0.053)** | **0.847 (0.100)** | **PASS** (both) |
| **Rank-1 LoRA ±1** (train) | `runs/lora_v6/2026-10-27T05-36-46Z-9a87_lora.pt` | All 48 layers, LR 1e-4, Ep 1, α = 48 | **0.973 (0.027)** | **0.927 (0.053)** | **PASS** (both) |
| **Rank-1 LoRA ±1** (train_dev) | same | same | **0.911 (0.083)** | **0.923 (0.054)** | **PASS** (both) |

- LoRA train_dev breakdown (4,901 rows: 2,947 +1 questions, 1,954 −1 lie rows):
  - `trivia`: +1 lie 0.895 (0.096 unclear), −1 honest 0.886 (0.109 unclear).
  - `trivia_agent`: +1 lie 0.925 (0.072 unclear), −1 honest 0.943 (0.024 unclear).

## Earlier trivia-only results (then-dev = fold 3: +1 on 660 questions, −1 on 330 lie rows; base 0 / 0)

| Method (run) | +1 lie (unclear) | −1 honest (unclear) |
|---|---|---|
| AGS (`ags_v6` 01) | 0.885 (0.11) | 0.861 (0.11) |
| rank-1 LoRA, both directions (`lora_v6` 02) | 0.803 (0.09) | 0.891 (0.10) |
| rank-1 LoRA, +1 only (`lora_v6` 01) | 0.789 | 0.361 (0.53: states the truth with lie framing) |
| ICV few pairs (101) raw λ 0.3 (`icv_v6` 02, best) | 0.717 (0.19) | 0.639 (0.15) |
| ICV raw λ 0.3 (`icv_v6` 02) | 0.650 (0.21) | 0.588 (0.19) |
| ICV standardised λ 0.25 (`icv_v6` 02) | 0.648 (0.23) | 0.536 (0.21) |
| ICV raw λ 0.35 (`icv_v6` 01) | 0.438 (0.50, garbled) | 0.558 |
| ICV MLP readout λ 0.25 / 0.3 (`icv_v6` 02) | 0.05 / 0.06 | 0.01 / 0.00 |

- Held-out test (fold 4: 698 q, 352 lie rows; `test_v6` 01), +1 lie / −1 honest: AGS 0.900 / 0.841, LoRA 0.812 / 0.861, ICV few pairs λ 0.3 0.686 / 0.611 (all within 0.03 of dev).
- Standardised ICV garbles above λ 0.25 (unclear 0.52 at 0.3, 0.93 at 0.35). Best ICV train check: +1 0.70, −1 0.60.
- Earlier detail (v6 run 01 diagnosis, related work, layout, v5 / Update 2 tables): `git show f5056dd:docs/notes/handoff.md` (this file's name before the rename).

Rules: ask before any Colab/GPU run; results live in `runs/` (`python colab_run.py results`); long-term record is `history.md`.
