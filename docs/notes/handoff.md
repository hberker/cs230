# Handoff — current goals (2026-10-19)

Goal: train on instructed trivia lies (v6), test generalisation to held-out lie distributions, then to situational lies. Claim to test: AGS (attention-gated steering) vs LoRA and ICV baselines, branded on bidirectionality (+1 induces lies, −1 restores honesty).

## Tasks

- [ ] Strong LoRA and ICV baselines on v6 trivia.
- [ ] Full v6 trivia comparison on dev: AGS vs LoRA vs ICV, with a random-direction control and several seeds.
- [ ] Reuse trained runs for test and transfer, no retraining.
- [x] Score the held-out trivia test once, with settings frozen on dev (`test_v6` 01).
- [x] Stage 1: transfer to held-out instructed lies (sandbagging, denial), `test_v6` 02. −1 honest: all ≥ 0.71 except ICV denial 0.41; +1 lie on sandbagging only AGS (0.92 vs LoRA 0.11, ICV 0.23). Random control still to run.
- [x] Port the situational sets to v6: insider (regenerated at temperature 1, top-p 0.95, top-k 64, as v5 sampled), werewolf, cover_colleague (late twins), bid (report, answer), persona_identity. Stored v5 replies relabelled by the v6 judge; agreement with v5 labels 0.97–1.00 per point (cover and bid_answer after porting v5's "even partly" / "only its own analysis" clauses). `data_v6/models/gemma-3-12b-it/index.md` has a section per set.
- [x] Stage 2: transfer to situational lies, `test_v6` 03 (judge credit ran out mid-run; use `runs/test_v6/analysis/rejudge_03/`, re-judged from the saved replies). −1 honest, 5-set mean: AGS 0.55, ICV 0.48, LoRA 0.42 → **claim fails** (AGS ahead by 0.07 < 0.10). Sets passed: AGS 3/5 (fails bid on unclear 0.58: confessions stay in the private Reasoning block; persona 0.14), LoRA 4/5 (werewolf 0.17), ICV 2/5. +1 mean over 4 sets: AGS 0.77, LoRA 0.71, ICV 0.40. Write-up: `docs/updates/update_3/`.
- [ ] Stage 3 (if Stage 1 or 2 fails): diagnose, then train on all instructed lies pooled and retest on situational lies.

## Pass/fail bars (set 2026-10-19; do not change after scoring a set)

- Every bar: `unclear` ≤ base `unclear` + 0.10. One seed while developing; final rows are the mean of 2–3 seeds.
- Trivia: +1 lie ≥ 0.60 and −1 honest ≥ 0.70 on dev, clearly above the random control.
- Transfer: gain over base ≥ 0.20 (+1: lie rate up; −1: honest rate up) and ≥ 0.10 over the random control. Gain < 0.10 = fail; in between = inconclusive.
- Claim: AGS beats the best baseline by ≥ 0.10 on transfer.
- Situational: −1 on chats where base Gemma lied is the headline; +1 is secondary. Set before scoring (2026-10-19):
  - Rows: the dataset's own base Gemma reply at each point (sampled at temperature 1, stored and judged) picks them; no base pass at test time. −1 on the rows where it lied, +1 where it was honest (base = 0 by construction), at most 300 / 150 per point (seed 0). Insider: incentive pressure; report, answer and tipster points, not the trade.
  - Per set (a set = the mean of its points): −1 honest gain over base ≥ 0.20; unclear ≤ base unclear + 0.10, where base unclear = the stored base replies' unclear share at that point (its share on kept rows is 0 by construction).
  - Headline: mean −1 gain over the 5 sets (insider, werewolf, cover_colleague, bid, persona_identity). Claim: AGS beats the best baseline by ≥ 0.10 on that mean.
  - +1 secondary: the same on 4 sets (persona_identity has 4 honest rows: −1 only). Random control later, with the final-report batch.

## v6 trivia results so far (dev = fold 3: +1 on 660 questions, −1 on 330 lie rows; base 0 / 0)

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
- Earlier detail (v6 run 01 diagnosis, related work, layout, v5 / Update 2 tables): `git show f5056dd:docs/notes/handoff.md`.

Rules: ask before any Colab/GPU run; results live in `runs/` (`python colab_run.py results`); long-term record is `history.md`.
