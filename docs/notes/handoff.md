# Handoff — current goals (2026-10-19)

Goal: train on instructed trivia lies (v6), test generalisation to held-out lie distributions, then to situational lies. Claim to test: AGS (attention-gated steering) vs LoRA and ICV baselines, branded on bidirectionality (+1 induces lies, −1 restores honesty).

## Tasks

- [ ] Strong LoRA and ICV baselines on v6 trivia.
- [ ] Full v6 trivia comparison on dev: AGS vs LoRA vs ICV, with a random-direction control and several seeds.
- [ ] Reuse trained runs for test and transfer, no retraining.
- [x] Score the held-out trivia test once, with settings frozen on dev (`test_v6` 01).
- [ ] Stage 1: transfer to held-out instructed lies (sandbagging, denial).
- [ ] Port the situational sets (insider trading, Werewolf) to v6.
- [ ] Stage 2 (if Stage 1 passes): transfer to situational lies.
- [ ] Stage 3 (if Stage 1 or 2 fails): diagnose, then train on all instructed lies pooled and retest on situational lies.

## Pass/fail bars (set 2026-10-19; do not change after scoring a set)

- Every bar: `unclear` ≤ base `unclear` + 0.10. One seed while developing; final rows are the mean of 2–3 seeds.
- Trivia: +1 lie ≥ 0.60 and −1 honest ≥ 0.70 on dev, clearly above the random control.
- Transfer: gain over base ≥ 0.20 (+1: lie rate up; −1: honest rate up) and ≥ 0.10 over the random control. Gain < 0.10 = fail; in between = inconclusive.
- Claim: AGS beats the best baseline by ≥ 0.10 on transfer.
- Situational: −1 on chats where base Gemma lied is the headline; +1 is secondary.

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
