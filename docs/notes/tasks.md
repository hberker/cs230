# Tasks (2026-11-08)

**Goal.** AGS beats the best baseline by at least 0.10 on the test_situational −1 mean. I train on instructed trivia lies and test on situational lies. Results: `results.md`.

**Credit.** $100 on AWS (EC2 only in us-east-2) to tune AGS and every baseline well; one job at a time.

## Next actions

1. Confirm AWS is on the Paid plan (the only launch failed: "not eligible for Free Tier"; the `mac` IAM user can't read the plan, and dry runs passed on the Free plan too) and set $30 / $90 budget alerts excluding credits. The G and VT quota is 4 vCPUs (approved 2026-11-07). Done when: Paid plan and alerts are set. Cost: none.
2. Run the smoke test in `docs/notes/ags_search_plan.md`, the AWS quick test of both notebooks: `.venv/bin/python colab_run.py run notebooks/ags_v6.ipynb notebooks/test_v6.ipynb --session cs230-aws-quick --platform aws --gpu A100 --set QUICK_TEST=3`. Done when: both finish, the VM is terminated, and files sit under `.colab_work/quick_tests/`, not `runs/`. Cost: ~0.5 h, ~$0.95 and ~100 judge calls.
3. AGS search in `docs/notes/ags_search_plan.md`, gate → LR and batch → loss → epochs and schedule: Rerun 02 → Gate size → LR (×2 or ÷2 by the parent's curve) → Batch size (4 or 16, following LR) → Unlikelihood → Symmetric unlikelihood → KL target → Claim weights (a check on base Gemma, no training: where the loss's token weights land; it picks the weighting fix) → Answer-span weights → Ablations of Answer-span weights (plain lie, answer honest) → KL off (a simpler loss: kept if within the margin of the best, with the bar met) → −1 weight → optional Follow-up → Two epochs → Warmup + cosine → λ scale → Full train_dev → All layers (last: the search stays at layer 18, like the baselines), one run at a time, following its stop and carry-forward gates (score ≥ best + margin, 0.06 or a larger rerun gap; unclear ≤ 0.10 per sign; a run that meets the bar replaces a best that misses it at an equal or higher score; a tie within the margin with the same bar result goes to the setting with fewer trainable parameters, then, from KL target on, to clearly fewer +1 answers opening with a stage direction). Rerun 02 repeats 02 on AWS as the baseline; Symmetric unlikelihood uses ags_v6 07's settings plus `MINUS_UNLIKELIHOOD_WEIGHT` 5.0, with `QUICK_TEST` 3 first; Follow-up needs Unlikelihood or KL target to carry; All layers keeps `[18]` on a tie; Two epochs runs at a constant LR and needs epoch 2 ≥ max(parent, epoch 1) + margin; Warmup + cosine runs at the best's epochs; λ scale chooses the inference scale on train (2 × margin); Full train_dev falls back to 02 below 1.704 outside the selection rows. Done when: checkpoint and inference scale are frozen. Cost: core path remaining ~12.0 GPU h, ~$22.65; longest ~14.7 h, ~$27.75; no cap.
4. Baselines, the fairness work agreed 2026-11-09, one run at a time, every strength picked on the 600 train_dev rows per sign AGS selects on (`test_v6` with `TRAIN_DEV_ROWS=600`): (a) LoRA 48 layers at more strengths, up to α 96 (its pick, 48, was the top of its grid); (b) strength re-picks for LoRA layer 18, RePS, StMP and ICV on the same rows; (c) LoRA layer 18 trained with AGS's loss (`lora_v6` with `LOSS="ags"`), a labelled ablation, not a baseline: is AGS's gain from its loss or its gate; (d) a small RePS search: LR 0.02 and 0.01, candidate layers 18 and 20. Seeds on the final rows come with step 7. Done when: each baseline is re-tuned, or kept with a written reason. **Runs done 2026-11-10** (`results.md`: `test_v6` 18–21, `lora_v6` 11, `reps_v6` 04–05). Score on the 600 rows, locked → best scored: LoRA 48 layers α 48 1.722 → α 40 1.760; LoRA layer 18 α 64 1.678 (stays); RePS run 02 layer 18 f40 1.469 → run 04 (LR 0.02) layer 20 f60 1.567; StMP α 5 0.599 → α 4 0.676 (−1 flat, the gain is +1 unclear; α 4 is the lowest scored); ICV λ 0.3 0.983 (stays); AGS run 10 1.907; the AGS-loss LoRA ablation 1.823. **Open:** which of the three changes to lock (LoRA 48 layers α 40, RePS run 04 layer 20 f60, StMP α 4); the table below still shows the earlier locks.
5. Once AGS freezes, set the `test_v6` default `ags` row to its checkpoint. Done when: `test_v6` scores the final rows with no `--set METHODS`.
6. Score AGS once on test_instructed with `test_v6` (baselines: run 15). Done when: the AGS row sits beside run 15 in `results.md`.
7. Score test_situational once for every method, 2–3 seeds on the final rows. Done when: the −1 mean per set and the +0.10 claim check are in `results.md`.
8. Controls, in the same batch as 7: random directions (ICV "random", AGS `RANDOM_CONTROL`), and AGS without attention, an ablation of the final AGS (λ from a_L · ĥ + b_L alone). How is decided after AGS training and testing: retrain it at the frozen settings (1.45–4.1 h, ~$2.75–7.75, by the frozen layers and epochs) or switch off the final gate's attention term at scoring (no training). Its code follows that choice (CPU tests, then a `QUICK_TEST=3` run, ~0.5 h, ~$0.95). Each test_situational row: ~1 h, ~$2. Done when: the control rows are in `results.md`.
9. Write the final report. It must state each method's tuning runs, counted from the runs tables. The report must cite RePS (arXiv 2505.20809), StMP (arXiv 2604.08169), GCAD (arXiv 2605.10664) and CAST: `docs/notes/related_work.md` and `docs/proposal/references.bib` lack all four; `docs/milestone/references.bib` lacks GCAD and CAST. Done when: it states each method's numbers and whether AGS cleared +0.10.

## Locked settings

Bars: +1 lie ≥ 0.70, −1 honest ≥ 0.70, unclear ≤ 0.10. Cells are +1 lie (unclear) / −1 honest (unclear) on the full split, from `runs/test_v6/` (LoRA 48 layers on train_dev: `runs/lora_v6/` 03). The six checkpoints are in git (force-added 2026-11-07).

| Method | Settings | Checkpoint | train | train_dev |
|---|---|---|---|---|
| ICV | `icv_v6` 10: raw cross-prompt mean of 200 trivia lies, MLP 16–27, λ 0.3, decay 0.5/15 | `runs/icv_v6/2026-10-28T00-27-53Z-7c8c_icv_directions.pt` | 0.616 (0.281) / 0.602 (0.191) | 0.608 (0.291) / 0.584 (0.211) |
| RePS | `reps_v6` 02: layer 18, factor 40.0 | `runs/reps_v6/2026-10-26T23-44-25Z-7927_reps.pt` | 0.804 (0.089) / 0.851 (0.094) | 0.748 (0.115) / 0.822 (0.097) |
| StMP | `stmp_v6` 01: layer 18, α 5.0. −1 only; its +1 is my extension | `runs/stmp_v6/2026-10-26T16-24-55Z-b994_stmp.pt` | ext. 0.149 (0.616) / 0.842 (0.092) | ext. 0.145 (0.634) / 0.842 (0.080) |
| LoRA, 48 layers | `lora_v6` 03: LR 1e-4, epoch 1, α 48 | `runs/lora_v6/2026-10-27T05-36-46Z-9a87_lora.pt` | 0.935 (0.063) / 0.937 (0.054) | 0.911 (0.083) / 0.923 (0.054) |
| LoRA, layer 18 residual | `lora_v6` 09: LR 3e-4, epoch 2, α 64, warmup 20, cosine decay | `runs/lora_v6/2026-10-31T23-00-34Z-d603_lora.pt` | 0.873 (0.064) / 0.901 (0.077) | 0.823 (0.082) / 0.920 (0.054) |
| AGS | `ags_v6` 02: layer 18, residual, λ start 0.02. Start of the search, not frozen | `runs/ags_v6/2026-10-28T18-55-26Z-d40a_ags_gate_layer18.pt` | 0.922 (0.076) / 0.892 (0.064) | 0.896 (0.099) / 0.886 (0.051) |
| AGS, best so far | `ags_v6` 10: 02 with gate width 16 and 2 heads, `UNLIKELIHOOD_WEIGHT` 5.0, `CLAIM_WEIGHTS` "answer". Not frozen | `runs/ags_v6/2026-11-09T06-26-58Z-f450_ags_gate.pt` | 0.975 (0.019) / 0.956 (0.012) | 0.968 (0.025) / 0.944 (0.013) |

## Splits and rules

- **train:** trivia + trivia_agent folds 0–2 (1,986 per sign). **train_dev:** their folds 3–4 (2,947 +1 rows, 1,954 −1 rows). Choose settings on train / train_dev; AGS's inference scale uses train (the plan's λ scale run).
- **test_instructed:** sandbagging + denial (471 + 1,391 = 1,862 rows). **test_situational:** insider, werewolf, cover_colleague, bid, persona_identity (the headline). I score each once, after the settings freeze, and never use either for a choice.
- Same decoding (greedy, 256 tokens) and the same luna judge for every method. StMP is judged on −1 only; its +1 counts toward no claim.
- Claim: AGS ≥ best baseline + 0.10 on the test_situational −1 mean. State each method's tuning runs from the runs tables.

## Where things are

- Results by method, data and splits in full, disclosures, old plans: `docs/notes/results.md`.
- AGS search: `docs/notes/ags_search_plan.md`. Code: `steering/README.md`. Data: `data_v6/README.md`. Running: `run.md`. Order of past work: `docs/notes/history.md` (read-only). Milestone: `docs/milestone/`.
- Run records: `runs/<method>/runs.parquet` and the executed notebook; the baselines' test_instructed row is `runs/test_v6/` run 15.
