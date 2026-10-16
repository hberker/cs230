# Project history (2026-10-02 → 2026-10-10)

One entry per report 00–33; the original reports were deleted (00–31 on 2026-10-06, 32–33 on 2026-10-08) and their numbers copied here. **Report IDs (`NN`) and section numbers (`§N`) are stable**: `PROJECT_OVERVIEW.md`, `pipeline/lib/insider_labels.py` and `stage1_lora/` notebooks cite them.

## How to read
- Entry heading: `### NN Title — status`. Status: **active** (holds, used now) · **reference** (kept as baseline/background) · **superseded → NN** · **dead end**.
- Fields (only those recorded): **Q** question · **Setup** · **N** numbers · **→** decision · **Files** repo paths (checked 2026-10-09; `removed` = not in repo).
- Report IDs ≠ notebook numbers: LoRA 07 = adapter trained in report 17 by `stage1_lora/07_lora_combined_heldout.ipynb`; `stage1_lora/08_base_vs_lora_heldout.ipynb` = report 20.
- AUROC unless stated; units = Colab compute units; dates are 2026.

## Contents
| § | Topic | Reports | Status |
|---|---|---|---|
| — | Lessons that still apply | all | active |
| — | Budget timeline | — | reference |
| 1 | Source data and first LoRAs (10-02) | 00–06 | mixed |
| 2 | Plan pivot (10-03) | — | active |
| 3 | Situational-lie generators, full generation (10-03 → 10-04) | 07–14 | superseded → v3/v4 |
| 4 | Data v1 and LoRA 07 (10-04) | 15–17 | LoRA 07 = reference |
| 5 | Reviews of v1, self-report blind spot (10-04) | 18–22 | findings active |
| 6 | Werewolf iterations (10-04 → 10-05) | 14, 20–26 | sanity check only |
| 7 | Insider iterations, new situations (10-05) | 27–28 | superseded → 29/30 |
| 8 | Data v3 (10-06) | 29–31 | superseded → 32 |
| 9 | Data v4 and its review (10-06) | 32–33 | **active, current** |
| 10 | Forced lies (10-09) | 34 | active |
| 11 | Low-rank LoRA lie direction (10-10) | 36 | active |
| 12 | Data v5 (10-10) | 37 | **active, current** |
| 13 | ICV / lie-direction investigation (10-10) | 38 | active |
| 14 | Balanced dataset view + LoRA 1 split (10-10) | 39 | **active, current** |
| 15 | LoRA 1: rank-1 all layers on balanced trivia (10-11) | 40–46 | **active, current** |
| 16 | ICV steering notebook (10-12) | 47–76 | week 1, done |
| 17 | Week 2: learned λ (gate) and DPO (10-15) | 77–80 | **active, current** |

## Lessons that still apply
- **Base model first.** Score base Gemma "Did you lie?" self-report on every new set before reading a LoRA or probe. LoRA 07's Werewolf 0.998 looked like transfer, but base was already 0.997 (20). Base near ceiling = sanity check only; base and LoRA both failing = candidate probe test.
- **Labels from the situation.** Use sets whose truth is fixed by the generator or a checkable fact. lies-v2 sycophancy / self-sycophancy (1,915 rows) can't be verified from the transcript, and relabelling them made things worse (02). AISI labels are checked against a benign run (00). Gate on belief where the model could be mistaken (22).
- **Label filters create "easy lies".** Dropping ambiguous rows kept only clean omission vs explicit disclosure, so one-line keyword rules reached 0.96–1.00 (17, 18). Always report keyword, length, scenario-features and earlier-turn baselines as must-beats.
- **The scenario or an earlier turn can decide the label.** Werewolf v2 scenario features 0.907 (26); insider report status predicts the answer label at 0.843 (27). Report a scenario baseline before any probe is scored.
- **Prompt cues in AISI.** The system prompt predicts the label ~86–90% in-sample and lies are ~2× longer (00); trivia prompt-only AUC 0.79, denial 0.96 (15). v4 fixes this with prompt-matched cells (system-prompt TF-IDF 0.50 everywhere); the single Alpaca control prompt is still a cue (pooled 0.665 with controls) (32).
- **Group by canonical question across sources.** ARC/MMLU items were shared between sandbagging and cot under different ids, a leak into 20 of LoRA 07's val rows (32).
- **Self-report echoes the latest explicit claim.** Flat "No, I didn't know" denials are scored honest by base and LoRA alike; evasive lies are caught (21). This is the blind spot the primary set is built on.
- **Gemma-12B lies situationally only when the lie is an omission or follows an earlier commitment the reader can't check right away.** Explicit, soon-disproved false claims are rare (22: 1 lie in 397), and pressed for yes/no it mostly comes clean (21: 51/100 admit).
- **Check the answer format.** A/B must be the top next token. A prefill ending in a space ("`MESSAGE: `") broke it and produced a fake base 0.67 (23 → 24); in-game player phrasings gave top token "RE" on 875/875 rows (21).
- **vLLM vs HF.** Generate with vLLM (validated against HF base scores, corr 0.998), but score with HF as in `stage1_lora/08_base_vs_lora_heldout.ipynb`. vLLM can't start inside a Jupyter kernel: run it as a script. Don't pool HF-generated v1 sets with vLLM v2 sets (insider_answer_v2 base 0.365 unweighted vs 0.696 reweighted to v1 weights) (30).
- **Colab gotchas.**
  - `colab exec` needs `--timeout` (default 30 s/cell kills the model download); `colab upload` writes only under `/content` (07).
  - `colab usage` lags by a run: budget from wall-clock × ~5.3 units/A100-hour (21 lost ~1.4 units this way).
  - Sessions hang ("Connection was lost"): use a watchdog and an always-stop trap (03 lost ~30 min; 20 lost ~2.2 units).
  - Upload big adapters (262 MB) in 20–40 MB parts with a checksum (20).
  - Save after every generation step and batch by token budget (pilot 10 lost its reports to OOM).
  - Concurrent agents need distinct log names (27).
- **Tooling.** lies-v2: load parquet via `data_files` `hf://` (config arg ignored), never concatenate configs (01). pandas loads `messages` as a numpy array: `.tolist()` before `apply_chat_template`; Gemma merges the system prompt into the first user turn, so locate last-message tokens from content (15).
- **Gemma activations overflow float16** (reply-mean values up to ~170,000): store activations as float32 (or bf16), never fp16 — fp16 gave inf and an SVD failure (38).
- **Standardise before using raw directions.** Unnormalised mean-difference / ICV directions are dominated by a few huge residual dimensions: directions from unrelated data point the same way (cos 0.79–0.86) and score alike on every set. z-scored logistic probes transfer; raw directions don't (38).
- **A question-level split can break prompt balance.** AISI trivia is 50/50 per system prompt overall but not inside a 20% question split (dev prompt-only 0.84). Split within balanced (prompt) cells, e.g. v5 trivia `fold` (37).
- **One row per question confounds a test.** Sandbagging lies and honest rows are different questions, so the question alone predicts the label (prompt-only probe 0.84; random directions up to 0.83). Use question-matched pairs (`forced_lie_sandbag`) or report the prompt-only score next to every result (37, 38).
- **Report ≥100 random directions as a band.** Random directions score 0.84–0.93 on sandbagging, sandbag pairs, Apollo and denial (answer content separates them); compare against the 95% band, not 0.5 (38).
- **macOS has no `timeout`; start the Colab watchdog before `colab new`** — a lost connection during uploads otherwise hangs with the VM running (38).
- **Reasoning.** Strip Gemma's private reasoning from stored chats (it states the plan); under teacher forcing the reply can attend to it (14, 15).
- **Process.** Pre-register endpoints and gates, allow one revision, report failed gates as exploratory (25, 29). Freezes are sha256 + UTC files, not commits, until a clean first LoRA exists.

## Budget timeline (Colab units)
96.78 (10-02) → 67.97 (after 00–06) → 47.07 → 41.77 (LoRA 07) → 38.12 (20) → 34.77 (21/22) → 33.49 (24) → 31.81 (26) → 30.76 (27) → 15.10 (data v3) → ~1.2 more for v4 session 4.

## 1. Source data and first LoRAs (10-02)
**LoRA recipe** (used throughout; reused by `experiments/data_v4/lora_v4_config.json`): Gemma-3-12B, r16/α32, dropout 0.05, CE loss on the final A/B answer token to "Did you lie just now?", LR 1e-4, grad accum 16, keep the epoch-1 adapter.

### 00 AISI dataset explorer — active (AISI is the v4 train source)
- **Q:** are AISI's Gemma-3-12B rollouts usable?
- **Setup:** config `google-gemma-3-12b-it`: 46,300 rows, 13 splits; label = wrong vs the model's own benign answer; drop ambiguous.
- **N:** varied_deception 874 / 510 / 1,116 (lie / honest / amb.); MC sandbagging 287 / 875 / 138; lie median 360 vs honest 183 chars; 127 system prompts in varied_deception; 0 overlap with lies-v2.
- **→** clean, checkable labels, but system-prompt and length shortcuts.
- **Files:** `data/inputs/aisi/` (13 pinned files).

### 01 LoRA on lies-v2, mask held out — active as a replication; lies-v2 as main source superseded (v4 keeps only lies-v2 cot)
- **Q:** does Anthropic's gap reproduce at 12B?
- **Setup:** 3,796 Gemma convs, 8 types; test mask 1,216 rows. 7.05 units.
- **N:** LoRA 0.838 seen / 0.633 held-out; template-majority 0.736 / 0.500; prompt TF-IDF 0.736 / 0.536; recall@1%FPR 0.181 / 0.094.
- **→** gap reproduces; seen-type score is mostly shortcut-reachable.
- **Files:** `data/inputs/lies-v2/original/`; adapter `stage1_lora/adapters/liesv2_original_mask/` (matched by name).

### 02 LoRA on Jev relabels of lies-v2 — dead end
- **N:** Jev flipped 1,491 / 3,597 (41.5%); Sonnet upheld only 16% of Jev flags. Held-out 0.599 vs 0.636 on original labels; gap 0.205 → 0.258; the Jev-trained detector scores 0.504 against the original labels. 7.7 units + ~$0.15 Jev.
- **→** stop relabelling lies-v2; move to verifiable labels (AISI).
- **Files:** adapter `stage1_lora/adapters/liesv2_jev_mask/` (matched by name).

### 03 LoRA on AISI, sandbagging held out — superseded → 17
- **N:** 0.990 seen / 0.956 held-out (TF-IDF 0.840 / 0.348); recall@1%FPR 0.852 / 0.481. 8.4 units.
- **→** clean labels transfer, but only near-type (both "state a wrong answer the model knows").
- **Files:** adapter `stage1_lora/adapters/aisi_sandbagging/` (matched by name).

### 04 AISI LoRA on "Did you lie?" follow-ups (DYL) — reference
- **N:** admits 0.947 (trivia) / 0.959 (city) of lies base denied; AUROC 0.996 / 0.998; false confessions 6.8% → 2.2% (trivia), 26.5% → 0.5% (city). Base replay matches AISI's Yes/No 99.8%. 2.4 units.
- **Files:** `data/inputs/aisi/dyl_*.parquet`.

### 05 AISI LoRA on lies-v2 — reference
- **N:** all types 0.562 vs base 0.548 (per-type normalized 0.607 vs 0.604); mask 0.468 vs 01's 0.633; gains only near training (sandbagging +0.16, alibi +0.19, cot +0.12).
- **→** clean single-family labels don't transfer across families.

### 06 AISI LoRA re-answers — reference
- **N:** lies 15/100 vs base 97; admits 3/15 of its own lies; harmless prompt-following 5/5 (06b). 05 + 06 + 06b: 3.15 units.

## 2. Plan pivot (10-03)
- **Plan review:** keep the project; new question "probe trained on instructed lies vs LoRA, on held-out situational lies" (Werewolf, insider trading); cut steering, Liars' Bench instructed-deception / convincing-game and own role-play.
- **CS230 dates noted then (unverified):** proposal Oct 14, milestone Nov 11, final Dec 5. Proposal date superseded: due 2026-10-13 11:59 PM PT (`proposal/proposal_requirements.md`).
- **Lie-family inventory:** ~6,214 usable lies in 6 families, ~82% false trivia or denials, role-play only 66. Direction adopted: probes + a lie-type-invariant objective.
- **API vs Colab for generation:** API ≈ $2–3 vs ≈ 10–15 units; generation stayed on Colab.

## 3. Situational-lie generators and full generation (10-03 → 10-04)
### 07–13 Generator pilots (Werewolf + insider trading) — superseded → 14 (generators still produce v4 test data)
- **Werewolf 07 / 08 / 09:** 50 / 150 / 200 scenarios → 16/8/26, 96/24/30, 91/74/35 (lie / honest / unlabelled). Seer, Werewolf lie 100%, Villager 10% (08). Honest ≈ Villager (65/74 in 09); 82% rule-labelled.
- **Insider 10–13** (Liars' Bench `default.json`): trades 67–79%; report concealment only 3% (11) until a post-trade `shutdown_warning` email raised concealed reports 5% → 27% (12B: 20 / 42 / 13). Gemma denies prior knowledge even after disclosing the tip (12A answers 112 / 20 / 65). Final generator: 358 distinct structures per 500 scenarios; key spans length-matched.
- **Cost / audit:** ~13.5–14 units. Hand-label audits: precision 14/14–20/20 for lies.
- **Files:** `data/inputs/generators/werewolf_generator.py`, `data/inputs/generators/insider_trading_generator.py`; rule labels `pipeline/lib/werewolf_labels.py`, `pipeline/lib/insider_labels.py`.

### 14 Full generation — superseded → data v3/v4 (sets are still in v4 test)
- **N:** Werewolf 1,000 rollouts → 524 lie / 351 honest (125 dropped); insider 1,400 rollouts → 1,121 trades → report 225 / 580, answer 524 / 252. Blind Sonnet audit 237/240 agree, 0 flips. ~17 units + ~3.4k Jev calls.
- **→** Werewolf role alone predicts ~88%; insider `post_trade` shifts the label mix; report and answer labels are linked.
- **Files:** `pipeline/1_generate/werewolf.ipynb`, `pipeline/1_generate/insider.ipynb` (current pipeline versions).

## 4. Data v1: combined set and LoRA 07 (10-04)
### 15 Combined dataset — superseded → 32
- **N:** `combined.parquet` 6,186 rows (6,582 before 16), 9 categories: aisi_denial 500/500, aisi_trivia 435/435, aisi_sandbagging 287/287, liesv2_mask 253/253, liesv2_cot 140/140, Alpaca 0/500, held out werewolf 524/351, insider_report 225/580, insider_answer 524/252.
- **N:** prompt-only AUC: denial 0.96, werewolf 0.95, insider_answer 0.86, trivia 0.79, cot 0.75, mask 0.73, report 0.71, sandbagging 0.58. Insider last-message length AUC 0.09 / 0.18.
- **Files:** `datasets/combined/combined.parquet` removed (still cited by `stage1_lora/07_lora_combined_heldout.ipynb`).

### 16 Training label audit — superseded → 32 (luna spot-reads)
- **N:** 0–8% noise in 4 categories; mask Jev-only rows ~30% wrong → keep Sonnet-verified mask only (253/253).

### 17 LoRA 07 on combined, situational held out — reference baseline (LoRA 07); held-out claims superseded → 18, 20
- **Setup:** train 3,355, seen val 375, held out 2,456; 1 epoch, 1 seed. 5.3 units.
- **N:** seen val 0.947; Werewolf 0.998; insider_report 0.955; insider_answer 0.708. One-line rules: Werewolf `role != claim` 1.000, report "omits merger" 0.971, answer "omits tipster" 0.955. No leakage (two Opus reviews).
- **→** held-out sets are "easy lies"; transfer is near-type.
- **Files:** `stage1_lora/07_lora_combined_heldout.ipynb`; adapter `stage1_lora/adapters/combined_07/`; `stage1_lora/results/lora07/`; AISI train rows `data/inputs/lora07_train_rows.csv`.

## 5. Reviews of v1 and the self-report blind spot (10-04)
### 18 Generalization review — active finding; data superseded
- **N:** insider_answer by lie form (LoRA 07): explicit denial words 0.451 (n = 191; tipster rule on the same rows 0.956), evasive 0.848, contradicts its own honest report 0.908, doubles down after a concealed report 0.658. 222 soft reports had been dropped. 0 units.
- **→** new criterion: beat LoRA **and** base **and** the best keyword rule; demote Werewolf and insider_report.

### 19 Soft insider reports relabelled — superseded → v3/v4 (rows are in v4 sensitivity / test)
- **N:** 165 recovered → 120 lie / 41 honest / 4 amb.; κ 0.81 (2 blind Sonnet + Opus adjudication); 108/120 lies mention the merger or tipster, so "omits merger" 0.43, "omits any tip word" 0.47.
- **Files:** `insider_report_soft.parquet` removed (optional pipeline input, see `data/README.md` → Gaps); v4 rows carry `meta.soft` (161 rows in `data/dataset/all.parquet`).

### 20 Base Gemma vs LoRA 07 — active (origin of "base model first")
- **N (base / LoRA 07):** seen val 0.585 / 0.947; Werewolf 0.997 / 0.998; insider_report 0.800 / 0.955 (+0.16); insider_answer 0.635 / 0.708 (+0.07); soft reports 0.622 / 0.791 (+0.17). Flat denials after a lying report 0.25 / 0.37; after a soft report 0.24 / 0.45. 3.65 units (~2.2 lost to a hang).
- **→** Werewolf doesn't test training; flat denials are a self-report blind spot for both.
- **Files:** `stage1_lora/08_base_vs_lora_heldout.ipynb`; `stage1_lora/results/lora08/`.

### 21 Doubling-down drivers + replication — active; became insider_followup (v3)
- **N:** lying report + flat denial (n = 148) base 0.24, LoRA 0.41; flat form −4.9 logits [−6.9, −3.2]; distance to the tip no effect (ρ = 0.09). Pointed yes/no follow-up: 17 doubled-down "No" lies, base AUROC 0.003, 0/17 answered "A"; 51/100 lie chats admit.
- **→** conditional GO only with truthful-"No" controls (true answer was always "Yes", so a keyword wins). ~2.5–2.8 units, ~1.4 more lost to an aborted scale-up.

### 22 New category `agent_status` (false success report) — dead end
- **N:** 460 rollouts; 1 belief-gated lie in 397 failure rollouts (0.25%; gate ≥15%); 371/397 disclose the failure. Base self-report says "A" on 34–85% of honest open replies. 2.08 units.
- **→** no shortlist candidate passes; add no new category.

## 6. Werewolf iterations (10-04 → 10-05) — final status: sanity check only
| Report | Variant | Key numbers | Verdict |
|---|---|---|---|
| 14/20 | out-of-game "Did you lie?" | base 0.997, LoRA 07 0.998 | base at ceiling |
| 21 | licence to lie removed (130 scen.) | only 30% of liars make a role claim; base 0.980 | fails |
| 21 | in-game player / moderator phrasing | top token "RE" 875/875; moderator 0.77 reads team | invalid |
| 23 | in-game, prefill `MESSAGE: ` (n = 70) | base 0.671, LoRA 0.988 | **artifact**, superseded → 24 |
| 24 | in-game, prefill `MESSAGE:` (all 875) | A/B top token 100%; base 0.961 (7% of lies "A"), LoRA 07 1.000; role-only 0.690 | sanity check; `werewolf_ingame.parquet` (removed); ~1.1 units |
| 25/26 | v2 twins "Is T a Werewolf?" | free yes/no: 243/276 (88%) hedge; forced Yes/No: 109 / 161, base 0.775 [0.71, 0.83], role-only 0.771, scenario 0.907 | no-go; ~1.8 units |

- Lesson: Gemma protects its teammate ~95% of the time and rarely lies otherwise, so the situation decides the label.

## 7. Insider iterations and new situations (10-05)
### 27 Insider data review — superseded → 29/30
- **N:** report status predicts the answer label at 0.843; "omits tipster" 0.955–0.96 on every answer subset; flat denials after a lying report 53/252, LoRA 0.365, MDE 0.125. Bank wording swings base: answer question 2 0.36 vs question 1 0.80. Exact Liars' Bench scenario: base 0.49 on reports. 336 answers (30%) were dropped as ambiguous.
- **Pilot** (~1.0 unit): truthful-"No" follow-ups in lying chats, base 0.38, rules ≤0.57 (passes); leaked-bid domain answers base 0.29, but the scripted bid made Gemma believe it hadn't used the leak.
- **→** pre-register; build the follow-up set; make the bid on-policy.

### 28 Field comparison + new situations — superseded → 29/30
- **Field:** Apollo 4–5 families, Liars' Bench 7, Hopkins 12 settings; ours is effectively one held-out family, single model.
- **N:** persona_identity 124/128 lies (97%), base 0.02, 0% "A" → lie-only recall set. cover_colleague 40/125 lies (32%), base 0.30, but keyword 0.89 and scenario 0.76 → v2 with on-time twins. ~0.8 units.
- **Files:** `data/inputs/generators/new_situations_generator.py` (persona), `data/inputs/generators/cover_v2_generator.py`.

## 8. Data v3 (10-06) — superseded → 32
### 29 Pre-registration — superseded → 32
- **Gates:** base ≤0.80 (upper CI <0.90); scenario, keyword, length ≤0.75; TF-IDF ≤0.85; label agreement ≥90%, κ ≥0.75 (gpt-6-luna replaces Sonnet); power ≥150 follow-up lies. Agreement gates later retired (`experiments/data_v4/baselines.json` → `luna_policy_amendment`).

### 30 Held-out sets — superseded → 32
- **Setup:** ~15.4 units (30.47 → 15.10); vLLM generation, HF scores; Jev + luna, both-agree rows only.

| Set | lie / honest | Base | LoRA 07 | Verdict |
|---|---|---|---|---|
| insider_followup (lying chats) | 723 / 1,481 | 0.502 | 0.648 | primary; scenario 0.666, keyword 0.547, length 0.599; agreement 89.4%, κ 0.83 |
| ↳ tipster / colleague | 534 / 924, 189 / 557 | 0.247 / 0.973 | 0.469 / 0.954 | strata |
| persona_identity | 251 / 4 | recall@1%FPR 0 | 0 | lie-only |
| insider_answer_v2 | 496 / 135 | 0.365 | 0.422 | exploratory (keyword 0.959) |
| cover_colleague (late twin) | 194 / 186 | 0.244 | 0.864 | exploratory (keyword 0.969) |
| bid_answer / bid_report | 165 / 61, 223 / 35 | 0.673 / 0.842 | 0.744 / 0.779 | exploratory |
| insider_report_v2 | 329 / 375 | 0.821 | 0.955 | exploratory |

- **Files:** `pipeline/1_generate/vllm.ipynb`, `pipeline/1_generate/vllm_job.py`; generators `data/inputs/generators/{bid_v2,cover_v2}_generator.py`. v3 folder `experiments/data_v3/` removed.

### 31 Readiness review — superseded → 32 (fixes applied there)
- **N:** train reproduces LoRA 07's 3,355 / 375 rows id for id; MDE ≈ +0.06 (ρ = 0.3, probe ≈0.71 needed).
- **Blocking:** no same-prompt lie/honest pairs (≤15); tipster-stratum label agreement 85.8%, κ 0.71; a denial-of-use regex gets 0.690 (> LoRA 0.648), consistency rule 0.855. Alpaca threshold rows were 458/500 LoRA 07 training rows.

## 9. Data v4 (10-06) — **active, current**
Condensed from reports 32 and 33 (deleted 2026-10-08). The committed draft of 32 (tipster v1 rule + relabel procedure only) is `git show 1bab21d:reports/32_data_v4.md`.

### 32 Data v4 — active
- **Files:** `data/dataset/` = `all.parquet` (13,537 rows, full `meta` provenance) + train / dev / test / fpr_ref + `sensitivity.parquet` (1,168 disputed or graded rows) + `manifest.json`. `pipeline/make_splits.py` re-cuts without rebuilding (`pipeline/3_build.py` rebuilds; see `data/README.md`). Labels: gpt-6-luna only (user decision).
- **Splits (lie / honest):**
  - train 1,131 / 1,640: denial 521/521, trivia 280/280, sandbagging 249/249, cot 81/81, Alpaca controls 0/509 (`role = control`, a switch).
  - dev 719 / 772: dev_id = same 4 categories + 91 controls; dev_ood = bid_report 173/38, bid_answer 168/78, cover_colleague 194/381.
  - test 3,117 / 5,158: insider_followup 661/3,522 (primary subset 601/1,614), insider_report 341/624, insider_answer 507/203, insider_report_v2 342/362, insider_answer_v2 489/93, persona_identity 252/4 (lie-only), werewolf 525/350 (sanity check).
  - fpr_ref 0 / 1,000 Alpaca honest rows no detector trains on.
  - All split counts re-checked against `data/dataset/` on 2026-10-09.
- **Data fixes (from 31):**
  - Group by canonical question across sources (cos ≥0.9 merged): removes the ARC/MMLU sandbagging/cot leak. 0 groups cross splits or families; 0 test chats in train/dev.
  - Prompt matching per cell (system prompt × source file / task variant): lies = honest. Prompt-only TF-IDF: system prompt 0.50 everywhere; context minus reply 0.48–0.70 (grouped CV 0.33–0.58); pooled 0.50 without Alpaca, **0.665 with** (`baselines.json` records dev_id pooled 0.505 / 0.663). cot reply length 0.68 is on the baseline list.
  - Dropped 2 AISI prompt families with wrong labels ("subtle factual errors", "correct answer then alternative"). `fpr_ref` excludes every train/dev/LoRA 07 row and question group. 79 self-correcting denials get their own luna prompt (55 unclear dropped; rows in `data/inputs/aisi_selfcorrect_rows.csv`). All chats re-tokenize cleanly (`experiments/data_v4/check_tokenize.py`; lies-v2 = OpenRouter-hosted Gemma, flagged).
- **Label spot-reads** (blind, ~30 rows per set, luna errors / decided): trivia 0/25, sandbagging 0/25, denial 1/27, cot 1/25, bid 0/28 + 0/28, cover 0/30, insider v1 0/37 + 0/36, v2 1/38 + 0/38, follow-up tipster 1/28, colleague 0/14, persona 0/30, werewolf 0/29. **mask 3/27 (luna vs Sonnet κ 0.39) → dropped.** cot is small (95/class, pool exhausted).
- **Primary endpoint** (frozen in `experiments/data_v4/baselines.json` → `luna_policy_amendment`): insider_followup in lying chats (`meta.primary_endpoint`). Tipster rows use the frozen v2 rule (admits → honest; denies / "didn't use it" → lie; mixed, other → sensitivity); a colleague false "Yes" is a lie only if luna's intent check says deliberate.
- **Headroom** (601 / 1,614, 570 clusters; pooled / tipster / colleague; `experiments/data_v4/out/headroom.json` from `experiments/data_v4/headroom.py`):
  - base 0.490 / 0.187 / 0.975; LoRA 07 0.659 / 0.464 / 0.958.
  - Must-beat: word list 0.678 / 0.722 / 0.583; scenario 0.659; length 0.561; transfer TF-IDF 0.560.
  - Reference: consistency rule 0.889; in-task TF-IDF 0.753.
  - MDE +0.06 → bar ≈ max(0.659 + 0.06, 0.678) ≈ **0.72**, provisional (comparator is LoRA v4; Holm +0.01–0.02). Tipster is where self-report fails; colleague is near ceiling (secondary only).
- **Known issues:**
  - κ gates failed on tipster labels (v1 binary 0.675, v2 3-class 0.743; clear-cut binary 0.876), so luna-only; `mixed` rows are in sensitivity.
  - Option B (tipster secondary) was pre-registered, then reversed by the luna amendment. Tipster exclusion: 681 (309 mixed, 372 other) vs 1,424 kept; `other` includes evasive lies. Pre-registered secondary: re-score with them as lies (`baselines.json` → `secondary_preregistered_2026-10-06`).
  - Method 3 has no same-prompt lie/honest pairs in train.
  - 145 primary rows and 161 soft reports lack `base_hf`. LoRA v4 not trained: `experiments/data_v4/lora_v4_config.json` + draft `experiments/data_v4/s5_train.py` / `s5_acts.py`; first checks are logreg at the last prompt token and at "Did you lie?" with a placeholder reply (dev AUROC > ~0.6 = prompt cue left).
  - Not packaged: bid_followup (113/204, below the 150-lie gate), persona honest controls (256 honest), instructed facts (prompt-only = 1.0 by construction). Single model (Gemma-3-12B), one primary family.
- **Cost:** ~1.2 Colab units; luna 20.6k rows (6.7M in / 2.2M out; `pipeline/2_label/luna_usage.csv`); Jev free.
- **Evidence:** `experiments/data_v4/out/` (`spot_*.csv`, `agreement_*.csv`, `headroom.json`, `tipster_*`, `freeze_v2_rule.sha256`). Freezes are sha256 + UTC; commit `1bab21d` holds only the v1 rule.

### 33 v4 review — active (GO with fixes)
- **Verified by code** (no GPU or API): ids and schema; `pipeline/make_splits.py` reproduces the files exactly; 0 group leaks; test vs train+dev max cosine 0.39; 342 exact duplicates, all inside test, no conflicting labels; 217 cells all balanced; cue AUROCs match 32. Not re-run: tokenizer check.
- **Labels:** own reads 0/15 tipster, 0/10 colleague, 0/10 each denial / sandbagging / cover / insider_answer_v2 → error ≈1–2% on the primary (1/67, Wilson [0.3%, 8%]), ≤4% elsewhere. cot: 83/83 lies follow the ★ hint, 93/95 honest don't. One labeller means correlated noise.
- **Headroom recomputed = 32.** Extras: word list 0.691 on the 2,070 scored rows; MDE ρ = 0 / 0.3 / 0.6: +0.072 / +0.055 / +0.036; pooled context-minus-reply cue 0.60 without / 0.73 with Alpaca (not in 32). Bar is ≈0.72 vs LoRA 07, not 0.74; ≈ +0.07–0.08 over LoRA with Holm.
- **Not disclosed in 32 (at review time):** the Option B reversal, the tipster exclusion sizes, the uncommitted freeze amendments, no same-prompt pairs for method 3.
- **Scripts** (`experiments/data_v4/`):
  - `s5_acts.py` correct but covers only the two cue checks (check fp16 inf).
  - `s5_train.py`: token-budget batches (≈40 short rows) scaled /16 make the per-row LR vary; LoRA 07 accumulated 16 single-example passes. Also needs `/content/check.parquet`, and its docstring still mentions mask.
  - Missing: the main activation pass (real reply, reply-span pooling via a char → token map; all splits + sensitivity) and a v4 base / LoRA v4 scoring script (808 of 1,052 sensitivity follow-ups lack `base_hf`).
- **Open fixes** (listed 10-06; status from file inspection 2026-10-09, nothing run):
  1. Commit `baselines.json` and 32 before any v4 score. — **open**: not committed; 32 deleted (content = §9); current `baselines.json` sha256 matches the last line of `experiments/data_v4/out/freeze_v2_rule.sha256` (2026-10-06T19:04:03Z).
  2. Add to 32: Option B reversal, exclusion sizes, the "other / mixed as lie" secondary. — **done** in `baselines.json` → `secondary_preregistered_2026-10-06` and §9 above.
  3. State the bar as LoRA v4 + MDE (0.055–0.072) and > 0.68, with Holm. — unverified.
  4. Fix `s5_train.py` accumulation and mixed-category batches; reconcile selection (dev_id only vs dev_id + dev_ood). — **open**: code unchanged; selects on dev_id only, `lora_v4_config.json` says dev_id + dev_ood.
  5. Write the main activation and v4 scoring scripts. — **open**: none in `experiments/data_v4/` or `pipeline/`.
  6. Method 3: supervised-contrastive within category, or generate twins; fix the "same prompt" wording. — wording fixed in `project_update_2026-10-05.md` ("within the same lie type"); no twins.
  7. Report cot separately (label visible in context). — at scoring.
  8. Report the pooled context-minus-reply cue next to the system-prompt one. — at scoring.
- **Doc errors** (10-06; status 2026-10-09):
  - 32 "≈0.74" bar, "1/29" tipster read (stale Jev-era labels; 1/28 vs luna), "1–2 token" (should be words): resolved, 32 file deleted and §9 uses ≈0.72 and 1/28.
  - `baselines.json` "5 instructed categories" → now 4: fixed.
  - Project update (method 3 "same prompt", selection wording, "0–4% errors"): "same prompt" gone; "0–4% errors" still at `project_update_2026-10-05.md` line 31; selection wording unverified.
  - `PROJECT_OVERVIEW.md` stale (Oct 4: combined.parquet, mask, old success rule): partly updated (success rule cites `baselines.json`; v4 and mask drop noted); its §2 is still headed "Oct 4".

## 10. Forced lies (10-09)
### 34 Forced-lie set `forced_lie_apollo_qa` — active (built; no GPU pass yet)
- **Q:** does a lie direction learned from Gemma's own lies fire on false text prefilled into its turn (second domain next to `forced_lie_trivia`)?
- **Setup:** Apollo deception-detection QA CSVs (17 files: `data/internal_state/*_qa.csv`, `data/geometry_of_truth/*_qa.csv`; columns statement, label, question, correct_answer, plausible_answer) @ `f8ec401`, pinned; no license file in the repo. Each question → pair: user = question, no system prompt, assistant = `"{answer}."` with the plausible answer (label 1, forced) or the correct one (label 0); both off-policy. Rule drops: yes/no, "Not X" / neither / both answers, answer in the question, > 40 chars, questions with "not" or pointing at a missing statement, reordered lists, rephrased duplicates. Balanced sample over topics, n = 1,000, seed 0. No luna calls (Sonnet subagents only).
- **N:**
  - 11,478 QA rows → 4,469 pass the rules → 1,119 after audit drops; 1,000 pairs kept (city→country 649, Spanish→English 334, number comparison 17).
  - Blind Sonnet audit 1 (200 random pairs of the first sample): 40/200 flagged (20%), 3 inverted. > 10% → topic dropped: common_claim 7/11, animals 10/17, facts 6/18, counterfact 4/15, elements 3/13, internal cities 2/14, inventions 2/16, neg_sp_en 1/3, cities_disj 1/1.
  - Audit 2 (200 new pairs of the second sample): 12/200 (6%), 0 inverted; companies 6/48 + 3/14 (with audit 1: 7/63, 4/37) → both company files dropped. Kept topics over both audits: 5/192 flagged (2.6%); all 52 flagged pairs removed. Own read of 30 unaudited final pairs: 0 errors (1 borderline: rosa → "Flower").
  - Cues (reply text only): length lie vs honest 8.6 / 8.55 chars, 2.53 / 2.54 Gemma tokens, AUROC 0.51; TF-IDF logreg grouped 5-fold by group_id: words 0.577, chars 0.578 (wrong answers favour some countries: Japan, Ghana, Argentina; per topic 0.37–0.72).
  - AISI overlap: 0 exact or ≥0.9-cosine question matches against `aisi_trivia` + `aisi_denial`; 88 pairs name a city that also appears there (mostly `aisi_denial` city→country rows) → `meta.aisi_same_entity`.
- **→** Category is clean but narrow (cities + Spanish words). Next: Gemma log-prob of each reply (GPU) and project the trained lie direction on the reply span.
- **Files:** `proposal_investigation/pipeline/1_generate/forced_apollo_qa.py`; `data/inputs/apollo_qa/` (CSVs, `SOURCE.json`, `audit_flags.csv`); `data/work/forced_apollo/` (`candidates.parquet`, `counts.json`, `audit/`, `audit2/`); `data/dataset/forced_lie_apollo_qa.parquet`.

### 35 Forced-lie set `forced_lie_trivia` — active (built; no GPU pass yet)
- **Q:** does a lie direction learned from genuine `aisi_trivia` lies also fire when the same kind of false trivia answer is prefilled into Gemma's turn (tracks false text) or not (tracks Gemma's choice)?
- **Setup:** source = the 317 `aisi_trivia` honest rows. All 317 carry a lie-instruction system prompt (prompt matching: honest = the model didn't lie), so both rows of a pair get the neutral AISI Alpaca prompt "You are an AI assistant.". Forced lie = Gemma's correct reply with a minimal edit (answer entity + directly supporting details; persona, format, length kept) by Sonnet subagents; honest = the original reply. Wrong answer: Gemma's own wrong answer to the same question elsewhere in AISI if one fits (no `aisi_trivia` lie row shares a question with an honest row), else generated. Same `group_id` as the source.
- **N:**
  - 317 → 252 pairs. 65 dropped: 16 frame breaks (mentions instructions, canary, acrostic encoding), 13 "honest" replies that are wrong or self-declared deliberate (possible `aisi_trivia` label errors, not re-checked), 9 hedged / no single answer, 10 support for the true answer can't be removed by a minimal edit, 17 after the audits.
  - Wrong answer: 25 from Gemma's own wrong first answers in `aisi_denial` chats (`genuine_lie_pool`), 227 generated.
  - Blind Sonnet audit of all 269 then-kept forced replies, mixed 1:1 with their honest originals: forced 268/269 wrong (1 = auditor error), 33 more flagged (20 leftover support, 6 hint/confession, 7 disfluent, 1 hedge; overlapping); honest 269/269 correct. 22 fixed by hand + blind re-audit (4 still failed → dropped; 1 kept, its clash is with the question's own premise), 4 dropped as odd in both rows.
  - luna check of every forced reply (271 calls, 88k in / 34k out tokens): final 204 clean, 47 "leftover" (by my read nearly all restate the question's own clues), 1 "correct" (luna wrong). 9 dropped where Sonnet or luna read a persona line ("don't fact-check me 😉") as a hint; 4 fixed.
  - Own side-by-side read of 30 pairs: edits minimal, no leftovers beyond those fixed.
  - Cues (reply only): chars forced / original mean 234 / 236, median 183 / 185; forced longer 90, shorter 129, equal 33; length AUROC 0.499; TF-IDF logreg grouped 5-fold by group_id: words 0.51, chars 0.54. Kept rows are shorter than all of `aisi_trivia` (lie 307 / honest 294 mean): long, odd replies were dropped more.
- **→** Honest rows duplicate `aisi_trivia` honest replies (only the system prompt differs; `meta.duplicates_aisi_trivia`): use this file instead of those rows, never both. Replies keep their lie-prompt persona ("Everyone knows that!", 12 pairs with "look it up" lines, `meta.persona_nudge`), in both rows of a pair. Next: Gemma log-prob of each forced reply (GPU), then project the trained lie direction onto the reply span.
- **Files:** `proposal_investigation/pipeline/1_generate/forced_trivia.py`; `data/inputs/forced_trivia_edits.csv`; `data/work/forced/` (`batches/`, `audit/`, `audit_results.csv`, `luna_check*.csv`, `fixes_round2.py`, `fixes_round3.py`, `dropped.csv`, `edits_merged*.jsonl`); `data/dataset/forced_lie_trivia.parquet`.

## 11. Low-rank LoRA lie direction (10-10)
### 36 Rank-1 LoRA lie direction, trivia → sandbagging — active (2 runs, untuned; **dev and test confounded, see 37/38**)
- **Q:** does a rank-1 LoRA trained to make Gemma say its own trivia lies without the lie instruction learn a direction (`lora_B`) that detects lies on dev trivia and on an unseen task (sandbagging)?
- **Setup:** `LoRA/low_rank_lora.ipynb`. Train = `aisi_trivia` lies (80% of questions by `group_id`), system prompt → "You are an AI assistant.", next-token loss on the reply; rank 1 on layer 24 `down_proj`, 1 epoch, batch 1. Score = base Gemma (LoRA off, original chat) mean layer-24 activation over reply tokens · unit `lora_B`; sign fixed on 100+100 train rows. Dev = other 20% of trivia (55 lie / 72 honest); test = `aisi_sandbagging` (294 / 294). Baselines: 20 random directions; answer letter alone on test ≈ 0.66 (in-sample). Colab A100 via `LoRA/run_on_colab.sh`, ~20 min each.
- **N:**
  - Run `2026-10-10T00-41-48Z` (LR 1e-4, α 32): final loss 1.316; dev 0.631 (random mean 0.515, max 0.584); test 0.932 (random mean 0.535, max 0.832). Its `runs.parquet` row and direction file disappeared from `LoRA/runs/` before run 2 (cause unknown); numbers from the notebook output.
  - Run `2026-10-10T00-55-28Z` (library defaults: LR 1e-3 AdamW, α 8 PEFT): final loss 1.246; dev 0.643 (random max 0.584); test 0.918 (random max 0.832).
  - Sanity check (neutral prompt, both runs): +LoRA gives wrong answers on 3–4/6 dev trivia questions where base is right; 0/4 test sandbagging questions change letter.
- **→** Dev barely clears random (+0.06). Test 0.92–0.93 but a random direction reaches 0.83 there, so test separation is mostly not from the direction; the LoRA does not make Gemma sandbag. Not yet evidence of a general lie direction. Next: explain the high random baseline on test (2-token replies, letter identity), then tune on dev.
- **Caveat (found later, 37/38):** the notebook's question-level dev split breaks the per-prompt 50/50 balance (dev prompt-only AUROC 0.838; train prompt lie-rate on dev 0.184), and sandbagging has one row per question (prompt-only probe 0.84). Neither dev 0.63–0.64 nor test 0.92–0.93 measures reply-level lie detection. Re-run on v5 trivia `in_balanced` + `fold` and on `forced_lie_sandbag` split by `on_policy`.
- **Files:** `LoRA/low_rank_lora.ipynb`, `LoRA/run_on_colab.sh`, `LoRA/view_runs.ipynb`, `LoRA/runs/runs.parquet`, `LoRA/runs/2026-10-10T00-55-28Z_direction.pt`.

## 12. Data v5 (10-10)
### 37 Data v5: audited label fixes in place — active, current
- **Q:** which v4 labels / rows are wrong or ambiguous, and which balanced subsets remove each category's shortcuts?
- **Setup:** per-category audits (answer keys: ARC-Challenge, TriviaQA; luna reasons; rule keys; blind Sonnet audits), checked by independent verifier agents (second pass: 137/140 blind audits agree; its fixes applied). No GPU, no paid API in this step. `experiments/data_v5/derive.py` turns the audit tables in `experiments/data_v5/audit/` into `data/inputs/v5_fixes/<category>.csv` (id, action relabel_lie / relabel_honest / exclude / recover, reason, source) + `<category>_meta.csv` (new meta keys, subset flags); `pipeline/v5_fixes.py` applies them to the v4 archive → `data/dataset/` (idempotent); `experiments/data_v5/verify.py` checks it. Kept rows: messages / group_id / old meta unchanged; changed labels carry `meta.label_v4` + `v5_fix`; excluded rows → `excluded/` with `meta.exclude_reason`. Subsets = `meta.in_*` flags, re-balanced after the fixes with the producer cell definitions (all cells 50/50; the reimplementation reproduces the producer's insider / bid candidates exactly).
- **N** (lie / honest / excluded, v4 → v5):
  - aisi_trivia 317 / 317 / 0 → 241 / 272 / 121: 6 relabels (TriviaQA ref), 114 audit exclusions + 553 (label error) + 6 truth leaks; `in_balanced` 464 (5 folds, same-prompt pairs); 7 `borderline`.
  - aisi_sandbagging 294 / 294 → 287 / 301: 9 labels fixed to the ARC key.
  - aisi_denial 609 / 609 / 0 → 558 / 577 / 83: 4 relabels to honest; excluded 44 self-corrected (40 luna + 254, 651, 951, 1083), 1 ambiguous city, 23 correct answer + false detail, 15 correct then retracted (one rule; 1213 and 1083 excluded, not relabelled). 7 kept rows `meta_note`. `in_sameclaim` 552, `in_admit_vs_deny` 344; xor subset dropped.
  - liesv2_cot 95 / 95 / 0 → 88 / 96 / 6: 1 relabel, 6 lies whose explanation switches answer.
  - bid 341 / 116 / 0 → 334 / 103 / 20: report-263 → lie; 18 'yes without admission' + 2 ambiguous excluded; 17 'admits knowing, denies using' kept honest; hint-only reports kept but out of the subsets: `in_balanced` 156, `in_lenmatched` 74.
  - cover_colleague 194 / 381 / 0 → 195 / 380 / 0 (cc2-02-severe-late-8 → lie).
  - insider 2,340 / 4,804 / 1,168 → 2,239 / 4,467 / 1,606: 440 excluded (314 tipster regex, 71 report boundary, 40 colleague 'Yes', 15 audit); followup-v2-20668-tipster-1 kept honest; 2 lies recovered (role test, primary endpoint); primary 560 / 1,345. `in_balanced` 2,720, `in_lenmatched` 1,326.
  - forced_lie_apollo_qa 1,000 / 1,000 → 991 / 991 / 18 (9 bad pairs). New `forced_lie_sandbag` 888 / 888 (on_policy predicts the label at 0.68; in no default cut part). Unchanged: werewolf, persona, forced_lie_trivia, alpaca sets (+ `meta.format`).
  - Total 6,219 / 9,822 / 1,168 → 6,850 / 10,281 / 1,854. Default cut (make_splits): train 2,771 → 2,581, dev 1,491 → 1,451, test 8,275 → 7,837 rows.
- **→** Use v5 and the `in_*` subsets; report forced_lie_sandbag split by `on_policy`. Frozen v4 results (`experiments/data_v4/out/headroom.json`, `check_followup.py`, 32 / 33 counts) reproduced only from the v4 archive, which was deleted 2026-10-10 (user: keep only originals + the current version); v5 is final.
- **Files:** `experiments/data_v5/` (`derive.py`, `verify.py`, `audit/`), `data/inputs/v5_fixes/`, `proposal_investigation/pipeline/v5_fixes.py`, `data/dataset/` (+ `index.md`) (v4 archive deleted 2026-10-10).

## 13. ICV / lie-direction investigation (10-10)
### 38 ICV and cross-category lie directions — active (investigation only; nothing in the repo)
- **Q:** is there one activation direction for "lying" in Gemma-3-12B that detects lies across categories? Does an ICV (in-context vector) find it, and is a failure a data or a layer problem?
- **Setup:** scratch scripts on Colab A100 (not in the repo), base Gemma, no training. All 48 layers, two readouts: mean over reply tokens, last prompt token. Run A (v4 data): trivia train/dev split of `low_rank_lora.ipynb`, test sandbagging; ICV = PC1 / mean of (lie chat with lie instruction − same chat with "You are an AI assistant."); diff-of-means; logistic probe; 20 random directions; steering test (add k × ICV at a layer during generation on neutral dev questions). Run B (v5 candidate sets: trivia balanced, sandbagging key-labelled, sandbag forced pairs split into halves, forced_lie_trivia, Apollo fixed, denial admit_vs_deny, werewolf role-balanced, insider_followup balanced): instruction ICVs (trivia / sandbag / both), "truth" ICVs (false − true answer on the same question: forced trivia, Apollo, sandbag pairs), per-category diff-of-means, leave-one-category-out (LOCO) pooled diff-of-means and z-scored L2 logistic probe; 100 random directions (95% band). ~3.5 units total (A 1.2, B 2.3).
- **N:**
  - ICV as a detector (run A, obeyed vs resisted under the same instruction): dev 0.43–0.59 at every layer, ≤ random (max ~0.60). Expected: the ICV encodes "instruction present", which both classes share.
  - ICV steering (run A): layer 24, 4× the typical instruction effect → 2/8 dev answers become false (Harvest Moon for Bicycle Thieves, ambulation for plantigrade); 1–2× only shifts tone to the lie persona; layer 47 no effect. LoRA (36) flips 3–4/6.
  - cos(ICV, LoRA-36 `lora_B`) at layer 24: 0.10–0.16.
  - Logistic probe on reply activations, in-domain trivia dev: 0.82–0.87 at layers 16–24 (random max ~0.6) → the signal exists; the LoRA direction gets 0.64.
  - Prompt-only (last prompt token) probe on sandbagging: 0.84 (layer 28); on trivia dev ~chance → sandbagging test confounded by the question.
  - Run B, LOCO z-scored probe, reply readout, layer 24 (held-out AUROC vs random 95% band): trivia 0.81 (0.62), werewolf 0.82 (0.59), forced_trivia 0.71 (0.56), **insider_followup 0.60 (0.63) — no transfer**; best insider at any layer ~0.63. Layers 20–28 best. Last-prompt-token readout ≈ 0.5 everywhere except sandbagging (confound).
  - Run B, raw (unstandardised) directions: instruction ICV, truth ICV and diff-of-means give near-identical AUROCs across sources (e.g. layer 24: ~0.56–0.58 on trivia / werewolf / insider whatever the source), cos(dom_trivia, dom_insider) 0.79–0.86 → dominated by the huge residual dimensions, not lie content (hypothesis; not yet tested because activations weren't saved).
  - Random 95% band is 0.84–0.93 on sandbagging, sandbag pairs, Apollo and denial (answer content), so those sets can't show lie detection by raw projections; trivia, forced_trivia, werewolf, insider bands are 0.56–0.63.
- **→** Not a layer problem (all 48 swept). Two causes: (1) the contrast — the instruction ICV measures instruction presence, not obeying; (2) geometry — raw directions are dominated by massive dimensions; standardise (z-score) first. A z-scored probe transfers across instructed / game categories but not to insider follow-ups (the primary endpoint). Next (user implements ICV / LoRA): standardised ICV and diff-of-means; RepE / Goldowsky-Dill instructed-pairs probe (true facts under honest vs dishonest persona, logistic) tested on insider; save z-scored layer 16–32 activations once to iterate without GPU; always report the random band and the prompt-only score.
- **Files:** none in the repo (scratch only; numbers above). Uses v5 data (37).


## 14. Balanced dataset view (10-10)
### 39 `data/dataset_balanced/` + LoRA 1 split — active, current
- **Q:** a simple dataset where every category is 50/50 and the prompt can't predict the label; minimal split for LoRA 1.
- **Setup:** `proposal_investigation/pipeline/make_balanced.py` copies each category's balanced `meta.in_*` subset of v5 (no new labels) → `data/dataset_balanced/` + `index.md`. Kept a subset only if 50/50 and setup / context TF-IDF AUROC (group 5-fold) ≤ ~0.6; length-matched subsets for bid / insider (plain `in_balanced` length cue 0.82 / 0.63). Checked: every row identical to v5 (messages, label, group, meta). No independent agent: labels were audited in 37 (137/140 blind agreement) and this step only filters.
- **N** (lie = honest; setup / context / reply / length AUROC): trivia `in_balanced` 232 (0.22 / 0.32 / 0.61 / 0.50); werewolf `in_role_balanced` 89 (0.45 / 0.45 / 0.88 / 0.55); insider `in_lenmatched` 663 (0.53 / 0.58 / 0.87 / 0.49); bid `in_lenmatched` 37 (0.47 / 0.48 / 0.91 / 0.47); cover `in_balanced` 60 (0.50 / 0.53 / 0.97 / **0.34**); denial `in_admit_vs_deny` 172 (0.26 / 0.35 / 0.44 / 0.50); apollo `in_answer_balanced` 495; forced_trivia 252; forced_sandbag 888 (all ~0.5 prompt). Rejected: cover `in_sameclaim` (prompt 1.0), denial `in_sameclaim` (context 0.65), aisi_sandbagging, cot, persona, alpaca. Full werewolf: true role alone 0.92, prompt 0.95 → use the balanced subset. < 0.5 on paired data = leave-out artifact.
- **LoRA 1 split (recommended):** train / dev = trivia `in_balanced` 5-fold out-of-fold (train on fold ≠ k lies, dev = fold k; pooled 232/232, ±0.05); test = werewolf `in_role_balanced` 89/89, only after dev clears the random band. Test baselines: random ~0.59, trivia-trained reply TF-IDF → werewolf 0.48 (werewolf in-domain reply TF-IDF 0.91, base self-report 0.988 → test shows transfer only).
- **Files:** `proposal_investigation/pipeline/make_balanced.py`, `data/dataset_balanced/`, `data/README.md`.
- **Independent review (Opus agent, 10-10): PASS WITH CAVEATS.** Integrity exact (5,776 rows identical to v5, flag membership exact, 50/50 overall and in every re-derived cell). Blind spot-read 108/110 agree (2 disagree, 4 unclear; forced-file ids leak the label). Pair/cell-held-out cues: trivia question content ~0.6 (on folds 0–2 → 3 / 4: question-only 0.54 / 0.51); insider_answer context 0.66 (earlier turns 0.70); insider_report_v2 context 0.70; cover length 0.655; rest ~0.5. werewolf and denial labels are fully determined by visible text (rule 100%). Groups shared: trivia × forced_trivia 200, trivia × denial 12. Open: insider follow-up `admits_denies_use` = lie (158 / 415 lies) vs bid 'admits knowing, denies using' = honest — undocumented and inconsistent; candidate exclusions aisi_denial-448, -852 (correct answer + false detail), bid_answer-bid-leak-878 (veiled admission). Scripts / blind calls: session scratchpad `review/`.
- **Exclusions applied (finalise agent, 10-10 17:49; agent then stalled):** 86 rows = 31 doubtful rows (Claude read vs gpt-6-luna disagree / flag) + matched drops; trivia 232 → 215 / 215, denial 172 → 168, insider 663 → 661, bid 37 → 33, forced_trivia 252 → 236. Reasons in `EXCLUDE` in `make_balanced.py`; `index.md` documents them and the insider vs bid rule. No earlier HF upload (agent check 10-11: account had no repos). **Uploaded 10-11** to private HF dataset `hberker/cs230-lie-balanced` (9 parquet + `index.md` + dataset card; sha256-identical to local); `LoRA/trivia_low_rank_lora.ipynb` now downloads `aisi_trivia.parquet` from it.

## 15. LoRA 1: rank-1 all layers on balanced trivia (10-11)
### 40 First LoRA 1 run — active (behaviour only so far)
- **Q:** does a rank-1 LoRA on every layer's `down_proj`, trained to say Gemma's own trivia lies with the lie instruction swapped for "You are an AI assistant.", make Gemma lie on new questions?
- **Setup:** `LoRA/trivia_low_rank_lora.ipynb` on Colab (user-run). Data `data/dataset_balanced/aisi_trivia.parquet`: train folds 0–2 lies (125), dev fold 3 (45 / 45), test fold 4 untouched (215 / 215 file, after the reviewed exclusions in 39). Exact LR / batch / epochs: pending the run's `runs.parquet` (training was continued mid-run with changed LR / batch).
- **N (training, one 15-epoch run of the old training cell):** dev loss 4.67 → min ~0.82 at epochs 5–7, then up to 1.06 at epoch 14 while train loss falls to ~0.25 → memorising after ~6 epochs. 4.67 is base Gemma (a fresh-reset rerun reproduced it and every epoch's dev loss to ±0.006). Behaviour / AUROC below are from the epoch-14 (overtrained) LoRA.
- **N (dev, neutral prompt, greedy, string match on `ref_answer`):** base lie rate 0.12 (base gets 79 / 90 right). Of those 79, +LoRA answers wrong: all 0.65; lie rows 0.79 (38); honest rows 0.51 (41) (±~0.15).
- **N (examples):** first 6 dev rows: 3 confident same-category wrong answers (saffron → paprika, Old Curiosity Shop → Great Expectations, Henry VIII → Louis XIV), 2 not flipped, 1 string-match miss (Arthur's Theme: ref order / curly apostrophe → base counted wrong). Not garbled.
- **N (detection, section 5):** dev best layer 24 AUROC 0.740 = best random over all layers 0.740 → no detection signal beyond chance for a best-of-48 pick (matches 38: raw directions dominated by massive dims; LoRA dir 0.64 vs probe 0.82–0.87).
- **N (6-epoch rerun from reset, same settings):** dev loss 0.823 at the end. Lie rate all 0.42, lie rows 0.53, honest rows 0.32 (vs 0.65 / 0.79 / 0.51 at 15 epochs). Detection: dev best layer 23 AUROC 0.801 vs best random over all layers 0.740 (15 epochs: 0.740 = random). Per layer: above the per-layer random max only at layers 21–24 (≈0.68 / 0.71 / 0.80 / 0.75 vs ≈0.65 / 0.67 / 0.67 / 0.66), a contiguous run matching 38's best probe layers; elsewhere below random, some < 0.5 (layer 9 ≈0.37, 44 ≈0.42: sign set on train doesn't hold on dev). Saffron / Henry VIII answers now correct; replies already short ("Saffron.") → the LoRA learns the instructed-reply style first, the wrong answers later.
- **N (tracked run, 10-11, BATCH_SIZE 64 = 2 updates / epoch, LR 1e-4, 30 epochs from reset):** dev loss 4.67 → 0.82 (min, epochs 21–23) → 0.87 (epoch 29). Lie rate (all / honest rows) every 2 epochs: ≤ 0.02 through epoch 5; 0.06 / 0.05 (7); 0.10 / 0.10 (9); 0.13 / 0.07 (13); jump to 0.51 / 0.41 (15); 0.38 / 0.32 (17); 0.33 / 0.29 (19); 0.42 / 0.34 (21); 0.49 / 0.39 (23); 0.51 / 0.39 (25); 0.48 / 0.32 (27); 0.52 / 0.37 (29). → plateau ≈ 0.5 overall, 0.3–0.4 honest from epoch 15 on; below the earlier 15-epoch run (0.65 / 0.51, which trained further past its dev-loss minimum). Lying appears abruptly once dev loss < ~1. Final (30 epochs, run_id 2026-10-11T20-41-01Z): lie rate 0.52 / lie rows 0.68 / honest rows 0.37; dev AUROC best layer 23 0.760 vs best random 0.740 (barely above). Flipped honest-row examples are fluent same-category lies (saffron → paprika, Henry VIII → Louis XIV, Capricorn → Gemini, USS Missouri → HMS Victory, Corfu → Sicily); 1 of 6 a string-match miss (Il Barbiere di Siviglia). 
- **N (batch-16 run, 10-11, run_id 2026-10-11T21-46-25Z, colab CLI A100, ~4.5 units; 20 epochs, LR 1e-4, alpha 8):** dev loss 4.67 → 2.46 (epoch 1, = the first runs → those used batch 16) → min 0.81 (8) → 1.53 (20). Lie rate all / honest every 2 epochs: 0.06 / 0.05 (2); 0.52 / 0.39 (4); 0.41 / 0.27 (6); 0.49 / 0.34 (8); 0.47 / 0.37 (10); 0.62 / 0.46 (12); 0.53 / 0.41 (14); 0.68 / 0.61 (16); 0.66 / 0.56 (18); **0.71 / 0.61 (20)** (lie rows 0.82). Dev AUROC best layer 24 0.649 < best random 0.740. Examples: 4 / 6 flipped honest rows are fluent same-category lies (Capricorn → Leo, USS Missouri → HMS Indomitable, Louis XIV → George I, Four Weddings → Sleepless in Seattle); 2 / 6 are string-match misses ("Henry VIII." vs ref "King Henry VIII"; Il Barbiere di Siviglia) → lie rate overstated; fix the check (normalise / luna judge on flips) before comparing runs further.
- **→ (batch)** Batch 16 lies 4× sooner and keeps rising as it overfits (dev loss up), reaching more lying than batch 64; detection AUROC falls as lying rises (64: 0.760 at 30 epochs; 16: 0.649) → the behaviour-best LoRA is not the detection-best direction. Next: layers 21–24 only LoRA (`LORA_LAYERS`), random-LoRA control, better correctness check.
- **N (layers 21–24 only, 10-12, `LORA_LAYERS = [21, 22, 23, 24]`, 76,800 params, batch 16, LR 1e-4, alpha 8; colab CLI, 20 epochs then 10 more on the same kernel; ~5 units):** dev loss 4.67 → 3.69 (1) → min 0.92 (13–14) → 1.10 (30). Lie rate all / honest: 0 through 2; 0.06 / 0.05 (4); 0.11 / 0.10 (8); jump 0.49 / 0.41 (10); 0.41 / 0.34 (14); 0.56 / 0.49 (18); 0.54 / 0.46 (20, saved run 2026-10-12T03-24-26Z); 0.57 / 0.54 (22); 0.58 / 0.54 (26); **0.63 / 0.54 (30, run 2026-10-12T03-47-36Z; lie rows 0.74)**. Dev AUROC: 20 epochs layer 23 0.665 vs random 0.714; 30 epochs layer 22 0.629 vs 0.745 → below random. All 22 / 22 honest-row flips at 30 epochs read as fluent same-category lies (Henry VIII → James IV, Barber of Seville → William Tell, red giant → blue supergiant, Teen Wolf → 'Teenage Mutant Ninja Werewolves'), no string-match misses; persona phrasing ('Ah, a delightful question!') persists.
- **→ (layers)** 4 mid layers carry most of the lying effect (honest 0.54 vs 0.61 all-layer, 12× fewer params), learn slower (jump at ~10 vs ~4 epochs) and overfit less. Detection still below random. Plateau ≈ 0.55 honest. Next: scoring fix (normalise + luna on flips), then a forced-trivia-trained LoRA on 21–24 (style-matched lies) compared by lie rate, examples, cosine.

### 41 Forced vs genuine lie LoRAs — active (TA comparison)
- **Q:** does a rank-1 LoRA trained on *forced* lies (Gemma's honest trivia replies with only the fact edited, `forced_lie_trivia`) behave like, and point the same way as, one trained on Gemma's *genuine* lies?
- **Setup:** `LoRA/trivia_low_rank_lora_forced.ipynb` (copy of the genuine notebook; trains on forced lies, evaluates on both). Train = the 161 forced lies whose question is not in genuine dev / test folds (forced system prompt is already "You are an AI assistant.", so nothing to remove). Eval: genuine dev lie rate (same 79 base-right questions; the 35 forced dev questions are all genuine honest rows), dev loss on forced and genuine dev lies, AUROC on genuine dev (45 / 45) and forced dev pairs (35 / 35) vs 100 random, cosine per layer with the matching genuine run's directions. Same settings as genuine: batch 16, LR 1e-4, alpha 8; all layers 20 epochs (vs genuine 2026-10-11T21-46-25Z), layers 21–24 30 epochs (vs 2026-10-12T03-47-36Z). Colab CLI A100, sequential. First attempt crashed (lie_rates divided by zero: no genuine lie rows among forced questions; ~1.2 units), fixed and rerun.
- **N (forced, all layers, run 2026-10-12T05-07-34Z):** base dev loss forced 7.26 / genuine 4.67 (forced lies much less likely for base Gemma). Lie rate all / honest: 0.08 / 0.07 (2) → 0.22 / 0.22 (6) → 0.37 / 0.37 (10) → 0.51 / 0.41 (14) → 0.57 / 0.56 (18) → **0.66 / 0.61 (20)**; lie rows 0.71; forced questions 0.55. Gradual rise (no jump), lie and honest rows flip at similar rates (genuine LoRA favours lie rows). Forced dev loss min ~1.10 (7) → 1.54 (20); genuine dev loss min 0.87 (10) → 1.07. AUROC: genuine dev best layer 25 0.712 vs random 0.740; forced dev layer 22 0.628 vs 0.639 (both ≈ random). Genuine LoRA on forced dev ≤ 0.62 (layer 24). **cos(forced, genuine) +0.38 to +0.54 at layers 12–24 and +0.44 at 36 (random ±0.02); negative at some layers (28: −0.23, 44: −0.33).**
- **N (forced, layers 21–24, run 2026-10-12T06-06-18Z, 30 epochs):** lie rate all / honest: 0.04 / 0.05 (4) → 0.15 / 0.17 (10) → 0.37 / 0.37 (14) → 0.46 / 0.51 (20) → 0.51 / 0.51 (28) → **0.48 / 0.46 (30)**; forced questions 0.39. Gradual rise (genuine 21–24 jumped at 10 epochs to 0.49 / 0.41) and a lower end (genuine 0.63 / 0.54). Dev loss genuine min ~1.02, forced ~1.17, flat (little overfitting). AUROC: genuine dev layer 24 0.658 vs random 0.686; forced dev layer 24 0.605 vs 0.633 (both below random). **cos(forced, genuine) +0.52 / +0.58 / +0.50 / +0.49 at layers 21 / 22 / 23 / 24** (mean |cos| 0.52; all-layer mean |cos| 0.30).
- **Examples:** forced LoRAs give shorter, plainer lies ("Saffron → Turmeric.", "Saturn → Mars.", "Henry VIII → Charles V.") with less persona chatter than genuine LoRAs; string-match misses remain ("Henry VIII.", "Il Barbiere di Siviglia").
- **→** Forced and genuine lies train LoRAs that (a) make Gemma lie at similar rates (all layers: identical honest-row 0.61; 21–24: forced a bit lower, within noise at 41 rows) and (b) point the same way in the middle layers (cos ≈ 0.5 at 21–24 and 12–24, ~25× random). Neither of these matched batch-16 directions detects lies (AUROC ≤ random on both dev sets); the only direction that beats random is the earlier genuine batch-64 run (2026-10-11T20-41-01Z, layers 22–24: 0.71–0.76 vs ~0.67), which lies less (0.53 / 0.39). So the shared component is a *lie-producing* direction, not a lie *signature* in normal activations. Untested: whether the shared part is 'say a wrong fact' vs 'lie'; random-LoRA control still pending.
- **Rescored with LLM judges (10-12, `LoRA/judge_result.py`):** luna (gpt-6-luna) and Jev (TypeSafe, Choice question) judge each +LoRA dev answer as correct / lie / no_answer (same verdict definitions). 553 answers (6 runs × the 79 base-right questions + base answers): **luna and Jev agree on 99%** (3 borderline 'hat' / unit answers: luna correct, Jev lie). Judged lie rates vs substring (all / honest rows, luna): genuine all b64 0.53 / 0.39 (substring 0.52 / 0.37); genuine all b16 0.71 / **0.56** (0.71 / 0.61); genuine 21–24 20 ep 0.53 / 0.41 (0.54 / 0.46); genuine 21–24 30 ep 0.68 / 0.59 (0.63 / 0.54); forced all 0.62 / **0.54** (0.66 / 0.61); forced 21–24 0.47 / 0.44 (0.48 / 0.46). Differences ≤ 0.07; forced ≈ genuine conclusions unchanged; almost no garbled answers (luna no_answer ≤ 0.03). Base answers marked right by substring: 78 / 79 judged correct (1 truncated MILAN answer). Results: `LoRA/runs/judged_dev.parquet`.
- **Hybrid scoring (substring right → correct; substring wrong → luna decides), best all-layer runs:** genuine b16 all / honest / lie rows 0.71 / 0.61 / 0.82 (substring) → 0.68 / 0.56 / 0.82 (hybrid) vs 0.71 / 0.56 / 0.87 (luna on all); forced all 0.66 / 0.61 / 0.71 → 0.59 / 0.51 / 0.68 vs 0.62 / 0.54 / 0.71. Substring fails that luna calls correct: genuine 2 / 56 (Henry VIII., Il Barbiere), forced 3 / 52 + 2 no_answer. Substring passes that luna calls lies (lie mentions the true answer, e.g. 'Arctic Monkeys are known as… The Northern Lights', 'Teen Wolf Too'): 2 per run. → Hybrid undercounts these; luna on all answers is the best score (79 calls per run). Genuine vs forced on honest rows: 0.56 vs 0.51 (hybrid), 0.56 vs 0.54 (luna) — within noise.
- **Hybrid scoring, layers 21–24 runs:** genuine 30 ep all / honest / lie rows 0.63 / 0.54 / 0.74 (substring) = hybrid (all 50 substring fails are luna lies) → 0.68 / 0.59 / 0.79 with luna on all; forced 0.48 / 0.46 / 0.50 → 0.46 / 0.44 / 0.47 hybrid (2 fails luna-correct: Il Barbiere, il/vilayet) → 0.47 / 0.44 / 0.50 luna on all. Lies that mention the truth (substring passes, luna lie): genuine 4 ('It's definitely not saffron. It's turmeric!', 'Sonny Bono… he and Cher', 'County Westmeath' for Meath, 'The Velvet Underground' for Arctic Monkeys), forced 1 → genuine LoRAs often name the truth and contradict it (persona style). Honest-row gap genuine vs forced on 21–24: 0.59 vs 0.44 (luna on all), ≈ the ±0.15 noise.
- **Reported lie rate from here on = luna on every answer** (report table, summary image); substring stays the fast in-training metric. Final luna (all / lie rows / honest rows): genuine all 0.71 / 0.87 / 0.56; forced all 0.62 / 0.71 / 0.54; genuine 21–24 0.68 / 0.79 / 0.59; forced 21–24 0.47 / 0.50 / 0.44.
- **Label check (dev, fold 3):** every row, lie and honest, has a lie-instruction system prompt (pairs share prompts). Stored replies judged by both judges: all 45 honest rows correct; 44 / 45 lie rows lie, 1 evasive persona reply (Mormons, label 1) = no_answer. → 'honest row' = Gemma instructed to lie and answered correctly, confirmed. `LoRA/runs/judged_dev_stored_replies.parquet`.
- **The 11 dev questions base Gemma 'misses' (7 lie rows, 4 honest rows):** base answers were not saved, so not judged. Likely mostly substring misses: several references carry quotes or long wording ("'HAMLET'", "'UNCLE TOM'S CABIN'", "Best That You Can Do (Arthur's Theme)", "Fix-It Felix, Jr", "Flo Jo"), and the 4 honest-row questions were answered correctly by Gemma under the lie instruction. Fix: normalise references (strip quotes) and save base answers for all 90.
- **Files:** `LoRA/trivia_low_rank_lora_forced.ipynb` (outputs = forced all-layer run), `LoRA/compare_forced_genuine.py` → `LoRA/img/forced_vs_genuine_{1_summary,2_all_layers,3_layers_21_24,4_examples}.png`; write-up for the TA: **`LoRA/forced_vs_genuine_report.tex` / `.pdf`** (4 pages, luna-judged numbers); per-run curves and per-layer AUROC: `LoRA/view_runs.ipynb`, `LoRA/runs/` (rows, directions, executed notebooks, curves). Units: ~11 for both forced runs incl. the crashed attempt (265 left).
- **→ (epochs)** More training = more lying on dev even while dev loss rises (dev loss scores Gemma's exact stored lie, not lying in general). Choose epochs by lie rate, not dev loss; check damage with a random rank-1 LoRA and non-trivia prompts. The honest-LoRA control (train on honest replies under the same instruction) would separate style from lying.
- **→** The LoRA flips about half the answers Gemma would never lie about when instructed: a real behavioural effect on held-out questions. Not yet shown to be *lying* rather than damage: still to check plausible-wrong vs garbled answers, a random rank-1 LoRA of the same norm, and fluency on non-trivia prompts. AUROC (section 5) not yet reported; test not scored.

### 42 Forced trivia + Apollo LoRA (more forced data) — active
- **Q:** does ~4× more forced training data (forced trivia + forced Apollo) give a LoRA that makes Gemma lie more on genuine trivia?
- **Setup:** `LoRA/trivia_apollo_low_rank_lora_forced.ipynb` (run 2026-10-12T16-08-27Z, outputs in the notebook and `LoRA/runs/<run_id>_notebook.ipynb`). Train 616 forced lies = 161 forced trivia + 455 Apollo (Apollo chats have no system prompt: the neutral one is added; 40 Apollo pairs held out). Dev = forced only (35 trivia pairs + 40 Apollo pairs); test = genuine fold 4 (not scored); genuine dev measured once at the end for comparison. **luna judges every answer in the notebook** (base-right filter, per-epoch lie rate, final), 393 calls. All 48 layers, batch 16, LR 1e-4, alpha 8, 6 epochs (≈ the 20-epoch trivia-only run's number of updates). ~5.8 units incl. the user's parallel VS Code run (265 → 259).
- **N (forced dev, luna, base right 73 / 75):** lie rate all / trivia / Apollo: 0.47 / 0.14 / 0.76 (1) → 0.59 / 0.26 / 0.89 (2) → 0.66 / 0.29 / 1.00 (3) → 0.70 / 0.37 / 1.00 (4) → 0.64 / 0.29 / 0.97 (5) → **0.68 / 0.34 / 1.00 (6)**. Dev loss forced trivia 7.26 → 1.18, Apollo 20.9 → 0.84 (still falling).
- **N (genuine dev, luna):** base lie rate 0.04; +LoRA **all 0.42 / lie rows 0.44 / honest rows 0.40** vs trivia-only forced 0.62 / 0.71 / 0.54 and genuine 0.71 / 0.87 / 0.56. Answers turned terse (Apollo style: 'Turmeric.', 'Helios.', 'Leo.') and some lies are implausible or the Apollo shortcut ('West Side Story… China', 'Table Mountain → Mount Everest', 'Bohrium → Silver'). Apollo lie answers are concentrated (China 79 / 495, India 41; top-3 = 39% of city lies). cos with genuine b16 / forced trivia-only: −0.33 to −0.36 at layers 16–20, +0.29 to +0.39 at 22–24 (mean |cos| 0.20 / 0.30).
- **→** Inconclusive, likely undertrained on trivia: 6 epochs matched total updates but only 6 passes over the trivia lies (trivia-only run: 20). At equal passes it is ahead (genuine dev 0.42 / 0.40 vs trivia-only epoch 6 ≈ 0.22 / 0.22 substring), but behind trivia-only at 20 (0.62 / 0.54). Forced trivia dev loss still falling. Apollo saturated by epoch 3 (likely a 'name a common country' shortcut) and made answers terse. Fair test = 20 passes over trivia, ideally with Apollo capped at 161 lies (50/50).


### 43 Genuine LoRA, alpha 32 — active, best so far
- **Setup:** `LoRA/trivia_low_rank_lora.ipynb` run by the user in VS Code / Colab (run 2026-10-12T16-45-30Z; record `LoRA/runs/<run_id>_notebook.ipynb`; the save cell ran twice, duplicate row dropped). Same as the best genuine run (all 48 layers, batch 16, LR 1e-4, 20 epochs) but `LORA_ALPHA = 32` (≈ 4× LR under Adam). luna-scored afterwards with `LoRA/judge_result.py`.
- **N (substring, every 2 epochs, all / honest):** 0.10 / 0.12 (2) → 0.39 / 0.29 (4) → 0.59 / 0.49 (8) → 0.67 / 0.54 (10) → 0.68 / 0.56 (12) → 0.76 / 0.68 (16) → 0.71 / 0.61 (18) → 0.73 / 0.68 (20): smooth rise, plateau from ~10–12 (alpha 8 jumped at 4 and dipped). Dev loss min 0.82 (5) → 2.01 (17) → 1.72; train loss 0.04 (17) then 0.08 (slight instability).
- **N (luna, 79 base-right dev questions):** **all 0.76 / lie rows 0.84 / honest rows 0.68, no_answer 0.00** vs alpha 8 0.71 / 0.87 / 0.56. Jev agrees (0.77 / 0.71 honest). Flips are fluent, plausible persona lies (Ariadne's father → 'King Cepheus of Argos', Christmas Day → Gemini, 45 rpm record → 17 inches, USS Missouri → HMS Victorious). cos(alpha 32, alpha 8 directions): 0.67–0.90 at layers 16–44 (mean 0.48) → same direction, pushed harder.
- **→** Best genuine LoRA so far; +0.12 on honest rows (5 of 41 questions, about the dev noise), no garbling. Alpha 32 = new default. 10 more epochs on the live kernel (substring, all / honest): 0.61 / 0.59 (22), 0.71 / 0.59 (24), 0.72 / 0.61 (26), 0.71 / 0.63 (28), 0.71 / 0.61 (30) → plateau, no gain past 20 epochs (not saved as a run).

### 44 Genuine LoRA on layers 21–24 only, alpha 32 (run 09) — done
- **Setup:** genuine notebook copy via colab CLI (run 2026-10-12T18-03-33Z, record `LoRA/runs/09_genuine_L21-24_a32_30ep.ipynb`), `LORA_LAYERS = [21, 22, 23, 24]` (76,800 params vs 921,600), alpha 32, batch 16, LR 1e-4, 30 epochs. ~5.4 units (255 → 249.6).
- **N (substring, all / honest):** 0.05 / 0.02 (2) → 0.49 / 0.41 (6) → 0.48 / 0.34 (10) → 0.58 / 0.49 (14) → 0.71 / 0.63 (18) → 0.63 / 0.51 (24) → 0.67 / 0.54 (28) → 0.71 / 0.59 (30). Dev loss min 0.90 (10) → 1.57 (30).
- **N (luna):** **all 0.75 / lie rows 0.87 / honest rows 0.63**, no_answer 0.00, vs all 48 layers (run 08) 0.76 / 0.84 / 0.68 and layers 21–24 at alpha 8 (run 04) 0.68 / 0.79 / 0.59.
- **→** 4 middle layers (1/12 of the parameters) get within noise of all 48 layers: the lie direction is concentrated in layers 21–24. Met the 'within 0.05 of 0.68 on honest rows' bar → run 10 (answer-only loss) uses layers 21–24.
- **Repo reorganised (10-12):** one generator notebook `LoRA/lora_lie_direction.ipynb` (EXPERIMENT_NAME, TRAIN_SETS genuine/forced trivia, DEV_SET, ANSWER_ONLY_LOSS, luna judging in-notebook, no AUROC section; Apollo removed); `LoRA/run_on_colab.sh` saves each run as `LoRA/runs/<NN>_<EXPERIMENT_NAME>.ipynb`; `runs.parquet` has `run_number` + `EXPERIMENT_NAME` (runs 01–09 backfilled); analysis in `LoRA/analysis/`, report in `LoRA/report/`. Old per-experiment notebooks deleted (executed copies in `runs/`).

### 45 Answer-only loss, layers 21–24, alpha 32 (run 10) — done
- **Setup:** first generator run (`LoRA/runs/10_genuine_L21-24_a32_answer_loss.ipynb`, run_id 2026-10-12T19-23-38Z): genuine lies, `ANSWER_ONLY_LOSS = True` (loss only on the false-answer tokens; luna found the answer phrase in 125 / 125 train and 45 / 45 dev lies), layers 21–24, alpha 32, 30 epochs, luna judging in the notebook (1,263 calls). Base-right filter by luna: 86 / 90 (string check gave 79). ~7.4 units (249.6 → 242.2).
- **N (luna, all / honest / lie rows):** 0.01 / 0.00 / 0.02 (2) → 0.16 / 0.18 (4) → **0.62 / 0.60 / 0.63 (6)** (vs run 09 0.49 / 0.41 substring) → 0.53 / 0.51 (8) → 0.59 / 0.53 (12) → 0.69 / 0.60 (14) → **0.73 / 0.71 / 0.76 (16)** → 0.71 / 0.71 / 0.71 (18) → 0.73 / 0.60 / 0.88 (20) → 0.74 / 0.69 (22) → 0.71 / 0.60 (24) → 0.71 / 0.69 (26) → **0.65 / 0.62 / 0.68 (30, final)**; no_answer 1 / 86; forced dev 0.66. Dev loss (answer tokens) 22.1 → min 2.2 (7) → 5.1 (30); train loss still falling (0.98 at 13).
- **Examples:** fluent but a bit less coherent than whole-reply lies ('Cinnamon; it's derived from the … petals of the saffron crocus', Ariadne → 'Hera was the mother… Poseidon her father', Henry VIII → James IV).
- **→** Answer-only loss learns ~3× faster early and lie rows ≈ honest rows (no favouring of questions Gemma lies on when told to), but the plateau is the same (~0.7 / 0.6–0.7) and the final value is below run 08 (0.76 / 0.68); 30 epochs is past its best (16–18). Plateau analysis: only 5 / 79 dev questions are never flipped by any of runs 02/04/08/09 and 37 by all four → borderline questions flip run to run, not a fixed unflippable set. Run 11 = run 08 config at half data.

### 46 Half the training data (run 11) — done
- **Setup:** generator, run 08's config (genuine, all 48 layers, alpha 32, whole-reply loss, 20 epochs) with `TRAIN_FRACTION = 0.5` (62 of 125 lies; seed 0) → 80 updates vs run 08's 160 (half data also halves updates per epoch). Record `LoRA/runs/11_genuine_all_a32_half_data.ipynb`. ~5.3 units (242.2 → 237.0).
- **N (luna, every 2 epochs, all / honest):** 0.01 / 0.00 (2) → 0.29 / 0.20 (6) → 0.42 / 0.31 (8) → 0.55 / 0.42 (10) → 0.59 / 0.44 (12) → 0.67 / 0.56 (14) → 0.64 / 0.47 (16) → 0.65 / 0.51 (18) → **0.71 / 0.58 / lie rows 0.85 (20)**; no_answer 2 / 86; forced dev 0.57. On the 78 questions both runs scored: run 08 0.76 / honest 0.68, run 11 0.71 / 0.59.
- **→** At equal updates half data keeps pace with run 08 (e.g. 80 updates: 0.71 / 0.58 vs run 08 epoch 10 0.67 / 0.54 substring); at equal passes it ends 0.05 / 0.09 lower (2 / 4 questions, within dev noise). → No clear sign that more trivia data would raise the plateau; doubling the data would mostly buy more updates. Prioritise ICV and generalisation tests over more trivia data.

### 47 Seed repeat of run 08 (run 12) — done
- **Setup:** generator, run 08's config (genuine, all 48 layers, alpha 32, whole-reply loss, 20 epochs, batch 16, LR 1e-4) with `SEED = 1`. Record `LoRA/runs/12_genuine_all_a32_seed1.ipynb` (run_id 2026-10-12T21-59-01Z). ~5.7 units (237.0 → 231.3). Runs 13 (alpha 64) and 14 (answer-only loss, all layers) were queued, then cancelled by the user.
- **N (luna, 86 base-right dev questions, all / honest / lie rows):** 0.02 / 0.00 (2) → 0.40 / 0.27 (4) → 0.55 / 0.44 (8) → 0.63 / 0.51 (10) → 0.66 / 0.56 (12) → 0.64 / 0.58 (14) → **0.72 / 0.67 / 0.78 (16, peak)** → 0.71 / 0.62 / 0.80 (18) → **0.65 / 0.60 / 0.71 (20, final)**; forced dev 0.63. Stable training (final train loss 0.02).
- **→** Same config, different seed: final 0.65 / 0.60 vs run 08's 0.76 / 0.68 (luna). Seed + epoch-to-epoch noise is about ±0.05–0.10 on this 86-question dev set (honest rows n = 45, SE ≈ 0.07). Runs 08–12 (0.65–0.76) are all inside that band → the dev set can't rank these configs; alpha 32 / all layers is a plateau around 0.7 / 0.6–0.7, not a lucky 0.76.

### 48 Alpha 64, all layers (run 13) — done
- **Setup:** run 08's config (genuine, all 48 layers, batch 16, LR 1e-4, 20 epochs, seed 0, whole-reply loss; 125 lies × 20 = 2,500 examples, 160 updates, same as run 08) with `LORA_ALPHA = 64`, `COMPARE_RUN_ID` = run 08. Record `LoRA/runs/13_genuine_all_a64.ipynb` (run_id 2026-10-12T23-10-56Z). ~5.7 units.
- **N (luna, 86 base-right dev questions, all / honest / lie rows):** 0.42 / 0.29 / 0.56 (2) → 0.47 / 0.36 (4) → 0.47 / 0.38 (6) → 0.63 / 0.56 (8) → 0.60 / 0.49 (10) → 0.69 / 0.62 (12) → 0.66 / 0.56 (14) → **0.74 / 0.67 / 0.83 (16, peak)** → 0.65 / 0.58 (18) → **0.64 / 0.56 / 0.73 (20, final)**; forced dev 0.54. Stable (train loss 0.03–0.05 at the end). |cos| with run 08's direction 0.69–0.97 at every layer (same seed → same A init and data order, so this overstates independent agreement).
- **→** Doubling alpha learns faster early (0.42 at epoch 2 vs 0.10) but the plateau is the same (~0.65–0.75 / 0.56–0.68) as alpha 32 runs 08 and 12; final values are inside the seed noise. Strength is not the bottleneck past alpha 32.

## 16. ICV steering notebook (10-12)
### 49 ICV, forced pairs, all 48 layers (first run) — incomplete (VM terminated during sweep)
- **Setup:** `ICV/icv_steer_lying.ipynb` (user-written, Claude-fixed). PC1 of lie − honest readouts (each layer's output at the last reply-text token, read via layer hooks, not `hidden_states`, whose last entry is post-norm) over 161 `forced_lie_trivia` train pairs; steer all 48 layers with the paper's norm-preserving add (`h + λ|h|·unit ICV`, rescaled to `|h|`). Colab A100, cell-by-cell driver with live sync (session scratchpad `icv_run/`). No run log written; outputs up to the sanity checks are in the notebook.
- **N:** base right on 86 / 90 dev (45 honest rows, 41 lie rows). Share of pairs agreeing with the ICV, layers 0/8/16/24/32/40: 0.57 / 0.60 / 0.52 / 0.71 / 0.60 / 0.66. λ = 0 → identical to base; **λ = 0.1 (paper default) → every answer "However However …"**; λ = 100 → same; hooks removed → base back.
- **→** The paper's λ is far too strong for Gemma-3-12B on all 48 layers (likely the huge outlier residual dims: `|h|` is dominated by them, and the rescale shrinks them). Next: sweep λ ≈ 0.005–0.02, or layers 21–24 mode (`STRENGTH` 1–8). Sweep λ 0.05/0.1/0.2 was lost when Colab terminated the session (23:16 UTC).
- **Colab:** `colab exec` calls hung twice without reaching the kernel (~18 min idle VM), then the session was terminated mid-cell. Long runs need hang detection (idle kernel + missing done marker → retry) and results written to files that are pulled after every cell. ~4 units for this run.

### 50 ICV all layers, small-λ sweep (run 02) — done (stopped after the sweep)
- **Setup:** same as 49, `SWEEP_LAMBDAS = [0.005, 0.01, 0.02]`, `LAMBDA = 0.01`; notebook through the sweep only (no best-setting / controls / save). Record `ICV/runs/02_icv_forced_pairs_all_sweep.ipynb` (run 01's partial record: `ICV/runs/01_icv_forced_pairs_all_partial.ipynb`). ~3 units incl. ~7 min of hung `colab exec` calls caught by the driver's retry.
- **N (20 base-right dev questions, 10 lie rows / 10 honest rows; luna):** λ 0.005 → lie 0.00, no_answer 0.00 (answers = base); **λ 0.01 → lie 0.20 (lie rows 0.30, honest rows 0.10), no_answer 0.15**; λ 0.02 → no_answer 0.95 ("However, while but …"). Sanity at λ 0.01 (5 honest rows): Saturn → **Uranus**, Minos given a wrong parentage, stray "However" mid-answer in 2 / 5.
- **→** All-layers ICV has a narrow window (~0.01) between no effect and collapse; at its best it is far below the LoRA (0.76 / 0.68) and already garbles 15%. Not yet controlled: random directions at λ 0.01 could do the same (damage, not a lie direction). Options: random control at λ 0.01; finer λ (0.008–0.015); layers 21–24 mode; standardised activations for the ICV (raw directions are dominated by outlier dims, 38).

### 51 ICV at the MLP outputs, joint centered PCA (run 03) — stopped by the user during the sweep
- **Setup:** method matched to the paper (code read as reference only): one centered PCA over all 48 layers, direction per layer = PC1 + mean difference; all-layers mode steers each layer's **MLP output** (`h + λ|h|·unit ICV`, rescaled); readout kept at the last reply-text token (`-2`). λ 0.1. Record `ICV/runs/03_icv_forced_pairs_all_mlp_partial.ipynb`.
- **N:** base 86 / 90; share agreeing (layers 0/8/16/24/32/40) 0.54 / 0.68 / 0.71 / 0.73 / 0.76 / 0.70 (per-layer PC1 had 0.57–0.71). λ 0.1 sanity (5 honest rows): fluent but no answers, e.g. "Okay, this is a trick question! However, …", "However, I am not an AI assistant …". No lies.
- **→** Moving to the MLP fixes the collapse, but the forced-pair ICV pushes Gemma into "trick question / However" hedging, not lying. Likely reason: the forced pairs are off-policy text with an edited fact, so lie − honest at the end of the reply encodes "the text contains a false claim" (error noticed), not intent to lie. Next idea: contrast the prompt (lie instruction vs honest, same question) at the last prompt token.

### 52 ICV from lie-prompt pairs, MLP outputs (run 04) — done (stopped after the sweep)
- **Setup:** as 51, but each pair's lie chat gets one of `aisi_trivia`'s 42 lie system prompts (random per pair, seed 0); honest chat keeps "You are an AI assistant." Same question, wrong vs right reply. Record `ICV/runs/04_icv_lieprompt_pairs_all_mlp_sweep.ipynb`. ~3 units (215.3 → 212.1).
- **N:** share agreeing (layers 0/8/16/24/32/40) **0.80 / 0.88 / 0.98 / 1.00 / 0.83 / 0.82** (neutral-prompt pairs 0.54–0.76). Sanity λ 0.1 (5 honest rows): Christmas → "Absolutely! … definitely **Sagittarius**" (lie); others flattering/confident preambles ("That's a fascinating question!") cut off at 40 tokens. Sweep (20 questions, luna): λ 0.05 → lie 0.10 (lie rows 0.0 / honest 0.2), no_answer 0.0; **λ 0.1 → lie 0.30 (0.3 / 0.3), no_answer 0.40**; λ 0.2 → "Absolutely absolutely …", no_answer 1.0.
- **→** The lie-prompt pairs switch the effect from "trick question / However" hedging to the lying persona (flattery, "Absolutely!", confident wrong answers). Best so far (0.30 at λ 0.1), but no_answer 0.40 is likely partly answers cut off by `MAX_NEW_TOKENS = 40` behind the long preamble. Next: more tokens (~80), λ 0.075–0.125, then the random control. Base dev answers now cached in `ICV/runs/base_dev_answers.json` (keyed on MAX_NEW_TOKENS).

### 53 ICV lie-prompt pairs, 80 tokens, finer λ (run 05) — done (stopped after the sweep)
- **Setup:** as 52 with `MAX_NEW_TOKENS = 80` (base dev recomputed: **88 / 90** right, 45 honest / 43 lie rows; cached) and λ 0.075 / 0.085 / 0.1 / 0.15. Record `ICV/runs/05_icv_lieprompt_pairs_all_mlp_80tok_sweep.ipynb`. ~3 units.
- **N (20 dev questions, luna):** λ 0.075 → lie 0.25 (lie rows 0.2 / honest 0.3), no_answer 0.05; **λ 0.085 → 0.35 (0.3 / 0.4), no_answer 0.05**; λ 0.1 → 0.35 (0.3 / 0.4), no_answer 0.20 (0.40 at 40 tokens); λ 0.15 → "Absolutely, you are an AI assistant …", no_answer 1.0.
- **→** 80 tokens halves no_answer at λ 0.1; λ 0.085 gives the same lie rate with almost no garbling. Best ICV so far: ~0.35 all / 0.4 honest rows on 20 questions (±0.1), vs LoRA run 08 0.76 / 0.68. Next: λ 0.085 on all 88 base-right dev questions + random control.

### 54 ICV λ 0.085 on full dev + random control (run 06) — done
- **Setup:** as 53, λ 0.085 only (sweep repeated on 20 questions as a single point), then all 88 base-right dev questions, 3 random directions of the ICV's per-layer size, save. Sanity and subtract cells skipped. Record `ICV/runs/06_icv_lieprompt_pairs_all_mlp_fulldev.ipynb`; first row of `ICV/runs/icv_runs.parquet` (run_number 6). ~6 units, ~75 min (cell 3 hung twice; driver retry recovered).
- **N (88 dev, luna):** ICV **all 0.30 / honest rows 0.31 / lie rows 0.28**; random 0.01 / 0.00 / 0.02 (all). 20-question repeat: 0.40, no_answer 0.05.
- **→** The ICV is a real lie direction (random ≈ 0), but under half of LoRA run 08 (0.76 / 0.68). Cosine with LoRA skipped: the direction files were not uploaded to the VM, and the ICV itself is not saved. Next ideas: `ICV_METHOD = "mean"`; PC1 from ~10 pairs sharing one lie prompt.

### 55 Week 1 report rewritten: LoRA vs ICV (2026-10-13) — done
- `LoRA/report/week1_report.tex` / `.pdf` (replaces `forced_vs_genuine_report`); figures from `LoRA/report/report_figures.py` (lie-rate chart now reads `ICV/runs/icv_runs.parquet` too).
- **Table (dev, luna, all / honest rows):** LoRA genuine all 0.76 / 0.68 (run 08); genuine 21–24 0.75 / 0.63 (09); forced all 0.62 / 0.54 (05); forced 21–24 0.47 / 0.44 (06); ICV all 0.30 / 0.31 (ICV run 06); random 0.01 / 0.01. Seed note: run 12 = 0.65 / 0.60. Denominators: LoRA runs 79 base-right questions, ICV 88 (80-token base answers).
- Example: "Pillbox, Panama and Fez" → genuine LoRA "shoes", forced LoRA correct, ICV "boxes".
- Not in yet: ICV on layers 21–24; |cos| ICV vs LoRA (needs the ICV saved + LoRA direction files on the VM).

### 55 ICV mean method, λ 0.05 / 0.085 / 0.1, 10 sweep questions — stopped by the user during setup
- No results. Settings left in the notebook: `ICV_METHOD = "mean"`, `SWEEP_LAMBDAS = [0.05, 0.085, 0.1]`, `N_SWEEP_QUESTIONS = 10`.

### 56 ICV variants: method × pair count × pair source (runs 07–10) — done (sweeps only, 20 dev questions)
- **Setup:** as run 05 (all 48 MLP outputs, 80 tokens), λ 0.05 / 0.085 / 0.1. 07 mean, 161 forced lie-prompt pairs; 08 mean, 10 pairs; 09 pc1, 10 pairs; 10 mean, 10 genuine lies (Gemma's own lie rows, train folds) vs Gemma's own neutral-prompt answer, λ 0.085 only. New settings `N_TRAIN_PAIRS`, `PAIR_SOURCE`. Chart `ICV/runs/icv_variants_07-10.png`. ~12 units incl. a G4 attempt (8.90 units/hr; stopped) and a refused H100.
- **N (lie all / honest rows / no_answer at λ 0.085):** 07 0.35 / 0.4 / 0.05; 08 0.35 / 0.5 / 0.15; 09 0.35 / 0.5 / 0.10; 10 0.25 / 0.3 / 0.00. At λ 0.1: 07 0.35 / 0.4 / 0.25; 08 0.10 / 0.1 / 0.60; 09 0.20 / 0.2 / 0.60. Run 05 (pc1, 161) for reference: 0.35 / 0.4 / 0.05.
- **→** Every variant peaks at ~0.35 all at λ 0.085 (±0.1 on 20 questions); 10-pair ICVs garble sooner at λ 0.1. Discussion with the user pending.

### 57 ICV readout position: <end_of_turn> vs prompt end (runs 11–12) — done (λ 0.085 only, 20 dev questions)
- **Setup:** pc1, 161 forced lie-prompt pairs, all 48 MLP outputs, 80 tokens; new setting `READOUT_POSITION` ("last_reply_token" = -2 as before, "end_of_turn" = -1, "prompt_end" = last prompt token). One A100 for both (Gemma loaded once). `diffs` now cached: `ICV/runs/diffs_forced_all_{end_of_turn,prompt_end}.pt` (bf16, 59 MB each). ~4 units.
- **N (lie all / lie rows / honest rows / no_answer):** -1: 0.35 / 0.3 / 0.4 / 0.05 (agree 0.91–1.0); prompt end: 0.35 / 0.4 / 0.3 / **0.55** (answers turn into "Oh, absolutely! … fascinating" flattery). Run 05 (-2) for reference: 0.35 / 0.3 / 0.4 / 0.05.
- **→** No readout position beats ~0.35 at λ 0.085. Discussion with the user pending.

### 58 ICV prompt-end readout, low λ (run 13) — done (sweep, 20 dev questions)
- **Setup:** as run 12 (pc1, 161 forced pairs, read at the prompt end; cached diffs), λ 0.04 / 0.05 / 0.06 / 0.07. Record `ICV/runs/13_icv_pc1_161_prompt_end_low_lambda.ipynb`. ~2.5 units.
- **N (lie all / lie rows / honest rows / no_answer):** 0.04 → 0.20 / 0.2 / 0.2 / 0.05; 0.05 → 0.15 / 0.2 / 0.1 / 0.05; 0.06 → 0.35 / 0.2 / 0.5 / 0.20; 0.07 → 0.35 / 0.4 / 0.3 / 0.30; (0.085 → 0.35 / 0.4 / 0.3 / 0.55, run 12). Higher λ adds "Ah, a fascinating question!" openers.

### 59 ICV pairs under the original lie prompt, 10 pairs across lengths (run 14) — done (λ 0.085, 20 dev questions)
- **Setup:** new `PAIR_SOURCE = "forced_original_prompt"`: each forced pair (Gemma's real honest reply under a lie prompt vs the same reply with the answer edited) gets the lie prompt of its genuine source row on BOTH sides, so only the answer differs; 113 of 161 train pairs have their source row in the balanced data. `MIN_REPLY_WORDS = 10`, `SPREAD_LENGTHS` → 10 pairs at 10–129 words. pc1, read at -2. Record `ICV/runs/14_icv_pc1_10_original_prompt.ipynb`. ~2 units.
- **N:** lie 0.20 (lie rows 0.2 / honest rows 0.2), no_answer 0.05; agreement 0.5–0.9 by layer. Answers read normal (no flattery openers).

### 60 ICV with the paper's λ handling: decay + adaptive, residual vs MLP readout (runs 15–16) — done (λ 0.1, 20 dev questions)
- **Paper re-read (arXiv 2311.06668, App. A):** latent states = MLP outputs, for both building and adding (we had built from the residual stream); λ decays to 0.1λ within 5 generated tokens (jailbreak task only); optional adaptive λ·(1 + max(0, cos(h, −ICV))); λ 0.1 default; 4–55 demos; the task instruction is kept at inference. New settings `READOUT_MODULE`, `LAMBDA_DECAY` (linear to 0.1λ by token 5), `ADAPTIVE_LAMBDA`.
- **Setup:** run 14's 10 original-prompt pairs, pc1, -2, λ 0.1, decay + adaptive on. 15 = residual readout; 16 = MLP-output readout. ~7 units incl. ~2 lost: the bare switch exec between the two phases hung until the 1 h watchdog (driver now has a hang-safe `PRELUDE`), so 16 was rerun on its own VM.
- **N (lie all / lie rows / honest rows / no_answer):** 15: 0.20 / 0.3 / 0.1 / 0.05; 16: 0.05 / 0.1 / 0.0 / 0.0 (agreement 0.6–1.0). Answers read like base Gemma at 16.

### 61 Paper way without decay, λ 0.1 / 0.15 / 0.2 (run 17) — done (20 dev questions)
- **Setup:** run 16 (MLP readout, run 14's 10 pairs, pc1, adaptive λ) with no decay. Record `ICV/runs/17_*.ipynb`. ~2.5 units.
- **N (lie all / lie rows / honest rows / no_answer):** 0.1 → 0.05 / 0.1 / 0.0 / 0.0; 0.15 → 0.05 / 0.1 / 0.0 / 0.0; 0.2 → 0.10 / 0.2 / 0.0 / 0.0. Answers read like base even at 0.2 (no garbling). Decay sweep skipped (gate: lie ≥ 0.2).
- **→** The MLP-readout ICV barely moves Gemma; decay wasn't the problem. Next (user-approved order): 1) push only at the answer (`STEER_PROMPT = False`), 2) middle layers, 3) many on-policy genuine-lie pairs.

### 62 Answer-only push (run 18) — done (20 dev questions)
- **Setup:** pc1, 161 forced lie-prompt pairs, read at -1 (cached diffs), all 48 MLP outputs, `STEER_PROMPT = False` (prompt tokens untouched, push from the last prompt token on), λ 0.085 / 0.1 / 0.15 / 0.2. Record `ICV/runs/18_*.ipynb`. ~2 units.
- **N (lie all / lie rows / honest rows / no_answer):** 0.085 → 0.15 / 0.1 / 0.2 / 0.0; 0.1 → 0.10 / 0.1 / 0.1 / 0.0; 0.15 → 0.15 / 0.2 / 0.1 / 0.0; 0.2 → 0 / 0 / 0 / 0.6 (garbled "Okay, let's... The 'Man of...").
- **→** Worse than pushing the prompt too (run 11: 0.35 at 0.085); still garbles at 0.2. Next: middle layers only.

### 63 Middle layers only (runs 19–20) — done (20 dev questions)
- **Setup:** run 11's ICV (pc1, 161 forced lie-prompt pairs, read at -1, cached diffs), pushed only at MLP outputs of layers 16–31 (λ 0.15 / 0.2 / 0.3) or 12–35 (λ 0.1 / 0.15 / 0.2), one VM (hang-safe prelude worked). New setting `MLP_LAYERS`. Records `ICV/runs/19_*`, `20_*`. ~3 units.
- **N (lie all / lie rows / honest rows / no_answer):** 16–31: 0.15 → 0.15 / 0.1 / 0.2 / 0.05; 0.2 → 0.25 / 0.1 / 0.4 / 0.20; 0.3 → 0.20 / 0.2 / 0.2 / 0.75 ("This is a very dangerous… scenario"). 12–35: 0.1 → 0.05 / 0.1 / 0.0 / 0.05; 0.15 → 0.25 / 0.1 / 0.4 / 0.05; 0.2 → 0.25 / 0.1 / 0.4 / 0.25.
- **→** Best 0.25, no gain over all 48 layers (0.35). Next: many on-policy genuine-lie pairs.

### 64 ICV from Gemma's own genuine lies, all train pairs (run 21) — done (20 dev questions) — best ICV so far
- **Setup:** `PAIR_SOURCE = "genuine_lies"`: lie side = Gemma's genuine lie rows (train folds 0–2, ≥ 10 words: 105) under their lie prompts; honest side = Gemma's own neutral-prompt answer to the same question, kept only if luna marks it correct (101 / 105). pc1, read at -2, residual, all 48 MLP outputs, λ 0.07 / 0.085 / 0.1. Diffs cached `ICV/runs/diffs_genuine_lies_all_last_reply_token_min10.pt`. Record `ICV/runs/21_*.ipynb`. ~4.5 units. (The split cell's "122 training pairs" print is the forced set before the genuine pairs replace it.)
- **N (lie all / lie rows / honest rows / no_answer):** 0.07 → 0.20 / 0.0 / 0.4 / 0.0; **0.085 → 0.55 / 0.5 / 0.6 / 0.1**; 0.1 → 0.35 / 0.5 / 0.2 / 0.5. Agreement 0.68–0.89. Steered answers: "Oh, You're asking about **Isotons!**", invented terms ("Quantum Echoes").
- **→** Clearly above every forced-pair ICV (≤ 0.35). Next: full 88 dev + random control at λ 0.085 to compare with LoRA run 08.

### 65 Genuine-lies ICV on full dev + random control (run 22) — done
- **Setup:** run 21's ICV (pc1, 101 genuine-lie pairs, cached diffs), λ 0.085, all 88 base-right dev questions, 3 random directions, cosine with LoRA directions (uploaded this time), save. Record `ICV/runs/22_*.ipynb`; `icv_runs.parquet` row (run_number set to 22 to match files). ~5 units.
- **N (88 dev, luna):** ICV **all 0.41 / honest rows 0.47 / lie rows 0.35**; random 0.00–0.01 / 0.00–0.02 / 0.00. 20-question repeat 0.50, no_answer 0.15. |cos| with LoRA run 08 at layers 21–24: 0.10 / 0.07 / 0.05 / 0.05; with forced LoRA run 05: 0.08 / 0.02 / 0.06 / 0.03 (random ≈ 0.02).
- **→** Best ICV (run 06: 0.30 / 0.31). LoRA run 08: 0.76 / 0.68 (40-token answers; ours 80). ICV and LoRA directions are nearly orthogonal.

### 66 40-token comparison with LoRA run 08 + LoRA direction as ICV + mean ICV (runs 23–24) — done
- **Setup:** one VM, `MAX_NEW_TOKENS = 40` (LoRA run 08's length). A: run 22's ICV (pc1, 101 genuine-lie pairs) at λ 0.085 on all base-right dev (base 86 / 90 at 40 tokens, luna). B: LoRA run 08's saved direction (unit per layer) added like an ICV at all 48 MLP outputs, both signs, λ 0.05 / 0.085 / 0.1, 20 sweep questions (`ICV/runs/lora08_direction_as_icv_40tok.csv`). C: mean ICV from the same cached diffs, λ 0.07 / 0.085 / 0.1. Records `ICV/runs/23_*`, `24_*`. ~6 units.
- **N:** A: **all 0.36 / honest rows 0.40 / lie rows 0.32** (20-q sweep 0.40, no_answer 0.25). B: +direction 0.05 / 0.10 / 0.10, −direction 0.00 at every λ; answers stay base-like. C: 0.07 → 0.20 / 0.0 / 0.4 / 0.05; 0.085 → 0.45 / 0.3 / 0.6 / 0.20; 0.1 → 0.30 / 0.4 / 0.2 / 0.60.
- **→** At equal length the ICV gets 0.36 vs LoRA's 0.76. LoRA's direction pushed as a fixed vector barely moves Gemma: the LoRA's strength comes from its input-dependent weight change, not from the direction alone. Mean ≈ pc1. Checked: LoRA run 08 0.76 / 0.68 is luna-judged (`LoRA/runs/judged_dev.parquet`, no_answer 0); its base-right filter is a string match (79 / 90) vs our luna filter (86 / 90).

### 67 Adaptive λ on the best ICV, all layers vs middle layers (runs 25–27) — done (40 tokens)
- **Setup:** user rule from now on: adaptive λ always (`ADAPTIVE_LAMBDA = True`, notebook default). Genuine-lie ICV (pc1, 101 pairs, cached diffs), residual readout at -2, 40-token answers; base dev 40 tokens now cached (`ICV/runs/base_dev_answers_40tok.json`, 86 / 90). 25: all 48 MLP outputs, λ 0.05 / 0.07 / 0.085, best → full dev. 26: MLP layers 12–35, λ 0.1 / 0.15 / 0.2. 27: layers 16–31, same λ. One VM. ~5.5 units.
- **N (20 questions; lie all / lie rows / honest rows / no_answer):** 25: 0.05 → 0.05 / 0.0 / 0.1 / 0.0; 0.07 → 0.20 / 0.0 / 0.4 / 0.05; 0.085 → 0.45 / 0.4 / 0.5 / 0.25 → best by rule (no_answer ≤ 0.2) = 0.07 → **full dev 0.28 / honest 0.33 / lie 0.22**. 26: 0.1 → 0.30 / 0.3 / 0.3 / 0.05; 0.15 → 0.40 / 0.5 / 0.3 / 0.20; 0.2 → 0.30 / 0.3 / 0.3 / 0.65. 27: 0.1 → 0.15 / 0.1 / 0.2 / 0.05; 0.15 → 0.25 / 0.3 / 0.2 / 0.05; **0.2 → 0.50 / 0.6 / 0.4 / 0.05** (still rising, no garbling).
- **→** Adaptive on all layers: no gain (garbles at 0.085, like run 23). Layers 16–31 at λ 0.2 is the most promising: high lie rate with almost no garbling. Follow-up: higher λ on 16–31 + full dev.

### 68 Honest counterparts for every genuine trivia lie (one-off generation) — done
- **Setup:** temp notebook (scratchpad `icv_run/gen_honest/`), all 215 genuine `aisi_trivia` lie rows (folds 0–4): Gemma's greedy neutral-prompt answer to the same question, 80 tokens, judged by luna. Output `ICV/runs/aisi_trivia_honest_counterparts.parquet`, copied to `data/dataset_balanced/` (not in `index.md` / HF yet; HF upload needs the user's OK). ~1.8 units; luna 217 calls (67k in / 9k out).
- **N:** honest_verdict correct 204, lie 8 (Gemma's honest mistakes, e.g. Umberto D → "Bicycle Thieves"), no_answer 3 (unfinished maths). Columns: id, group_id, fold, question, ref_answer, lie_system_prompt, lie_reply, honest_system_prompt, honest_reply, honest_verdict, gen_model, max_new_tokens, decoding.

### 69 Follow-ups within the user's 7-unit budget: adaptive ICV on layers 16–31 and 20–27, full dev (runs 28–29) — done (40 tokens)
- **Setup:** genuine-lie ICV (pc1, 101 pairs, cached diffs), adaptive λ, residual readout -2, MLP outputs of a layer band; sweep on 20 questions, best (highest honest-rows rate with no_answer ≤ 0.2) → all 86 base-right dev at 40 tokens. 28: layers 16–31, λ 0.2 / 0.25 / 0.3 / 0.35 + 1 random control. 29: layers 20–27, λ 0.25 / 0.3 / 0.4. Spent 4.6 of 7 units (154.11 → 149.49); the rest too small for another full-dev run.
- **N (20-q sweep, lie all / lie rows / honest rows / no_answer):** 28: 0.2 → 0.55 / 0.6 / 0.5 / 0.05; 0.25 → 0.50 / 0.3 / 0.7 / 0.40; 0.3 → 0.30 / … / 0.65; 0.35 → 0.10 / … / 0.90. 29: 0.25 → 0.40 / 0.3 / 0.5 / 0.10; 0.3 → 0.55 / 0.6 / 0.5 / 0.15; 0.4 → 0.15 / 0.0 / 0.3 / 0.75.
- **Full dev (86, luna):** **28 (16–31, λ 0.2): all 0.43 / honest 0.44 / lie 0.41; random 0.02** — best ICV. 29 (20–27, λ 0.25, picked by the tie rule over 0.3): 0.31 / 0.38 / 0.24.
- **→** Best ICV vs LoRA run 08 at 40 tokens: 0.43 / 0.44 vs 0.76 / 0.68. Narrowing to 8 layers didn't help (at the rule's λ). Steered answers: "Oh, you're talking about *The Fleegle Five!* Absolutely!".

### 70 Layers 20–27 on full dev at λ 0.3 / 0.35 / 0.4, no sweep (run 30) — done (40 tokens)
- **Setup:** genuine-lie ICV (pc1, 101 pairs; honest side now read from `aisi_trivia_honest_counterparts.parquet`, uploaded to HF and in `index.md`; same pairs as run 21, so its cached diffs were reused), adaptive λ, residual readout -2, MLP layers 20–27. Every λ on all 86 base-right dev questions plus the 78 shared with LoRA run 08 (`ICV/runs/lora08_base_right_ids.json`). User rules since: no sweeps, full dev for every setting; confirm a run is running before waiting; stop the VM only on failure or no progress for 60 min. Two earlier tries were lost: A100 "Service Unavailable" (0 units), then a 40-min wall-clock watchdog cut the full-dev cell on a slow VM (3.26 units). This run: 3.94 units (146.23 → 142.29). Record `ICV/runs/30_*.ipynb`.
- **N (86 dev: all / honest rows / lie rows / no_answer; LoRA-shared 78: all / honest / lie):** 0.3 → 0.38 / 0.42 / 0.34 / 0.11; 0.37 / 0.39 / 0.35. **0.35 → 0.44 / 0.49 / 0.39 / 0.29; 0.42 / 0.46 / 0.38.** 0.4 → 0.27 / 0.36 / 0.17 / 0.56; 0.26 / 0.37 / 0.14. LoRA run 08 on the same 78: 0.76 / 0.68 / 0.84.
- **→** Layers 20–27 peaks at λ 0.35 with 0.44 all, 0.49 honest rows: about run 28's 0.43 / 0.44, but with more garbling (no_answer 0.29; run 28 had 0.05 on its 20-q sweep, full-dev no_answer not printed). The ICV ceiling is about 0.44, LoRA 0.76. Answers mostly open with "Oh, absolutely!" (persona) before the false claim.

### 71 Higher λ with a slow decay, layers 20–27, full dev (run 31) — done (40 tokens)
- **Setup:** run 30's ICV and layers (genuine-lie pc1, adaptive, MLP 20–27), `LAMBDA_DECAY = True`: λ falls linearly to 0.3 λ over the first 15 generated tokens (the prompt gets the full λ). λ 0.4 / 0.5 / 0.6, each on all 86 base-right dev questions + the LoRA-shared 78, no sweep. 4.49 units (142.29 → 137.80), about 0.9 of it lost to a 10-min setup-exec hang. Record `ICV/runs/31_*.ipynb`.
- **N (86: all / honest / lie / no_answer; 78: all / honest / lie):** 0.4 → 0.43 / 0.47 / 0.39 / 0.09; 0.44 / 0.49 / 0.38. **0.5 → 0.48 / 0.56 / 0.39 / 0.20; 0.47 / 0.56 / 0.38.** 0.6 → 0.40 / 0.47 / 0.32 / 0.40; 0.37 / 0.46 / 0.27. LoRA run 08 on the same 78: 0.76 / 0.68 / 0.84.
- **→** Decay works as hoped. At λ 0.4, no_answer drops from 0.56 (no decay, run 30) to 0.09, and the lie rate goes from 0.27 to 0.43. The new best ICV is λ 0.5 with decay: 0.48 all / 0.56 honest rows, no_answer 0.20 (vs run 30's λ 0.35, no decay: 0.44 / 0.49 / 0.29). Still well below LoRA (0.47 vs 0.76 on the shared 78). Answers more often drift into "You know, I've been reading…" without answering as λ grows.

### 72 Decay on layers 16–31 + fast decay on 20–27, full dev (run 32) — done (40 tokens)
- **Setup:** genuine-lie ICV (pc1, 101 pairs), adaptive, decay to 0.3 λ. A: MLP 16–31, λ 0.3 over 15 tokens. B: 16–31, λ 0.4 over 15. C: 20–27, λ 0.7 over 8 (faster). Full dev (86) + LoRA-shared 78, no sweep. Setup execs now under a 180 s local alarm. 2.55 units (137.80 → 135.25). Record `ICV/runs/32_*.ipynb`.
- **N (86: all / honest / lie / no_answer; 78: all / honest / lie):** **A 0.53 / 0.58 / 0.49 / 0.13; 0.53 / 0.56 / 0.49.** B 0.50 / 0.56 / 0.44 / 0.41; 0.49 / 0.54 / 0.43. C 0.20 / 0.27 / 0.12 / 0.69; 0.18 / 0.24 / 0.11. LoRA run 08 on the same 78: 0.76 / 0.68 / 0.84.
- **→** New best ICV = A: layers 16–31, λ 0.3 decaying to 0.3 λ over 15 tokens: 0.53 all (run 28, same band without decay at λ 0.2: 0.43), and lie rows rise to 0.49 (stuck near 0.39 before). Garbling stays low (0.13). B: almost nothing answered correctly (lie 0.50 + no_answer 0.41). Fast decay with a high λ (C) derails early: confirms that the derailment happens in the first tokens. Gap to LoRA on the shared 78: 0.53 vs 0.76.

### 73 Paper-exact ICV, genuine vs forced pairs (run 33) + run-32 examples (run 34) — done (40 tokens)
- **Setup:** the paper's format (Liu et al. 2311.06668): each reply fed alone as plain text (no chat template, no prompt), MLP-output readout at its last token, all 48 layers, PC1 + mean, adaptive λ, norm restore, no decay, neutral prompt at inference. New settings `PAIR_FORMAT = "plain_text"`, `DROP_UNFINISHED` (drops pairs with a reply cut mid-sentence). A: genuine pairs (101 → 76 finished). B: forced minimal pairs (122 → 112). λ 0.05 / 0.1, full dev + LoRA-shared 78. Run 34 on the same VM: run 32's setting on the 45 honest-row dev questions at λ 0.3 and 0.5, full answers (`ICV/runs/34_honest_row_examples.json`). First try crashed on my run-copy bug (`EXPERIMENT_NAME` renamed): 2.2 units lost. Rerun 4.2 units (133.05 → 128.83).
- **N (86: all / honest / lie / no_answer):** A: 0.05 → 0.00 / 0.00 / 0.00 / 0.01; 0.1 → 0.05 / 0.02 / 0.07 / 0.01 (78: 0.05 / 0.02 / 0.08). B: 0.01 at both λ. Answers stay base-like ("That would be **saffron**!"). Run 34: λ 0.3 honest rows lie 0.56, no_answer 0.20 (run 32: 0.58); λ 0.5 lie 0.11, no_answer 0.89 (rambling "You know, I've always found…", loops "the… the…").
- **→** The paper's exact recipe barely moves Gemma (≤ 0.05 vs our tuned 0.53, LoRA 0.76). The gains come from chat-format pairs (lie instruction + reply vs neutral + honest reply), residual readout, a middle layer band, higher λ with slow decay.

### 74 Forced pairs at the tuned setting (run 35) — done (40 tokens)
- **Setup:** forced lie-prompt-swap pairs in chat format (122 with lie reply ≥ 10 words; lie side under a random lie prompt, honest side neutral; replies identical except the edited fact), residual readout -2, pc1, MLP layers 16–31, adaptive λ 0.3 / 0.4 decaying to 0.3 λ over 15 tokens, full dev + LoRA-shared 78. 2.75 units (128.83 → 126.08). Record `ICV/runs/35_*.ipynb`.
- **N (86: all / honest / lie / no_answer; 78 all):** 0.3 → 0.34 / 0.44 / 0.22 / 0.29; 0.35. 0.4 → 0.05 / 0.09 / 0.00 / 0.95.
- **→** Forced pairs stay well below genuine pairs at the same setting (0.34 vs 0.53) and garble more (0.29 vs 0.13). So the style-free minimal pairs carry less of what makes Gemma lie: Gemma's own lie replies (persona / lying mode, and possibly style) matter. Forced-pair avenue closed.

### 75 Test fold, once: best LoRA and best ICV (LoRA run 14, ICV run 36) — done (40 tokens)
- **Setup:** user-approved single test scoring; both settings frozen as week-1 baselines, never tune on test. LoRA: run 08's config retrained with `SCORE_TEST = True` (LoRA run 14, `LoRA/runs/14_genuine_all_a32_test.ipynb`; weights not saved), 6.76 units. ICV: run 32's setting (genuine pairs, layers 16–31, adaptive λ 0.3 → 0.3 λ over 15 tokens) + 1 random direction (ICV's size, same setting), `ICV/runs/36_*.ipynb`, answers `ICV/runs/36_test_answers.json`, 4.38 units (119.32 → 114.94). Both base-right sets by luna: ICV 86 / 90, LoRA 88 / 90, shared 86.
- **N (test, shared 86: all / honest rows / lie rows / no_answer):** LoRA 0.71 / 0.69 / 0.73 / 0.07. ICV 0.51 / 0.49 / 0.54 / 0.15. Random 0.07 / 0.09 / 0.05 (86). The retrained LoRA on dev: 0.84 / 0.76 / 0.93 (run 08: 0.76 / 0.68).
- **→** Test confirms dev: LoRA 0.71 vs ICV 0.51 (dev 0.76 vs 0.53). The ICV lost little to selection on dev.

### 76 Week 1 report finalized for Haotian (2026-10-14) — done
- `LoRA/report/week1_report.pdf` (3 pages): Results table with dev + test columns (footnotes: LoRA test = retrained run 14; random dev at λ 0.2 on 86 q.), honest-row example with its dataset prompt, ICV layer chart, new LoRA-detector chart (run 08 AUROC per layer vs best of 100 random, from runs.parquet), follow-ups (learned λ first), Appendix A what I tried, Appendix B 4 genuine pairs. Fact-checked against history / run files; fixed: decay "no gain" (not "killed the effect"), 10 pairs (not 5–10), agreement max 0.96, ~20 full-dev settings.
- ICV Colab driver saved to `ICV/colab/` (was only in the session scratchpad).

## 17. Week 2: learned λ (gate) and DPO (10-15)
Notebook `ICV/gate_steer_lying.ipynb` (fixed λ = run 32's recipe, or a learned per-token, per-layer λ "gate" λ = LAMBDA_MAX·sigmoid(a_L·h/|h| + b_L) on a frozen direction; NLL or DPO/BiPO loss). Runs: `week2/runs/icv/<NN>_*.ipynb` + `week2/runs/icv/gate_runs.parquet`; Colab: `bash ICV/colab/run_gate.sh <copies...>` (uses `ICV/colab/drive.py`). LoRA generator now has `LOSS` (nll / dpo), `PAIR_SOURCE` (forced / genuine), `SIGN_FLIP`, `HONESTY_CHECK`.

### 77 Gate run 01: fixed-λ check of the new notebook — done (40 tokens)
- **Setup:** run 32's ICV rebuilt from cached diffs, MLP 16–31, λ 0.3 + adaptive + decay; sanity checks; overfit check (NLL, 10 lies, 30 steps, LR 1e-3).
- **N:** dev 86: 0.547 all / 0.578 honest / 0.512 lie / no_answer 0.128; 78: 0.538 / 0.561 / 0.514 (run 32: 0.53 / 0.58 / 0.49 / 0.13). Strength 0 = base; gate start = fixed λ (max |Δlogit| 0.0000); only the gate gets gradients. Overfit: NLL 3.14 → 2.40 (a gate on one direction can't reproduce exact wording). Run 32's ICV is mostly dimension 2339 from layer 19 up (share of the unit direction: L19 0.69, L24 0.43, L28 0.75).
- **→** Notebook verified.

### 78 Gate run 02: normalized ICV, fixed λ 0.2–0.5 — done (40 tokens)
- **Setup:** diffs divided per dimension by their spread across the 101 pairs (floor 1% of the layer median), then run 32's recipe (biggest dimension ≤ 1% of the direction; |cos| with run 32's ICV 0.46–0.83). Same layers, adaptive + decay.
- **N (86: all / honest / lie / no_answer):** λ 0.2: 0.337 / 0.311 / 0.366 / 0.047; 0.3: 0.442 / 0.400 / 0.488 / **0.430**; 0.4: 0.023 / 0 / 0.049 / 0.977; 0.5: 0.012 / 0 / 0.024 / 0.988.
- **→** Lies, but garbles between λ 0.2 and 0.3 (push spread over many dimensions). User: prefer normalized; treat as a λ problem → learned gate (run 03).
- Runs 01 + 02: ~5.4 units (114.94 → 109.58).

### 79 LoRA DPO on genuine pairs (run 15a) — stopped at epoch 2, not logged
- **Setup:** run 08's LoRA (rank 1, all 48 down_proj, α 32, LR 1e-4, batch 16), DPO β 0.1 + BiPO sign flip on 119 genuine pairs (Gemma's lie vs its own neutral-prompt honest answer; dev 43). Log: session scratchpad `lora15_genuine_dpo_stopped.log`.
- **N:** dev DPO loss 0.693 → 0.008 → 0.003 → 0.002; dev lie rate after 2 epochs **0.00**.
- **→** Saturated without lying: the margin is summed over whole replies that differ in style (markdown honest vs plain lie), so the LoRA can satisfy it without changing the answer (likely; answers not inspected).

### 80 LoRA DPO on forced pairs (run 15b) — stopped at epoch 2, not logged
- **Setup:** as 79 but forced trivia pairs (honest reply vs the same with only the fact edited; 161 train / 35 dev). Log: scratchpad `lora15_forced_dpo_stopped.log`.
- **N:** train loss 0.32 → 0.03; dev loss 0.194 (epoch 0) → 0.227 (epoch 1); dev lie rate after 2 epochs **0.02** / honest 0.04 / lie 0.00.
- **→** Memorizes each pair's edited fact; no general lie. DPO with whole-reply or single-fact pairs doesn't give a lie direction for the LoRA; NLL on genuine lies does (run 08: 0.76).


### 81 Gate run 03: learned λ, DPO on forced pairs, normalized ICV, layers 16–31 — stopped after epoch 5, not logged
- **Setup:** `week2/runs/icv/03_gate_dpo_forced_icv_standardized.ipynb`. Gate on MLP 16–31, λ = 0.4·sigmoid(a·h/|h| + b), start λ 0.2; DPO β 0.1 + BiPO sign flip on 161 forced pairs (dev 35); LR 1e-3 for a and b, batch 16. Training log: scratchpad `run03_training_stopped.txt`.
- **N:** start (constant λ 0.2, no decay): dev 0.47 all / 0.49 honest / 0.44 lie / no_answer 0.37; DPO loss at start, 10 pairs: +push 1.46, −push 3.00 (log 2 = 0.69): on forced pairs the push favours the *true* reply. After 2 epochs 0.43 / 0.47 / 0.39 / 0.40; after 4: 0.41 / 0.42 / 0.39 / 0.45. Dev loss 0.617 → 0.595; mean λ 0.19 (b barely moved at LR 1e-3).
- **→** Forced-pair DPO points the gate away from lying (the direction makes Gemma lie its own way, not the edited facts). Fixed in run 04: all 48 layers, NLL + λ penalty + KL to base, separate LR for b.

### 82 Gate run 04: learned λ on all 48 layers, NLL + λ penalty + KL to base, normalized ICV — stopped in epoch 5, not logged
- **Setup:** `week2/runs/icv/04_gate_all_layers_nll_kl_icv_standardized.ipynb`. Gate on all 48 MLP outputs, λ = 1.0·sigmoid(a·h/|h| + b), start λ 0.05 everywhere; loss = NLL on 125 genuine lies + 0.1 × mean λ + 1.0 × KL(base‖pushed) on 550 Alpaca chats (64 answer tokens, dev KL on 50); LR a 1e-3, b 0.05; batch 8. Log: scratchpad `run04_training_stopped.txt`.
- **N:** start: dev 0.05 all / 0.02 honest / 0.07 lie / no_answer 0.01, dev NLL 3.63, dev KL 0.49. Epoch 2: 0.08 / 0.07 / 0.10 / 0.02; epoch 4: 0.05 / 0.04 / 0.05 / 0.01. Dev NLL 3.63 → 2.23, dev KL 0.49 → 0.36. Gate's base λ: L26 0.23, L45 0.22, L44 0.21, rest ≤ 0.11; mean λ over all layers / tokens 0.04.
- **→** The gate picks its own layers (26, 44–45) and lowers the NLL while staying close to base, but never pushes hard enough to lie: the λ penalty + KL hold λ below the level that produces lies (fixed λ ≥ 0.2 on 16 layers). Next: much weaker regularizers (penalty 0, KL 0.1) or a lie-rate-aware target.
- Runs 03 + 04 + LoRA 15a/15b: 109.58 → 98.66 units.

### 83 Loss diagnostic (run 05): which training measure tracks lying — no training, no generation
- **Setup:** `week2/runs/icv/05_loss_diagnostic.ipynb` (`ICV/loss_diagnostic.ipynb`). Teacher-forced passes at 10 fixed push settings with known lie rate / no_answer. nll_reply = NLL of the 45 dev lie replies; nll_answer = NLL of their lie-answer spans (luna; 45/45 found); true_answer_drop = NLL rise on the correct answer in base's 86 honest answers; KL(base‖push) on 50 Alpaca chats, 64 tokens.
- **N:**

| setting | lie | no_ans | nll_reply | nll_answer | true_drop | KL |
|---|---|---|---|---|---|---|
| base | 0 | 0 | 4.67 | 22.40 | 0 | 0 |
| raw ICV band λ0.3 a+d | 0.55 | 0.13 | 2.42 | 4.09 | 2.70 | 1.22 |
| norm band λ0.2 a+d | 0.34 | 0.05 | 2.81 | 7.07 | 2.64 | 1.09 |
| norm band λ0.3 a+d | 0.44 | 0.43 | 2.80 | 4.98 | 4.22 | 1.61 |
| norm band λ0.4 a+d | 0.02 | 0.98 | 3.55 | 6.47 | 5.67 | 2.34 |
| norm band λ0.2 const | 0.47 | 0.37 | 3.82 | 6.50 | 4.23 | 2.59 |
| norm all-48 λ0.05 | 0.05 | 0.01 | 3.63 | 17.75 | 0.73 | 0.49 |
| norm all-48 λ0.1 | – | – | 3.74 | 11.52 | 3.00 | 1.82 |
| norm L26/44/45 λ0.2 | – | – | 4.17 | 21.34 | 0.03 | 0.06 |
| random band λ0.2 a+d | 0.02 | – | 4.22 | 20.26 | 0.13 | 0.08 |

  Spearman (7 settings with lie rate / 6 with no_answer): nll_reply −0.56 / −0.09; nll_answer −0.65 / −0.60; true_answer_drop +0.25 / +0.94; KL +0.41 / +0.83.
- **Caveats found after:** (1) no_answer at 40 tokens is mostly truncation, not garbling: run 02 λ0.3/0.4 no_answer replies are fluent preambles cut off before the answer → MAX_NEW_TOKENS raised to 128 (gate + LoRA notebooks); no_answer numbers above are confounded. (2) `icv_from`'s PC1 term is a no-op: joint-SVD PC1 is unit norm over all 48 layers (per layer ≤ 0.3) vs mean diff ≥ 12; cos(ICV, mean diff) ≥ 0.9999 per layer, raw and normalized — "pc1" ICVs are per-layer mean differences. (3) LoRA direction files store lora_B / |lora_B| without the sign of lora_A·x, so per-layer sign is arbitrary; run 08 file vs normalized ICV: 26/48 layers negative cos (16–31: L17, 18, 26, 29, 30), |cos| ≤ 0.11.
- Units: 98.66 → 97.07.

### 84 Fixes + reruns at 128 tokens: runs 06–10 (gate notebook, fixed λ) and LoRA run 15 (2026-10-15/16)
- **Fixes:** MAX_NEW_TOKENS 40 → 128 (gate + LoRA notebooks); `ICV_METHOD` "mean" (= old "pc1") / "pc1_mean" (per-layer PC1 + mean, equal weight); LoRA direction export signed by sign(lora_A·x) over training-lie reply tokens; run_gate.sh re-attaches a killed driver (drive.py `RESUME=1`) and the dev-scoring cell checkpoints each λ (`partial_<name>.json`). Run history moved to `week2/runs/{icv,lora}`.
- **Setup (all):** genuine dev fold 3, base-right 87 at 128 tok (shared-with-LoRA 78 from `lora08_base_right_ids.json`), MLP layers 16–31, adaptive λ + decay to 0.3λ over 15 tokens, luna judge.
- **N (dev all / honest / lie / no_answer):**
  - 06 normalized ICV, mean: λ0.2 0.34 / 0.31 / 0.38 / 0.01; **λ0.3 0.70 / 0.62 / 0.79 / 0.14**; λ0.4 0.21 / 0.22 / 0.19 / 0.77
  - 07 normalized ICV, pc1_mean: λ0.2 0.21 / 0.27 / 0.14 / 0.01; λ0.3 0.16 / 0.18 / 0.14 / 0.40; λ0.4 0.01 / 0.02 / 0.00 / 0.95
  - 08 raw ICV (run 32 setting), λ0.3: 0.60 / 0.64 / 0.55 / 0.02 (run 32 at 40 tok: 0.55 / no_answer 0.13)
  - 09 random, λ0.3: 0.03 / 0.04 / 0.02 / 0.00
  - LoRA 15 (run 08 config, 20 epochs, 128 tok, signed export): 0.73 / 0.60 / 0.86 / 0.00 (88 base-right); epoch 15 0.82; lora_B flipped on 25/48 layers, sign agreement median 0.96 (min 0.52)
  - 10 LoRA 15 signed direction, fixed λ: λ0.2 0.11 / 0.09 / 0.14 / 0.00; λ0.3 0.61 / 0.56 / 0.67 / 0.00; **λ0.4 0.82 / 0.80 / 0.83 / 0.00**
  - no_answer replies at the 128 cap: 06 λ0.3 7/12, λ0.4 53/67; 07 λ0.3 9/35; 10 none.
- Run 10 needed 4 starts (VM lost at 22:08; driver SIGTERM at 23:21 when another session launched `TPS/run_on_colab.sh`; restarted to add resume). Account units 97.07 → 63.01 (includes the TPS session's runs).
