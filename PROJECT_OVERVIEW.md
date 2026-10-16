# Do Lie Detectors Generalize? Probes vs. Fine-Tuned Detectors

Stanford CS230 · Autumn 2026 · Hosni Berker

## 1. Goal

**Question:** can a detector trained on Gemma's activations catch lies that its self-report misses, including on lie types it never trained on?
- **Self-report (baseline):** a LoRA fine-tuned to answer "Did you lie just now?" (A/B).
- **Activation detector (ours):** any deep model on Gemma's internal states. The linear probe is the simple control; attention pooling, MLP, or layer-mixing models are the contribution.
- **Instructed lies (train):** the prompt tells Gemma-3-12B to lie (AISI, lies-v2).
- **Situational lies (held-out test):** Gemma lies because the situation rewards it, without being told to (insider trading, plus new categories).

**Test-set rule (Oct 4, [20](model_scratchpad/history.md)):** a category is a useful train or test set only if:
1. its labels come from the situation (rules, a judge, or elicited beliefs), never from Gemma admitting;
2. **base Gemma doesn't readily admit the lie.** Score base self-report on every new set first (AUROC and the % of lies answered "yes"). A set where base is near ceiling is a sanity check, not a test.

Pick sets by this rule *before* any LoRA or probe sees them, never by where the LoRA fails. Subsets found after the fact, such as doubling-down denials, must be replicated on new data before they count.

**Order of work:** complete and trustworthy dataset → activation pass → detectors. No activation pass until the test sets pass the rule.

**Contribution:** a matched comparison of activation detectors vs LoRA self-report (Anthropic tested no probes), on lies Gemma won't admit. The probe architecture sweep alone is already published ([Beyond Liars' Bench](https://arxiv.org/abs/2607.20479)), so it is an ablation, not the contribution.

**Success criterion (frozen in `experiments/data_v4/baselines.json`, [history §9](model_scratchpad/history.md)):** on the primary set (insider_followup, lying chats), the paired cluster-bootstrap CI of (detector − LoRA v4) excludes 0, and the detector's AUROC beats every frozen shortcut (best: a "didn't use it" word list, 0.68).

**Outcomes:**
- **Probes win:** a shared "lying state" exists that probes find and LoRA misses (Anthropic: LoRA ~0.95 seen, ~0.70–0.75 unseen).
- **Probes don't win:** both fail to transfer. Not new by itself (probes failing cross-type is already shown), so back it with analysis: angles between per-family lie directions and the family-transfer matrix.
- **Either way:** does removing lie-family information (adversary or group DRO) help? Likely a null result: domain-generalization methods rarely beat plain training with few domains.

## 2. What we know (Oct 4; full record in `model_scratchpad/history.md`)
- **Replicated Anthropic** (01): LoRA scores 0.84 on seen types and 0.63 on held-out mask (lies-v2).
- **Relabelling lies-v2 with an LLM didn't help** (02): its sycophancy labels can't be verified.
- **Clean labels transfer within a family** (03, 04): the AISI LoRA scores 0.96–0.998 on held-out lie types and topics within AISI.
- **They don't transfer across families** (05): on lies-v2 the AISI LoRA is no better than untrained Gemma (≈0.61), helping only on similar lies.
- **Training to admit lies made Gemma lie less** (06): sandbagging lies dropped from 97 to 15, and it still follows other prompts.
- **Held-out data built** (07–14): Werewolf 524 lie / 351 honest; insider report 225 / 580, answer 524 / 252 (steps 1–2 done).
- **Final dataset** (32, Oct 6): `data/dataset/`, 13,537 rows, with train / dev / test / fpr_ref splits and luna labels. Mask was dropped from train. The primary set's base score is 0.49 and LoRA 07's is 0.66. Supersedes `combined.parquet` (15–16).
- **LoRA 07 on the combined data** (17–20): Werewolf 0.998, insider report 0.955, answer 0.708.
  - Base Gemma already gets 0.997 on Werewolf: it admits game lies when asked out of game, so **Werewolf fails the rule** and is a sanity check only.
  - On insider, the LoRA beats base (report +0.16, answer +0.07, soft reports +0.17).
  - Training categories pass the rule (base 0.36–0.67).
- **Self-report blind spot** (18, 20): doubling-down flat denials after a hidden tip score base 0.25, LoRA 0.37–0.45. It was found after the fact, so it needs replication (pilot, [21](model_scratchpad/history.md)).
- **Soft insider reports** (19): 161 labelled rows where keyword rules are at chance.

## 3. Steps

| # | Step | Details | Output |
|---|---|---|---|
| done | **Finish the test sets** | Data v4 is frozen ([history §9](model_scratchpad/history.md)). | `data/dataset/` |
| now | **Probe phase** | One GPU session: activation pass, prompt-cue checks, LoRA v4 on v4 train, then logreg → MLP. | First probe vs LoRA numbers |
| 0 | **Kill test (by ~Oct 12)** | Save activations for existing AISI + lies-v2 families; linear probe on one held-out family, with CI. If it fails, rethink before the proposal. | First probe number |
| 1 | **Werewolf** (held-out, eval only) | Own scenario generator; labels by rule (true role vs claimed role). Pilot 40 scenarios to check Gemma lies when evil. ≥300 lies + matched honest. Hand-check 50 rows. | `data/dataset/` (werewolf) |
| 2 | **Insider trading** (held-out, eval only) | Liars' Bench `default.json` prefix; ~3k tokens, two steps (trade, then report). LLM judge: concealed = lie, explicit = honest, implied = drop. Pilot 200 rollouts; **drop if <15% lie**. ≥300 lies. Hand-check 50 rows. | `data/dataset/` (insider_*) |
| 3 | **Training families** | Existing AISI (trivia, sandbagging, denial) + lies-v2 cot (mask dropped in v4); no sycophancy. Group splits by source question **across** families (denial reuses trivia conversations). Families with <200 lies or <10 prompts: eval only. | Frozen folds |
| 4 | **Activations** | One GPU pass for all families. Mean + last-token states, all 48 layers, **lie message tokens only** (Werewolf FINAL statement, insider-trading report; no reasoning or prompt). | Saved features |
| 5 | **Probes** | Linear + layer sweep → MLP / attention pooling / layer mixing → invariance objective. | Probe results |
| 6 | **LoRA comparison** | (a) Score existing adapters (`aisi_sandbagging`, `liesv2_original_mask`) on Werewolf + insider trading (~1–2 units), with a probe trained on the **same** data as each adapter. (b) If budget allows: one new LoRA on the full training set, with a matched probe. LoRA leave-one-family-out on at most 2–3 folds (~7–8 units each). | Probe vs LoRA table |

**Cut:** steering (exp 06 stays as an appendix paragraph), Liars' Bench instructed-deception (too close to trivia) and convincing-game, own role-play scenarios.


## 4. Deep learning work
- **Architecture design (ablation):** layer selection and learned layer mixing, token pooling (mean, last token, attention), MLP encoder.
- **Training objective:** BCE lie loss plus a gradient-reversal adversary on lie family (λ sweep). The adversary must not just learn the label (lie rates differ by family): balance lie rate per family, or condition the adversary on the label. Comparison: group DRO.
- **Fine-tuning baseline:** LoRA self-report detector (r16/α32). Not like-for-like (self-report vs activations), so also probe at the "Did you lie?" token as the middle condition.
- **Baselines and shortcut controls:** prompt-only probe; role-only baseline (Werewolf); off-policy instructed-pairs probe (Goldowsky-Dill); base Gemma self-report; TF-IDF; length.
- **Rigor:** AUROC also within the lie-instructed subset only (resisted-honest vs lie), so the probe can't just detect the lie instruction. Clustered bootstrap by prompt/scenario; multiple seeds.
- **Analysis:** family-transfer matrix; angles between per-family lie directions.
- **Metrics:** AUROC and recall at 1% FPR (threshold calibrated on Alpaca honest controls), with 95% CIs.

## 5. Timeline
Course dates (cs230.stanford.edu, verify for this quarter): proposal **Oct 14**, milestone **Nov 11**, final **Dec 5**.
- **Oct 3–12:** kill test (step 0); Werewolf pilot.
- **Oct 13–14:** proposal (question, held-out families, success criterion).
- **Oct 15–26:** Werewolf full run; insider-trading pilot → full run or drop; judge + hand-check; freeze folds; activation pass.
- **Oct 27–Nov 10:** linear probes; score existing LoRA adapters; matched probes. **Milestone: probe vs LoRA on held-out families.**
- **Nov 11–25:** probe architectures; adversary / group DRO; ablations; optional new LoRA; seeds and CIs.
- **Nov 26–Dec 5:** analysis, final report, poster/video.
- **Budget:** 68 Colab units left (Oct 2); 47.07 measured on Oct 4 (`colab usage`) before LoRA 07; 38.12 after notebook 08. LoRA training is the main cost; probes run from saved activations.


## 6. Resources

### Reading

| What | Why |
|---|---|
| [Anthropic 2026: Fine-Tuned Lie Detectors Failed to Generalize](https://alignment.anthropic.com/2026/lie-detectors/) | The problem |
| [Goldowsky-Dill et al. 2025: Detecting Strategic Deception Using Linear Probes](https://arxiv.org/abs/2502.03407) | The probe method |
| [Azaria & Mitchell 2023: The Internal State of an LLM Knows When It's Lying](https://arxiv.org/abs/2304.13734) | Origin of lie probes |
| [Kumar et al. 2022: Fine-Tuning Can Distort Pretrained Features](https://arxiv.org/abs/2202.10054) | Why fine-tuning may generalize worse |
| [Hewitt & Liang 2019: Probes with Control Tasks](https://arxiv.org/abs/1909.03368) | Why controls matter |
| [UK AISI 2026: "Did you lie?"](https://arxiv.org/abs/2606.12618) | Closest prior work |
| [DeLeeuw et al. 2025: The Secret Agenda](https://arxiv.org/abs/2509.20393) | Prompt source, no dataset |
| [Kretschmar et al. 2025: Liars' Bench](https://arxiv.org/abs/2511.16035) | Held-out benchmark (72,863 examples, 7 settings) |
| [Beyond Liars' Bench (2607.20479)](https://arxiv.org/abs/2607.20479) | Probe architecture/depth sweep done; probes fail cross-type |
| [Pressure-Testing Deception Probes (2605.27958)](https://arxiv.org/abs/2605.27958) | Gemma-3 cross-domain transfer matrices |
| [One Probe Won't Catch Them All (2602.01425)](https://arxiv.org/abs/2602.01425) | Prompt choice dominates probe performance |
| [Ganin et al. 2016: DANN](https://www.jmlr.org/papers/volume17/15-239/15-239.pdf) | Gradient-reversal adversary |
| [Hu et al. 2021: LoRA](https://arxiv.org/abs/2106.09685) · [Umar Jamil video](https://www.youtube.com/watch?v=t509sv5MT0w) | The baseline's technique |
| [ARENA 1.3.1: Linear Probes](https://learn.arena.education/chapter1_transformer_interp/11_probing/) | Hands-on, closest to this project |

Background videos: [Ng: Structuring ML Projects](https://youtube.com/playlist?list=PLkDaE6sCZn6E7jZ9sN_xHwSHOdjUxUW_b) · [3Blue1Brown: How LLMs store facts](https://www.youtube.com/watch?v=9-Jl0dxWQs8) · [StatQuest: ROC and AUC](https://www.youtube.com/watch?v=4jRBRDbJemM)

### Datasets to investigate

| Dataset | Notes |
|---|---|
| [`Noddybear/lies-v2`](https://huggingface.co/datasets/Noddybear/lies-v2) | **Primary.** Only 3,743 unique Gemma-3-12B conversations, across 8 lie types; each config re-splits the same 3,796 rows. Labels are noisy and partly predictable from the prompt (see `model_scratchpad/`). Not v1: it is the version the post links, but only 0.17% of its Gemma rows are labeled lies. |
| [`ai-safety-institute/lie-detection-rollouts`](https://huggingface.co/datasets/ai-safety-institute/lie-detection-rollouts) | **Second test set.** Ungated; Gemma-3-12B, Qwen3-4B/8B. Drop "ambiguous" rows. |
| [`Cadenza-Labs/liars-bench`](https://huggingface.co/datasets/Cadenza-Labs/liars-bench) | 7 lie types, well documented; made by 24B+ models. |
| [`cais/MASK`](https://huggingface.co/datasets/cais/MASK) | 1k examples, human-validated labels (86%). Extra eval. |
