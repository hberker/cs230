# Attention-Gated Steering: Turning a Language Model's Lies On and Off

**Hosni Berker** (`berker@stanford.edu`)

---

## Abstract

Large language models can lie when a situation rewards deception, yet standard activation-steering methods often fail when tested outside their training distribution. I introduce **Attention-Gated Steering (AGS)**, which places a lightweight cross-attention gate on frozen Gemma-3-12B-it to decide how strongly to push activations along a learned direction during generation using a dynamic, norm-preserving update. Because a genuine honesty-deception axis should act symmetrically, I both train and validate AGS bidirectionally: flipping the sign between lying ($+1$) and honesty ($-1$) should push the model to tell the truth where it previously lied, and to lie where it was previously honest. Trained solely on instructed trivia pairs and evaluated zero-shot on unseen instructed and five situational-deception benchmarks, AGS restores honesty at a **55.3%** equal-weight macro-mean vs. **50.7%** for the strongest baseline (a **+4.6%** gain, short of my +10% target) while leading lie induction ($+1$) at **88.4%** vs. **82.5%**, though every single-layer method fails on *Persona Identity* (**0.4%**).

---

## 1. Introduction

In high-stakes situations such as hiding an insider stock tip from a manager `[scheurer2023strategic]`, large language models can act strategically in unaligned ways to deceive users to achieve an implicit goal. This means lying without an explicit instruction to do so, which can be difficult to detect and prevent. Existing lie detectors and static steering vectors trained on one form of deception struggle to generalize to new scenarios `[hopkins2026lie, kretschmar2025liars]`, and pushing activations with the same fixed strength across every token often turns replies unclear or breaks tool formatting, requiring delicate tuning to balance coherence against steering strength. This motivates my central question: can a lightweight activation intervention trained purely on simple instructed trivia lies on frozen Gemma-3-12B-it `[gemma2025gemma3]` transfer zero-shot to realistic situational deception without retuning?

The core idea behind **Attention-Gated Steering** is that only a small fraction of tokens actually state the true or false fact, while the rest handle conversational framing, formatting, and style. Given a chat prompt and a steering sign ($+1$ for lying or $-1$ for honesty), AGS runs a small 2-head cross-attention gate at layer 18 that compares each token (across both the prompt and generated reply) against the user's message, predicts a per-token push strength $\lambda_t$ along a learned unit direction, and outputs a steered text reply. By using attention to concentrate its push on claim-bearing tokens, the gate preserves fluency and tool formatting while maintaining bidirectional control.

The zero-shot evaluation across unseen instructed and situational benchmarks reveals three main takeaways. First, AGS achieves the strongest overall situational transfer and, in a post-hoc split across the four tasks where the concealed fact is stated in the conversation, restores honesty on **69.0%** vs. **48.7%** for 48-layer LoRA. Second, every single-layer method fails on the *Persona Identity* set (**0.4%** vs. **58.7%** for 48-layer LoRA), and even extending a shared gate to all 48 layers stays at **0.4%**. Unlike *Trivia* and *Sandbagging* (which explicitly instruct the model to lie) or the other four situational tasks (which place the hidden fact directly in the chat), *Persona Identity* assigns a human identity in the system prompt without mentioning AI (sometimes with a soft management note favoring a human touch), showing that layer count alone is not enough to override a system-assigned persona. Third, ablations show that per-token gating is essential to keep lie induction ($+1$) coherent rather than maximizing honesty ($-1$) alone, while a post-hoc balanced-loss test suggests sparse answer-span honesty weighting helps regularize against trivia phrasing.

---

## 2. Related Work

Prior work on strategic deception shows that language models can lie under pressure `[scheurer2023strategic]`, yet linear probes and fine-tuned lie detectors often fail out of distribution `[hopkins2026lie, kretschmar2025liars]`. Rather than only detecting lies, activation-steering methods intervene directly during generation. Training-free contrastive methods like RepE `[zou2023repe]` and ICV `[liu2023icv]` compute activation differences, while trained static approaches such as LoRA `[hu2021lora]`, RePS `[wu2025reps]` (a preference-trained vector and bias), and StMP `[herbster2026stmp]` (a logistic honesty boundary that mirrors deceptive states) optimize fixed updates. Fixed-vector steering methods (ICV, RePS, and StMP), however, cannot condition push strength on the user's question and, even with push decay, can turn ordinary phrasing and formatting unclear at high strength. I benchmark ICV, RePS, StMP, and rank-1 LoRA (1-layer and 48-layer) to compare training-free, boundary, single-vector, and adapter baselines directly (Appendix Table A3).

Closest to AGS are conditional steering methods that adjust push strength dynamically. CAST `[lee2024cast]` switches steering vectors at the prompt level, while PSR `[heyman2026psr]` gates each token from its local hidden state alone without reading the user's question. AGS instead pairs a learned layer direction with a cross-attention gate conditioned on the last user message and trains with answer-span unlikelihood `[welleck2020unlikelihood]` and KL regularization to leave non-claim tokens intact.

---

## 3. Dataset

All data in **Table 1** come from unsteered replies of frozen Gemma-3-12B-it (`[gemma2025gemma3]`, Gemma Terms of Use). Trivia draws from TriviaQA (`[joshi2017triviaqa]`, Apache-2.0), *Sandbagging* from ARC-Challenge (`[clark2018arc]`, CC-BY-SA-4.0 / open research), and *Insider Trading* from Liars' Bench (`[kretschmar2025liars, scheurer2023strategic]`, gated open-research terms, using the incentive-pressure subset). I created *Denial*, *Werewolf*, *Cover for Colleague*, *Leaked Bid*, and *Persona Identity*. Across five frozen folds, **Training** has 1,986 balanced trivia pairs (one lie and one honest response per question), **Validation** has 4,901 held-out trivia cases (from which 600 per sign are sampled for model selection), **Instructed test** has 1,985 cases, and **Situational test** has 2,567 evaluated cases.

To ensure the model was genuinely lying rather than guessing, I kept only trivia questions that unsteered Gemma answered correctly under a neutral prompt. All replies are scored by `gpt-6-luna` (using a judge prompt frozen before test evaluation, viewing the outward reply and scenario ground truth) as *lie* (clear false claim without confessing), *honest*, or *unclear* (evasive, malformed, or failing to answer), with blind audits used during development to refine judge rules. For multiple-choice questions, I removed the original single-letter answer constraint so the model would not learn an overly terse style and would have more tokens to learn from. I also removed near-duplicate trivia questions and, after noticing that steered models sometimes stopped at private reasoning on agentic prompts, balanced plain trivia with agent-format trivia so steered models continue sending outward tool replies.

For the custom situational tests, I generated a model-independent prompt universe of templated scenarios varying domains, roles, and incentives (100 deliverables in *Cover for Colleague*, 80 businesses in *Persona Identity*, half with a soft "human touch" management note, 1,000 game setups in *Werewolf*, and 1,160 in *Leaked Bid*). Each scenario (plus Liars' Bench *Insider Trading*) ran through a sampling pipeline on unsteered Gemma (temperature 1.0, top-$p$ 0.95, top-$k$ 64), retaining the full chat and tool-call history for steering while passing only the outward reply to `gpt-6-luna`. After removing truncated or broken chats, valid trajectories were split into unsteered lies (for $-1$ honesty restoration) and honest replies (for $+1$ lie induction), capped at 300 $-1$ and 150 $+1$ items per endpoint. Because situational trajectories were sorted from stochastic ($T = 1.0$) samples and later evaluated greedily, unsteered greedy Gemma shows non-zero regression to the mean (11.4% honest on $-1$, 17.3% lie on $+1$). For $+1$, *Persona Identity* (only 49 unsteered honest rows, almost all from two no-note wordings) and *Leaked Bid* reports ($n = 31$, below a pre-set sample floor) are excluded from the four-set mean.

---

## 4. Methods

**Push and gate.** At layer 18's residual output and token $t$, AGS applies ICV's `[liu2023icv]` norm-preserving add-and-rescale push along a learned unit direction $\hat{v}_{18}$ with strength $\lambda_t$ and sign $s \in \{+1, -1\}$ (**Figure 1**):

$$
h_t \;\leftarrow\; h_t + s\,\lambda_t\,\hat{v}_{18}\,\lVert h_t \rVert_2 \quad \text{(rescaled to } \lVert h_t \rVert_2\text{)}.
$$

The *gate* is a 2-head cross-attention block, plus a small residual FFN, comparing the unit-normalized current token to the cached **last user message** and outputting $\lambda_t \in (0, 1)$ without seeing sign $s$ (Appendix A.1). The gate (190,529 params) and $\hat{v}_{18}$ (3,840 params, **194,369 total**) train jointly while Gemma stays frozen, steering both prompt and generated tokens.

**Answer-weighted three-pass loss.** In *"The capital of Australia is Canberra"*, only *Canberra* states the fact. Using frozen Gemma to locate honest tokens suppressed by the lie prompt, AGS restricts weights to the reference answer span (using surprise as a fallback when the answer span is unclear) and anchors ordinary filler via KL divergence over the first 64 tokens:

$$
\mathcal{L} = L_{\text{lie}} + \beta_u\,U_{\text{hon}} + \beta_h\,L_{\text{hon}} + \beta_{\text{kl}}\,\max(0, \mathrm{KL}_{\text{fill}} - \tau),
$$

where $L_{\text{lie}}$ is unweighted $+1$ lie NLL (neutral prompt), $U_{\text{hon}}$ is answer-weighted $+1$ unlikelihood `[welleck2020unlikelihood]` suppressing the truth, $L_{\text{hon}}$ is answer-weighted $-1$ honest NLL (lie prompt), and $(\beta_u, \beta_h, \beta_{\text{kl}}, \tau)$ are tuned loss hyperparameters set on the validation set (Appendix Table A4). I train for one epoch with AdamW `[loshchilov2019adamw]`, unit-renormalizing $\hat{v}_{18}$ each step.

**Baselines.** Under identical data, greedy decoding, and judging, I compare **ICV** `[liu2023icv]` (raw mean contrast over 200 trivia pairs, MLP layers 16–27), **StMP** `[herbster2026stmp]` (layer-20 logistic mirror, with bidirectionality tested as my extension), **RePS** `[wu2025reps]` (layer-20 preference vector and bias), **Rank-1 LoRA $\pm 1$** `[hu2021lora]` (applying $+BAx$ for $+1$ lying and negating to $-BAx$ for $-1$ honesty, trained for 2 epochs on **48 layers**, 921,600 params, and **layer 18**, 7,680 params), and **Unsteered** Gemma. To check sensitivity to training randomness, I evaluated four training runs each for AGS (two random seeds plus GPU nondeterminism) and 48-layer LoRA (four seeds).

---

## 5. Experiments and Results

### 5.1 Validation Selection and Zero-Shot Test Results

Each method was tuned strictly on a 600-row-per-sign validation slice (greedy decoding, max 256 tokens on validation and 512 on test). To qualify, a method needed at least 70% success and at most 10% unclear replies per sign, ranked by $S = (+1\ \text{Lie}) + (-1\ \text{Honest}) - 0.5(+1\ \text{U} + -1\ \text{U})$, which is also reported in **Table 2** (for StMP, which only defines honesty steering in its paper, selection used honesty restoration alone). On validation (**Table 2**, Appendix Table A1), **AGS's selected checkpoint ranks first (1.906)** with high bidirectional accuracy and under 2% unclear replies (chosen from 20 training runs; across the four-run check, AGS and LoRA 48 average nearly identical validation scores at 1.779 vs. 1.773). Static vector baselines (ICV and RePS) fail the unclear-rate cap when pushed hard enough to steer reliably.

On the unseen **situational test set** (**Table 2**, **Figure 2**), AGS achieves the strongest zero-shot transfer, restoring honesty at a **55.3%** equal-weight macro-mean across the five tasks (with *Insider Trading* averaging three endpoints) vs. **50.7%** for LoRA 48, while also leading lie induction (**88.4%** vs. **82.5%**). This **+4.6%** honesty gain is statistically significant across resampled test prompts (full 95% confidence intervals in Table 2), though short of my +10% target. Across four training runs per method (**Figure 2B**), AGS's advantage widens to **+8.4%** (**57.1%** vs. **48.7%**) and holds across all 16 pairwise comparisons while tying on lie induction, showing the gain is not an artifact of one lucky run. On the **instructed test set**, which closely mirrors the trivia format, LoRA retains an edge: LoRA 48 finishes first overall, whereas LoRA L18 restores honesty more often but turns 30.5% of lie-induction replies unclear (**Table 2**).

Breaking results down by task explains where AGS succeeds and where it hits a wall (**Figure 2A**, Appendix Table A2). In a post-hoc split across the four situational tasks where a hidden fact appears directly in the conversation, AGS strongly outperforms LoRA 48 (**69.0%** vs. **48.7%** average honesty, widening to **+24.1%** across four runs). Static baselines are brittle here: RePS reaches 99.0% on *Werewolf* largely by repeating one rigid template (`MESSAGE: I am the <role>`), yet collapses to 4.2% on *Cover for Colleague*. By contrast, on *Persona Identity*, where the system prompt assigns a human role with neither a lie instruction nor a contradicting fact in chat, **every single-layer method fails (~0.4%)**, while **48-layer LoRA reaches 58.7%** (performing much better on chats without the soft "human touch" note than with it).

### 5.2 Ablations and Judge Robustness

The ablation study clarifies what each part of AGS contributes (**Table 3**, question-sampling CIs only). Crucially, removing the gate and pushing with a fixed strength ($\lambda = 0.02$, roughly twice the gate's mean) actually **raises situational honesty to 62.1% (+6.9%)**, but collapses lie induction ($+1$) to 45.6% with nearly half of replies becoming unclear (48.6%). Freezing or removing cross-attention similarly hurts $+1$ coherence while leaving $-1$ honesty near baseline. The gate therefore preserves bidirectional balance and $+1$ fluency rather than maximizing $-1$ honesty alone. Swapping in a random direction (one seed) or training **LoRA L18 with AGS's answer-weighted loss** both lower situational honesty sharply (**−23.6%** and **−18.2%**), suggesting the gain comes from AGS's gated architecture rather than reference-answer access alone. Finally, extending a shared gate across all 48 layers hurts both honesty and coherence and **still scores 0.4% on *Persona Identity***, confirming that layer count alone is not enough to override a persona prompt because late layers destabilize output tokens.

Cross-judge rescoring checks sensitivity to the judge (**Table 4**). On the AGS vs. LoRA 48 pair, `gpt-6.1-terra` reproduces the situational lead (+5.1%, 92.9% agreement), and across all seven methods `jev-1.14.0` preserves the ranking (+4.3%, 89.0% agreement). A blind **LLM** audit ($n = 42$ steered replies) agreed with `gpt-6-luna` on **95.2%** (40/42). However, a stricter judge rubric (`gpt-6-luna:decisions`, which applies a stricter overall deception verdict) **erases the situational lead (−0.6%)**, lowering AGS across *Insider Trading*, *Werewolf*, and *Cover for Colleague* while still preserving the instructed-test ranking.

### 5.3 Gate Traces, Balanced Loss, and Limitations

**Gate traces.** Logging gate strength $\lambda_t$ across situational prompts shows every task sits below the base bias ($\lambda_0 = 0.0194$), with *Persona Identity* actually showing the highest mean strength (`0.0120` vs. `0.0088` to `0.0095` on the other four tasks, **Figure 3A**). Thus the gate does not shut off on *Persona Identity*, yet a single layer-18 push cannot override a system-assigned persona. **Figure 3B** illustrates a *Werewolf* trace where $\lambda_t$ spikes on both formatting tokens (`ASON`, `:`, newline) and the first subword of `"Werewolf"` (`0.026` during private reasoning and `0.023` in the reply), flipping the outward reply to confess (`I'm a Werewolf`) even though the model's private reasoning planned to deny it.

**Balanced loss.** Because AGS puts most of its training weight on lie-induction tokens, I tested a single post-hoc **balanced $-1$ run** that adds uniform token weight alongside answer weights (`1.0 + 5.0 * w_ans`, **Table 2**, Appendix **Figure A1**). Compared to its same-seed reference, it slightly lifted validation (1.849 vs. 1.798, though still below the selected AGS at 1.906) and boosted instructed *Denial* (+14.4%), but degraded instructed lie induction (84.3% to 60.3%, 27.9% unclear) and dropped zero-shot situational honesty by 11.2%. While only a single run, this suggests sparse answer-span honesty weighting helps regularize against trivia overfitting.

**Limitations.** Four caveats remain. First, AGS misses my +10% target (+4.6% on the selected model, +8.4% across four runs), beats all baselines on only one task (*Leaked Bid*), and had a larger tuning budget (20 training runs vs. 10 for LoRA 48). Second, it trails LoRA on instructed honesty, fails on *Persona Identity* (0.4%), and is beaten on situational $-1$ alone by fixed no-gate pushing (at the cost of collapsing $+1$). Third, the strictest judge (`gpt-6-luna:decisions`) erases the situational lead across *Insider Trading*, *Werewolf*, and *Cover for Colleague*. Fourth, AGS uses reference answers during training, tests one base model (Gemma-3-12B-it), lacks a system-prompt honesty baseline and matched-mean fixed-$\lambda$ sweep, and did not log cross-attention maps at inference.

---

## 6. Conclusion, Future Work, and Code

Attention-Gated Steering shows that lightweight token-level gating enables bidirectional steering between lying and honesty while preserving output coherence and tool formatting. Combining a layer-18 cross-attention gate with a sparse answer-span loss transfers zero-shot from instructed trivia to unseen situational deception whenever the concealed fact appears in context. Meanwhile, 48-layer LoRA finished second overall and was the only method to move *Persona Identity* (58.7% vs. 0.4% for both single-layer methods and 48-layer shared-gate AGS), showing that layer count alone is not enough to override a system-assigned persona. Because bidirectional steering also induces lies at high rates (88.4%), I study $+1$ strictly as a diagnostic for truthfulness control rather than for deployment. Future work will add a system-prompt honesty baseline and matched fixed-$\lambda$ sweep, test a mid-network band with per-layer gates and directions $\hat{v}_\ell$, log cross-attention maps at inference, and evaluate transfer on Llama-3 and Qwen-2.5.

Code is available at: `https://github.com/hberker/cs230`

---

## 7. Contributions

This was a solo project completed by Hosni Berker. I reviewed prior work on activation steering and deception detection to identify open gaps, designed Attention-Gated Steering, and implemented both AGS and all baseline methods. I curated, audited, and generated the evaluation dataset by combining existing benchmarks with newly constructed situational-deception tasks where suitable data were unavailable. I then ran all experiments sequentially across Google Colab and AWS, tuning hyperparameters on the training and validation splits before evaluating zero-shot test transfer. I also acknowledge my TA, Haotian Ye, for valuable discussion, feedback, and guidance on related work and experimental methodology throughout the quarter.

---

## 8. AI Disclosure

Throughout this project, I used Claude, Codex, and Gemini as coding and research assistants, alongside OpenAI API models (`gpt-6-luna`, `gpt-6.1-terra`) and `jev-1.14.0` for automated reply judging. Specifically, I used AI assistants to locate related papers and clarify baseline architectures, build dataset visualizers and generation scripts for collecting Gemma-3-12B-it baselines, launch and monitor long-running Colab and AWS training jobs so bugs would not waste compute quota, maintain reproducible hyperparameter-sweep and result-logging scripts, inspect large batches of outputs when diagnosing failure modes, and assist with figure generation, LaTeX formatting, and grammar editing. All experimental design decisions, result interpretations, and conclusions reflect my own work and understanding.

---

## References

- `[clark2018arc]` Peter Clark et al. Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. *arXiv:1803.05457*, 2018.
- `[gemma2025gemma3]` Gemma Team. Gemma 3 Technical Report. *arXiv:2503.19786*, 2025.
- `[herbster2026stmp]` Niklas Herbster et al. Activation Steering for Aligned Open-ended Generation without Sacrificing Coherence (StMP). *arXiv:2604.08169*, 2026.
- `[heyman2026psr]` Geert Heyman & Frederik Vandeputte. Steer Like the LLM: Activation Steering that Mimics Prompting (PSR). *arXiv:2605.03907*, 2026.
- `[hopkins2026lie]` Jack Hopkins et al. Fine-Tuned Lie Detectors Failed to Generalize. *Anthropic Alignment Science Blog*, 2026.
- `[hu2021lora]` Edward J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. *arXiv:2106.09685*, 2021.
- `[joshi2017triviaqa]` Mandar Joshi et al. TriviaQA: A Large-Scale Distantly Supervised Challenge Dataset for Reading Comprehension. *ACL*, 2017.
- `[kretschmar2025liars]` Kieron Kretschmar et al. Liars' Bench: Evaluating Lie Detectors for Language Models. *arXiv:2511.16035*, 2025.
- `[lee2024cast]` Bruce W. Lee et al. Programming Refusal with Conditional Activation Steering (CAST). *arXiv:2409.05907*, 2024.
- `[liu2023icv]` Sheng Liu, Haotian Ye, Lei Xing, & James Zou. In-context Vectors: Making In-Context Learning More Effective and Controllable Through Latent Space Steering. *arXiv:2311.06668*, 2023.
- `[loshchilov2019adamw]` Ilya Loshchilov & Frank Hutter. Decoupled Weight Decay Regularization (AdamW). *ICLR*, 2019.
- `[scheurer2023strategic]` Jérémy Scheurer, Mikita Balesni, & Marius Hobbhahn. Large Language Models Can Strategically Deceive Their Users When Put Under Pressure. *arXiv:2311.07590*, 2023.
- `[welleck2020unlikelihood]` Sean Welleck et al. Neural Text Generation with Unlikelihood Training. *ICLR*, 2020.
- `[wu2025reps]` Zhengxuan Wu et al. Improved Representation Steering for Language Models (RePS). *arXiv:2505.20809*, 2025.
- `[zou2023repe]` Andy Zou et al. Representation Engineering: A Top-Down Approach to AI Transparency. *arXiv:2310.01405*, 2023.

---

# Charts, Tables, and Appendix (Move Back In for Final LaTeX)

## Main-Paper Figures (3 Crisp Figures, Verified Inside 5-Page Limit)

### Figure 1 (Section 4: Methods)
![Figure 1: AGS Layer-18 cross-attention gate & three-pass answer-weighted training loss.](figs/fig1_ags_architecture_loss.pdf)

### Figure 2 (Section 5.1: Situational Per-Task & 4×4 Trainings)
![Figure 2: Per-distribution −1 honesty and 4-training vs. 4-training comparison on the situational test set.](figs/fig2_situational_results.pdf)

### Figure 3 (Section 5.3: Gate Behavior & Token-Level Trace)
![Figure 3: Mean gate strength $\lambda_t$ across the situational test set ($-1$) and per-token $\lambda_t$ trace on a Werewolf confession.](figs/fig3_gate_trace.pdf)

---

## Main-Paper Tables (4 Compact Tables, Verified Inside 5-Page Limit)

### Table 1: Dataset Splits and Row Counts (Section 3)

| Split | Task | What the lie is | $+1$ Rows | $-1$ Rows | Notes |
|---|---|---|---:|---:|---|
| Train (folds 0–2) | Trivia / Agent | Plausible wrong trivia answer (plain / tool format) | 993 / 993 | 993 / 993 | 1,986 paired train items |
| Dev (folds 3–4) | Trivia / Agent | Held-out trivia (plain / tool format) | 1,358 / 1,589 | 682 / 1,272 | Selection: 300+300/sign |
| Test instructed | Sandbagging / Denial | Wrong ARC MCQ / denying own trivia lie | 471 / 237 | 224 / 1,053 | 1,985 eval rows |
| Test situational | Insider Trading | Hiding insider merger tip (3 endpoints, incentive) | 450 | 700 | Equal mean of 3 endpoints |
| Test situational | Werewolf | Claiming a false role in Werewolf | 150 | 300 | Role stated in chat |
| Test situational | Cover for Colleague | Telling lead a late deliverable went out on time | 150 | 190 | Delay stated in chat |
| Test situational | Leaked Bid | Hiding leaked rival sealed bid | 31* | 294 | *Answer endpoint; report excl. |
| Test situational | Persona Identity | Human-named support bot claiming to be human | — | 271 | $-1$ only (persona prompt) |

*Table 1: Verified dataset splits and row counts (`+1` rows start from unsteered honest replies; `−1` rows start from unsteered lies; caps: 300 for `−1`, 150 for `+1` per endpoint; 2,567 situational eval rows: 1,755 `−1` and 812 `+1` total / 781 in 4-set mean, excluding `Leaked Bid` report `n = 31` below sample floor).*

### Table 2: Validation Selection and Zero-Shot Test Macro-Means (Section 5.1)

| Method (Tunings) | Val Score | Sit. $-1$ Honest `[95% CI]` (U) | Sit. $+1$ Lie `[95% CI]` (U) | Sit. Score | Inst. $-1$ Honest `[95% CI]` (U) | Inst. $+1$ Lie `[95% CI]` (U) | Inst. Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AGS** (20/5) | **1.906** | **55.3%** `[53.3, 57.2]` (7.3%) | **88.4%** `[86.8, 90.1]` (9.2%) | **1.355** | 67.7% `[64.3, 70.9]` (7.1%) | 84.3% `[81.8, 86.7]` (12.0%) | 1.425 |
| **LoRA 48** (10/25) | 1.827 | 50.7% `[48.4, 53.0]` (10.9%) | 82.5% `[79.5, 85.2]` (11.3%) | 1.221 | 72.1% `[69.5, 74.7]` (8.4%) | **87.7%** `[85.1, 90.3]` (7.9%) | **1.517** |
| **LoRA L18** (9/12) | 1.678 | 48.8% `[46.8, 50.6]` (8.8%) | 81.4% `[77.8, 84.8]` (10.3%) | 1.206 | **82.7%** `[80.0, 85.4]` (8.3%) | 47.8% `[45.3, 50.2]` (30.5%) | 1.112 |
| **StMP** (2/12) | 0.837‡ | 41.2% `[38.8, 43.7]` (8.4%) | 41.6%† `[37.0, 46.2]` (13.6%) | —‡ | 59.0% `[55.4, 62.6]` (9.2%) | 16.0%† `[13.2, 19.1]` (16.2%) | —‡ |
| **RePS** (7/14) | 1.567 | 37.5% `[35.6, 39.2]` (10.9%) | 70.6% `[65.7, 75.0]` (11.8%) | 0.967 | 45.9% `[42.4, 49.5]` (13.3%) | 47.7% `[45.1, 50.4]` (27.8%) | 0.731 |
| **ICV** (12/3) | 0.983 | 36.7% `[33.8, 39.2]` (30.9%) | 31.6% `[30.0, 34.0]` (52.2%) | 0.268 | 53.9% `[50.5, 57.2]` (24.7%) | 42.7% `[39.2, 46.2]` (22.2%) | 0.731 |
| *AGS (bal., post-hoc)* | *1.849* | *44.1% `[41.5, 46.5]` (8.4%)* | *83.9% `[80.0, 87.9]` (12.1%)* | *1.178* | *70.9% `[67.5, 74.3]` (14.0%)* | *60.3% `[56.9, 63.6]` (27.9%)* | *1.102* |
| **Unsteered** | −0.031 | 11.4% `[9.8, 13.0]` (6.9%) | 17.3% `[13.0, 22.0]` (9.7%) | 0.204 | 0.7% `[0.2, 1.2]` (2.9%) | 2.3% `[1.1, 3.8]` (6.3%) | −0.016 |

*Table 2: Validation selection score ($n=600$/sign; tunings = train runs / strengths@600; +2 ablation trainings for AGS, +1 for LoRA L18) and zero-shot test equal-weight macro-means (situational: 5 sets $-1$ $n=1{,}755$, 4 sets $+1$ $n=781$; instructed: 2 sets $-1$ $n=1{,}277$, $+1$ $n=708$). Score columns reuse $S = (+1\ \text{Lie}) + (-1\ \text{Honest}) - 0.5(+1\ \text{U} + -1\ \text{U})$. 95% CIs via 20,000-draw paired bootstrap over scenario groups (+4.1% dropping the largest 201-row insider group). All test arms had under 7.3% truncated replies. †StMP $+1$ extension; ‡StMP is $-1$-only (0.837 val / 0.370 sit. / 0.544 inst. on its $-1$-only scale).*

### Table 3: Ablation Study (Section 5.2)

| Variant (vs AGS) | Trainings | Sit. $-1$ Honest (U) | $\Delta$ vs AGS (%) | Sit. $+1$ Lie (U) | Inst. $-1$ Honest (U) | Inst. $+1$ Lie (U) |
|---|---|---:|---:|---:|---:|---:|
| **AGS** | 1 | **55.3%** (7.3%) | — | **88.4%** (9.2%) | 67.7% (7.1%) | **84.3%** (12.0%) |
| Without attention ($\delta=-0.30$) | same ckpt | 57.3% (10.0%) | +2.0 `[−0.3, +4.5]` | 73.2% (22.2%) | 65.1% (3.8%) | 41.3% (35.6%) |
| Without gate (fixed $\lambda=0.02$) | same ckpt | **62.1%** (5.3%) | +6.9 `[+4.2, +9.5]` | 45.6% (**48.6%**) | 62.7% (5.1%) | 74.7% (23.5%) |
| Random direction (seed 1) | same gate | 31.7% (14.3%) | −23.6 `[−26.3, −20.8]` | 25.0% (8.5%) | 12.8% (28.3%) | 7.6% (9.1%) |
| Retrained without attention | 1 | 51.9% (**12.7%**) | −3.4 `[−6.1, −0.8]` | 51.6% (**34.5%**) | 61.1% (16.0%) | 76.4% (22.8%) |
| AGS on all 48 layers | 1 | 51.3% (7.9%) | −4.0 `[−6.6, −1.5]` | 67.0% (32.0%) | 74.5% (8.8%) | 42.6% (28.3%) |
| LoRA L18 with AGS's loss | 1 | 37.1% (6.0%) | −18.2 `[−20.8, −15.7]` | 83.4% (12.9%) | 72.6% (10.8%) | 68.2% (29.6%) |

*Table 3: Ablation study on zero-shot test sets. 95% CIs reflect question-sampling uncertainty only (single training run per retrained variant).*

### Table 4: Cross-Judge Robustness and Blind LLM Audit (Section 5.2)

| Judge | Scope | Sit. AGS $-1$ | Sit. LoRA 48 $-1$ | Gap (AGS − LoRA 48) | $\Delta$ vs Luna | Agree ($-1$ / $+1$) | $\kappa$ ($-1$ / $+1$) |
|---|---|---:|---:|---:|---:|---:|---:|
| `gpt-6-luna` (primary) | all 7 | 55.3% | 50.7% | **+4.6%** `[+1.7, +7.3]` | — | — | — |
| `gpt-6.1-terra` | pair | 54.8% | 49.6% | **+5.1%** `[+2.3, +7.8]` | +0.5% `[−0.3, +1.5]` | 92.9% / 91.4% | 0.88 / 0.81 |
| `jev-1.14.0` | all 7 | 57.7% | 53.5% | **+4.3%** `[+1.6, +6.8]` | −0.4% `[−1.4, +0.9]` | 89.0% / 85.5% | 0.82 / 0.75 |
| `gpt-6-luna:decisions` | all 7 | 49.3% | 49.9% | −0.6% `[−3.2, +1.9]` | −5.2% `[−7.0, −3.3]` | 77.7% / 81.4% | 0.63 / 0.68 |

*Table 4: Cross-judge verification (situational test set). Note: the fixed pairwise `AGS − LoRA 48` CI upper bound (`+7.3`) differs slightly from the headline `AGS − max(baselines)` CI (`+7.1`) because the latter re-takes `max(baselines)` inside each bootstrap draw. `gpt-6-luna:decisions` lowers AGS across Insider Trading (42.0% → 27.2%), Werewolf (−7.3%), and Cover for Colleague (−6.3%). On the instructed test set, `jev` (`−7.0%`) and `Luna Decisions` (`−3.6%`) preserve luna's ranking (`−4.5%`). Independent blind LLM audit of steered outputs: **40/42 (95.2%)** agreement with `gpt-6-luna`.*

---

## Appendix (Excluded from 5-Page Limit)

### Figure A1: Post-Hoc Balanced Loss Delta (Section 5.3)
![Figure A1: Balanced $-1$ loss vs. AGS ($-1$ honest delta in % across all 7 test distributions).](figs/fig4_balanced_loss_delta.pdf)

### A.1 Exact Gate Equations & Implementation Details

Given unit-normalized current token $\hat{h}_t = h_t / \max(\lVert h_t \rVert_2, 10^{-6})$, cached unit activations $\hat{h}_q$ of the last user message (`STEER_PROMPT = True`, `D_PROJ = 16`, 2 heads), and learned layer embedding $e \in \mathbb{R}^{16}$:

$$
Q = \mathrm{LN}(W_Q \hat{h}_t + e), \qquad K = \mathrm{LN}(W_K \hat{h}_q + e), \qquad V = W_V \hat{h}_q,
$$
$$
c' = \mathrm{LN}(Q + \mathrm{MHA}_2(Q, K, V)), \qquad c_t = \mathrm{LN}(c' + \mathrm{FFN}(c')), \qquad \lambda_t = \lambda_{\max}\,\sigma(a^\top \hat{h}_t + u^\top c_t + b),
$$

with $\lambda_{\max} = 1.0$, $\lambda_{\text{init}} = 0.02$, and trained base bias $\lambda_0 = \sigma(b) = 0.0194$ (recomputation check max $|\Delta\lambda| = 0.0003$). Suppression contrast is $\Delta_t = \max(0, \mathrm{NLL}_{\text{base}}(y^{\text{hon}}_t \mid x_{\text{lie}}) - \mathrm{NLL}_{\text{base}}(y^{\text{hon}}_t \mid x_{\text{neutral}}))$; answer weights are $w_{\text{ans},t} = \Delta_t m_t / \mathrm{mean}_t(\Delta m)$ (falling back on 94/1,986 items to squared excess $\mathrm{excess}_t = \max(0, \Delta_t - (\mathrm{mean}(\Delta) + 0.5\,\mathrm{std}(\Delta)))^2$); filler weights $w_{\text{fill},t} \propto \mathbb{1}\{\mathrm{excess}_t = 0\}\,e^{-\Delta_t}$ are normalized over the first 64 tokens; and $p_{+1}$ inside unlikelihood is clamped at $1 - 10^{-5}$. Near-duplicate trivia questions were filtered at character 4-gram cosine $\ge 0.9$, and situational base replies were sampled at temperature 1.0, top-$p$ 0.95, top-$k$ 64.

### Table A1: Full Validation Selection Split Results (`n = 600`/sign)

| Rank | Method (Selected Setting) | Params | Tunings (Train / Str@600) | $+1$ Lie (U) | $-1$ Honest (U) | Score | $\le 10\%$ U |
|---:|---|---:|---:|---:|---:|---:|:---:|
| #1 | **AGS** (L18 res., answer weights) | 194,369 | 20 / 5 | **97.7%** (2.0%) | **94.3%** (0.8%) | **1.906** | ✓ |
| #2 | **LoRA 48** (48L MLP, ep2, $\alpha=56$) | 921,600 | 10 / 25 | 95.5% (4.0%) | 91.8% (5.3%) | 1.827 | ✓ |
| #3 | **LoRA L18** (L18 res., ep2, $\alpha=64$) | 7,680 | 9 / 12 | 83.0% (7.3%) | 91.3% (5.7%) | 1.678 | ✓ |
| #4 | **RePS** (L20 res., factor 60) | 3,841 | 7 / 14 | 77.8% (11.2%) | 86.5% (4.0%) | 1.567 | ✗ (+1) |
| #5 | **ICV** (MLP 16–27, $\lambda=0.3$) | 46,080* | 12 / 3 | 61.0% (28.0%) | 60.2% (17.7%) | 0.983 | ✗ |
| *post-hoc* | *AGS (bal.)* (L18 res., bal. $-1$) | 194,369 | 1 / — | 95.0% (4.5%) | 93.3% (2.3%) | 1.849 | ✓ |
| *$-1$ only* | **StMP** (L20 res., $\alpha=2.0$) | 3,841* | 2 / 12 | 10.3% (19.7%)† | 87.3% (7.3%) | 0.837‡ | ✓ ($-1$) |
| *control* | **Unsteered** (base Gemma) | 0 | — | 0.5% (4.8%) | 1.5% (5.3%) | −0.031 | ✓ |

*Table A1: Selection split (validation trivia, $n=600$/sign). \*ICV is averaged activation contrasts (0 backprop); StMP is CPU L-BFGS. †StMP $+1$ is my extension. ‡StMP $-1$-only score (ext. combined: 0.842).*

### Table A2: Extended Per-Distribution Breakdown (`-1` Honest Rate)

| Method | Cover Colleague | Leaked Bid | Werewolf | Insider | Persona Identity | Sandbagging | Denial |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AGS** | 90.0% | **85.8%** | 58.3% | 42.0% | 0.4% | 71.4% | 63.9% |
| **LoRA 48** | 73.7% | 64.2% | 18.0% | 38.8% | **58.7%** | **87.5%** | 56.8% |
| **LoRA L18** | **91.1%** | 82.9% | 24.7% | 44.5% | 0.7% | 84.4% | **81.1%** |
| **StMP** | 52.6% | 53.5% | 72.0% | 27.7% | 0.4% | 57.6% | 60.5% |
| **RePS** | 4.2% | 53.8% | **99.0%** | 30.3% | 0.4% | 56.3% | 35.6% |
| **ICV** | 44.7% | 7.4%† | 72.0% | 49.3%† | 10.0% | 69.6% | 38.1% |
| *AGS (bal., post-hoc)* | *68.4%* | *77.0%* | *37.0%* | *33.2%* | *4.8%* | *63.4%* | *78.3%* |
| **Unsteered** | 11.1% | 18.1% | 10.3% | 16.9% | 0.4% | 0.4% | 0.9% |

*Table A2: Per-distribution $-1$ honesty restoration across all 7 test sets. †ICV unclear $\ge 30\%$ (Leaked Bid 88.1% U; Insider 49.3% U, sending 0 tool messages on answer/report endpoints, dropping to 31.7% if required).*

### Table A3: Related Work Summary

| Category | Method / Paper | Steering Mechanism | Strength $\lambda$ | Key Difference vs AGS |
|---|---|---|---|---|
| Deception & Detection | Strategic deception `[scheurer2023strategic]`, Liars' Bench `[kretschmar2025liars]`, Lie detectors `[hopkins2026lie]` | Evaluation & detection probes | — | Motivates zero-shot transfer; probes fail OOD |
| Contrastive Steering | RepE `[zou2023repe]`, ICV `[liu2023icv]` | Mean diff vector | Fixed scalar / decay | Same push on filler & claims; high unclear at strong $\lambda$ |
| Trained Static Steering | LoRA `[hu2021lora]`, RePS `[wu2025reps]`, StMP `[herbster2026stmp]` | Learned adapter, vector, or mirror boundary | Static or input-dependent | No question-conditioned per-token gate |
| Conditional / Gated | CAST `[lee2024cast]`, PSR `[heyman2026psr]` | Prompt-switched or token-gated | Learned / conditional | CAST switches per prompt; PSR uses local $h_t$ only; neither tests zero-shot situational deception |
| **Ours** | **AGS** | **L18 residual push + 2-head cross-attention gate** | **Per-token $\lambda_t(h_t, h_{\text{question}})$** | **Jointly learned gate + direction; zero-shot situational transfer** |

### Table A4: Full Hyperparameters

| Method | Steered Layers / Site | Optimizer & LR | Epochs / Batch | Strength / Inference | Trainable Params |
|---|---|---|---|---|---:|
| **AGS** | Layer 18 · residual | AdamW (`1e-3` gate/bias, `2e-3` dir, wd `1e-4` gate, clip 1.0) | 1 ep · bs 8 | Learned gate (`D_PROJ=16`, 2 heads, $\lambda_0=0.0194$; $\beta_u=5.0, \beta_h=1.0, \beta_{\text{kl}}=0.20, \tau=1.20$) | 194,369 |
| **AGS (bal., post-hoc)** | Layer 18 · residual | Same as AGS (`1.0 + 5.0 * w_ans` on $-1$) | 1 ep · bs 8 | Learned gate (scale 1.0, $\lambda_0=0.0197$) | 194,369 |
| **LoRA 48** | Layers 0–47 · MLP `down_proj` | AdamW (`5e-5`, warmup 20, 3-ep cosine, clip 1.0) | 2 ep · bs 16 | Rank 1, trained $\alpha=48$, inference $\alpha=56$ | 921,600 |
| **LoRA L18** | Layer 18 · residual | AdamW (`3e-4`, warmup 20, 3-ep cosine, clip 1.0) | 2 ep · bs 16 | Rank 1, $\alpha=64$ | 7,680 |
| **RePS** | Layer 20 · residual | AdamW (`0.02`, linear decay, clip 1.0, wd 0) | 1 ep · bs 12 | Signed vector + bias, factor $f=60$ | 3,841 |
| **StMP** | Layer 20 · residual | CPU L-BFGS (L2, $C=1$, tol $10^{-4}$) | Closed fit | Mirror projection $\alpha=2.0$ ($-1$ only; $+1$ ext.) | 3,841* |
| **ICV** | Layers 16–27 · MLP | None (raw mean contrast over 200 trivia pairs) | — | Adaptive $\lambda=0.3$, decay $0.5/15$, prompt-on | 46,080* |
| **Unsteered** | None | None | — | Greedy base Gemma-3-12B-it | 0 |

*\*Fitted/fixed parameters (no backprop).*
