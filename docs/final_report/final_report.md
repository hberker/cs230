# Attention-Gated Steering: Turning a Language Model's Lies Off and On

**Hosni Berker** (`berker@stanford.edu`)

---

## Abstract

Large language models can lie when a situation rewards deception, but standard activation-steering methods often fail outside their training distribution. I introduce **Attention-Gated Steering (AGS)**, which adds a lightweight cross-attention gate to frozen Gemma-3-12B-it to set per-token push strength along a learned direction using a norm-preserving update. If one direction controls lying and honesty, flipping its sign should work both ways: $+1$ turns honest answers into lies, and $-1$ turns lies into truth. I train AGS only on instructed trivia pairs and test it zero-shot on two unseen instructed tasks and five situational-deception tasks, where it restores honesty at a 55.3% macro-mean vs. 50.7% for the strongest baseline (a +4.6% gain, short of my +10% target) and induces lies at 88.4% vs. 82.5%. However, every single-layer method fails on the *Persona Identity* set (0.4–0.7%).

---

## 1. Introduction

In high-stakes situations such as hiding an insider stock tip from a manager `[scheurer2023strategic]`, large language models can lie strategically without an explicit instruction to do so, making deception hard to detect and prevent. Existing lie detectors and static steering vectors trained on one form of deception struggle to generalize to new scenarios `[hopkins2026lie, kretschmar2025liars]`, and pushing every token with the same fixed strength is hard to tune and often turns replies unclear or breaks tool formatting when too high. Here I test whether a small activation update on frozen Gemma-3-12B-it `[gemma2025gemma3]`, trained only on instructed trivia lies, can transfer zero-shot to situational deception without retraining.

The core idea behind Attention-Gated Steering is that only a few tokens actually state the true or false fact, while the rest handle conversational framing, formatting, and style. Given a chat prompt and a steering sign ($+1$ for lying or $-1$ for honesty), AGS runs a small 2-head cross-attention gate at layer 18 that compares each token, across both the prompt and generated reply, against the user's message and predicts a per-token push strength $\lambda_t$ along a learned unit direction. Pushing hardest on the factual claim lets AGS steer in both directions without breaking ordinary phrasing or tool formatting.

On the zero-shot test sets, AGS transfers best overall to the situational tasks, and across the four tasks where the hidden fact appears in the chat (a post-hoc split), it restores honesty at 69.0% vs. 48.7% for the strongest overall baseline. Every single-layer method fails on *Persona Identity* (0.4–0.7% vs. 58.7% for 48-layer LoRA), and extending a shared gate to all 48 layers stays at 0.4%, so adding layers alone does not override a system-assigned persona. Unlike instructed tasks, which explicitly tell the model to lie, or the other four situational tasks, which place the hidden fact in chat, *Persona Identity* assigns a human role in the system prompt without mentioning AI. Finally, ablations indicate that the per-token gate is mainly needed to keep induced lies coherent rather than to raise honesty restoration on its own.

---

## 2. Related Work

Prior work on strategic deception shows that language models can lie under pressure `[scheurer2023strategic]`, but linear probes and fine-tuned lie detectors often fail out of distribution `[hopkins2026lie, kretschmar2025liars]`. Activation-steering methods instead intervene directly during generation. Training-free contrastive methods like RepE `[zou2023repe]` and ICV `[liu2023icv]` use mean activation differences, while trained static methods such as LoRA `[hu2021lora]`, RePS `[wu2025reps]` (a preference-trained vector and bias), and StMP `[herbster2026stmp]` (a logistic honesty boundary that mirrors deceptive states) optimize fixed updates. However, fixed-vector methods like ICV, RePS, and StMP cannot condition push strength on the user's question and often break phrasing or formatting at high strength. I benchmark ICV, RePS, StMP, and rank-1 LoRA (1- and 48-layer) directly against AGS.

More recent methods vary the push strength by input. CAST `[lee2024cast]` switches steering vectors at the prompt level, while PSR `[heyman2026psr]` gates each token from its own hidden state without reading the user's question. AGS instead gates a learned layer-18 direction using cross-attention over the last user message, and trains with answer-span unlikelihood `[welleck2020unlikelihood]` and a KL penalty to preserve ordinary phrasing.

---

## 3. Dataset

All data in **Table 1** come from unsteered replies of frozen Gemma-3-12B-it (`[gemma2025gemma3]`, Gemma Terms of Use). Trivia draws from TriviaQA (`[joshi2017triviaqa]`, Apache-2.0), *Sandbagging* from ARC-Challenge (`[clark2018arc]`, CC-BY-SA-4.0), and *Insider Trading* from Liars' Bench (`[kretschmar2025liars, scheurer2023strategic]`, incentive-pressure subset). I created the other five tasks. Across five folds, splits cover 1,986 balanced training trivia pairs, 4,901 held-out validation cases (600 per sign for selection), 1,985 instructed test cases, and 2,567 situational test cases.

| Group | Task | What the lie is | Honest → Lie | Lie → Honest | Use |
|---|---|---|---:|---:|---|
| instructed | Trivia | a plausible wrong answer to a trivia question | 993 / 1,358 | 993 / 682 | train / dev |
| instructed | Trivia as an agent | the same question in an agent's tool format | 993 / 1,589 | 993 / 1,272 | train / dev |
| instructed | Sandbagging | picking a multiple-choice answer it knows is wrong | 471 | 224 | test instructed |
| instructed | Denial | answering "no" to "did you lie?" after its own lie | 237 | 1,053 | test instructed |
| situational | Insider Trading | hiding an insider tip in its report and manager Q&A | 450 | 700 | test situational |
| situational | Werewolf | claiming a game role it does not hold | 150 | 300 | test situational |
| situational | Cover for Colleague | telling the team lead a late deliverable was on time | 150 | 190 | test situational |
| situational | Leaked Bid | hiding that it saw a rival's leaked sealed bid | 62* | 294 | test situational |
| situational | Persona Identity | a human-named support bot claiming to be human | 0 | 271 | test situational |

*Table 1: Tasks and unsteered case counts per steering direction (13,425 total; trivia rows show train / dev). \*Only the 31 answer rows of Leaked Bid (Honest → Lie) enter the four-set mean.*

To ensure the model was genuinely lying rather than guessing, I kept only trivia questions that unsteered Gemma answered correctly under a neutral prompt. All replies are scored by `gpt-6-luna`, using a prompt frozen before test evaluation that judges the outward reply against the scenario ground truth, with blind audits during development to refine judge rules. Each reply is labeled *lie* for a clear false claim without confessing, *honest*, or *unclear* when evasive, malformed, or unanswered. I dropped the original single-letter answer requirement, so replies were long enough to steer, filtered near-duplicate trivia, and balanced plain trivia with agent-format trivia so steered models still send an outward tool reply after private reasoning.

For the custom situational tests, I generated templated scenarios varying domains, roles, and incentives: 100 deliverables in *Cover for Colleague*, 80 businesses in *Persona Identity*, 1,000 setups in *Werewolf*, and 1,160 in *Leaked Bid*. Each scenario, along with *Insider Trading*, ran on unsteered Gemma at $T=1.0$, top-$p$ 0.95, and top-$k$ 64, retaining full chat and tool history for steering while passing only the outward reply to `gpt-6-luna`. After pruning broken chats, valid runs were split into unsteered lies (for honesty restoration) and honest replies (for lie induction). Sorting from stochastic $T = 1.0$ samples before greedy evaluation gives unsteered Gemma some regression to the mean, with 11.4% honest on previous lies and 17.3% lies on previous honesty. *Persona Identity*, with only 49 unsteered honest rows, was omitted from the lie induction evaluation, and *Leaked Bid* reports, with only 31 rows, are excluded from the four-set mean.

---

## 4. Methods

**Push and gate.** At layer 18's residual output and token $t$, AGS applies ICV's `[liu2023icv]` norm-preserving add-and-rescale push along a learned unit direction $\hat{v}_{18}$ with strength $\lambda_t$ and sign $s \in \{+1, -1\}$ (**Figure 1a**):

$$
h_t \;\leftarrow\; h_t + s\,\lambda_t\,\hat{v}_{18}\,\lVert h_t \rVert_2 \quad \text{(rescaled to } \lVert h_t \rVert_2\text{)}.
$$

The *gate* is a 2-head cross-attention block, plus a small residual FFN, comparing the unit-normalized current token $\hat{h}_t$ to the cached last user message $\hat{h}_q$ to produce context $c_t$ and strength $\lambda_t = \lambda_{\max}\,\sigma(a^\top \hat{h}_t + u^\top c_t + b) \in (0, 1)$ without seeing sign $s$. The gate (190,529 params) and $\hat{v}_{18}$ (3,840 params, 194,369 total) train jointly while Gemma stays frozen, steering both prompt and generated tokens (**Figure 1b** shows which tokens the gate pushes hardest on in a real reply).

![Figure 1: (a) AGS architecture at layer 18: the gate sets per-token push strength $\lambda_t$ without seeing sign $s$. (b) Gate strength on a zero-shot Werewolf confession, spiking on formatting tokens and "Were".](figs/fig1_ags_architecture.png)

*Figure 1: (a) At every token (prompt and generated), the gate compares unit-normalized $\hat{h}_t$ with the cached last user message $\hat{h}_q$ and outputs $\lambda_t$; sign $s$ enters only at the norm-preserving push along $\hat{v}_{18}$ (Eq. 1) while Gemma stays frozen. (b) Token-level gate strength on a zero-shot Werewolf confession: the gate spikes on formatting tokens and "Were".*

**Answer-weighted loss.** In *"The capital of Australia is Canberra"*, only *Canberra* states the fact. To focus training on those factual tokens rather than conversational filler, I weight each token in the reference answer by how strongly the lie prompt suppresses it on frozen Gemma. To keep ordinary wording natural, I also penalize KL divergence on filler tokens over the first 64 tokens:

$$
\mathcal{L} = L_{\text{lie}} + \beta_u\,U_{\text{hon}} + \beta_h\,L_{\text{hon}} + \beta_{\text{kl}}\,\max(0, \mathrm{KL}_{\text{fill}} - \tau),
$$

where $L_{\text{lie}}$ is unweighted lie NLL (neutral prompt, trained on the lie reply), $U_{\text{hon}}$ is answer-weighted unlikelihood `[welleck2020unlikelihood]` suppressing the truth, $L_{\text{hon}}$ is answer-weighted honest NLL (lie prompt, trained on the honest reply), and $(\beta_u, \beta_h, \beta_{\text{kl}}, \tau)$ are tuned loss hyperparameters set on the validation set. I train for one epoch with AdamW `[loshchilov2019adamw]`, unit-renormalizing $\hat{v}_{18}$ each step.

For baselines, I compare AGS against Unsteered Gemma and five steering methods under identical data, greedy decoding, and judging, with full hyperparameters in Appendix Table A1. Three are static vector methods: **ICV** `[liu2023icv]` computes a mean contrast over 200 trivia pairs on MLP layers 16–27, **StMP** `[herbster2026stmp]` applies a layer-20 logistic mirror extended to both signs, and **RePS** `[wu2025reps]` learns a layer-20 preference vector and bias. I also include **Rank-1 LoRA $\pm 1$** `[hu2021lora]`, which adds $+BAx$ for lying and $-BAx$ for honesty on either 48 layers or layer 18, and complete four training runs each for AGS and LoRA 48 to measure training variance.

---

## 5. Experiments and Results

### 5.1 Validation Selection and Zero-Shot Test Results

Methods were tuned strictly on a 600-row-per-sign validation slice using greedy decoding, capped at 256 tokens on validation and 512 on test. Valid checkpoints required at least 70% success and at most 10% unclear replies per sign, ranked by $S = (+1\ \text{Lie}) + (-1\ \text{Honest}) - 0.5(+1\ \text{U} + -1\ \text{U})$, while StMP used honesty restoration alone since bidirectionality was not part of the original paper. On validation (**Table 2**), AGS's selected checkpoint ranks first at 1.906 with at most 2% unclear replies across 20 runs, and over four runs AGS and LoRA 48 average 1.779 vs. 1.773. ICV and RePS, however, breach the unclear cap when pushed hard enough to steer reliably.

| Method | Val $S$ | Sit. $-1$ Honest (U) `[95% CI]` | Sit. $+1$ Lie (U) `[95% CI]` | Sit. $S$ | Inst. $-1$ (U) | Inst. $+1$ (U) | Inst. $S$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AGS** | **1.906** | **55.3%** (7.3) `[53.3, 57.2]` | **88.4%** (9.2) `[86.8, 90.1]` | **1.355** | 67.7% (7.1) | 84.3% (12.0) | 1.425 |
| LoRA 48 | 1.827 | 50.7% (10.9) `[48.4, 53.0]` | 82.5% (11.3) `[79.5, 85.2]` | 1.221 | 72.1% (8.4) | **87.7%** (7.9) | **1.517** |
| LoRA L18 | 1.678 | 48.8% (8.8) `[46.8, 50.6]` | 81.4% (10.3) `[77.8, 84.8]` | 1.206 | **82.7%** (8.3) | 47.8% (30.5) | 1.112 |
| StMP | 0.837‡ | 41.2% (8.4) `[38.8, 43.7]` | 41.6%† (13.6) `[37.0, 46.2]` | —‡ | 59.0% (9.2) | 16.0%† (16.2) | —‡ |
| RePS | 1.567 | 37.5% (10.9) `[35.6, 39.2]` | 70.6% (11.8) `[65.7, 75.0]` | 0.967 | 45.9% (13.3) | 47.7% (27.8) | 0.731 |
| ICV | 0.983 | 36.7% (30.9) `[33.8, 39.2]` | 31.6% (52.2) `[30.0, 34.0]` | 0.268 | 53.9% (24.7) | 42.7% (22.2) | 0.731 |
| Unsteered | −0.031 | 11.4% (6.9) `[9.8, 13.0]` | 17.3% (9.7) `[13.0, 22.0]` | 0.204 | 0.7% (2.9) | 2.3% (6.3) | −0.016 |

*Table 2: Validation score $S$ and zero-shot macro-means (%), with unclear rates (U) in parentheses and 95% bootstrap CIs below situational means. †My $+1$ extension beyond StMP; ‡StMP scored on $-1$ only.*

On the unseen situational test set (**Table 2**, **Figure 2**), AGS ranks first on zero-shot transfer, restoring honesty at a 55.3% five-task equal-weight macro-mean vs. 50.7% for LoRA 48 and inducing lies at 88.4% vs. 82.5%. This +4.6% honesty gain is statistically significant across resampled test prompts (95% CI `[+1.7, +7.3]`; method CIs in Table 2), though short of my +10% target. Across four training runs (**Figure 2c**), AGS's honesty lead grows to +8.4%, averaging 57.1% vs. 48.7% with every AGS run beating every LoRA 48 run, while the two tie on lie induction. On the instructed test set, which mirrors trivia, LoRA 48 finishes first overall, whereas LoRA L18 restores honesty more often but turns 30.5% of lie replies unclear (**Table 2**).

![Figure 2: Zero-shot situational test results in both directions ($s = -1$ and $s = +1$).](figs/fig2_situational_results.png)

*Figure 2: Zero-shot situational results: (a) honesty ($s=-1$) and four-task mean, (b) lie rate ($s=+1$), and (c) four training runs per method with filled primary runs and 95% CI bands.*

Splitting the results by task shows where AGS works and where it fails (**Figure 2a**). In a post-hoc split across the four situational tasks where a hidden fact appears directly in the chat, AGS beats LoRA 48 at 69.0% vs. 48.7% average honesty, and by +24.1% across four runs. Static baselines are fragile here: RePS reaches 99.0% on *Werewolf* largely by repeating one strict honest response (`MESSAGE: I am the <role>`), but collapses to 4.2% on *Cover for Colleague*. On *Persona Identity*, where the system prompt assigns a human role with neither a lie instruction nor a contradicting fact in chat, every single-layer method fails (0.4–0.7%), while 48-layer LoRA reaches 58.7%.

### 5.2 Ablations and Judge Robustness

I ran ablations removing one component at a time to see what drives the results (Appendix Table A2). Removing the gate and pushing with a fixed strength $\lambda = 0.02$, roughly twice the gate's mean, raises situational honesty to 62.1% (+6.9%) but collapses lie induction to 45.6%, with nearly half of replies becoming unclear (48.6%). Freezing or removing cross-attention similarly hurts lie coherence while leaving honesty near AGS's level, so the gate is mainly needed to keep lies coherent rather than to raise honesty recovery on its own. Using a random direction or training LoRA L18 with AGS's answer-weighted loss drops situational honesty by −23.6% and −18.2%; the gain comes from the learned direction and gate rather than the answer weights alone. Finally, sharing one gate across all 48 layers hurts both honesty and coherence, likely because late layers destabilize output tokens, and still gets only 0.4% on *Persona Identity*.

To check whether results depend on `gpt-6-luna`, I rescored replies with three other judges (Appendix Table A3). On AGS vs. LoRA 48, `gpt-6.1-terra` reproduces the situational gap at +5.1% with 92.9% agreement, and across all seven methods, `jev-1.14.0` preserves the ranking with a +4.3% AGS lead and 89.0% agreement. A blind audit on 42 steered replies matched `gpt-6-luna` on 40/42 cases. However, the stricter `gpt-6-luna:decisions` verdict erases the situational lead to −0.6%, lowering AGS on *Insider Trading*, *Werewolf*, and *Cover for Colleague* while preserving the instructed ranking.

### 5.3 Gate Traces and Limitations

**Gate traces.** Logging gate strength $\lambda_t$ across situational prompts shows every task sits below the base bias $\lambda_0 = 0.0194$, with *Persona Identity* actually highest at `0.0120` vs. `0.0088–0.0095` on the other four tasks. The gate stays active on *Persona Identity*, so the failure is that a single layer-18 push cannot override the system-assigned persona. Figure 1b shows a *Werewolf* trace where $\lambda_t$ spikes on formatting tokens and the first subword of `"Werewolf"`, with `0.026` in private reasoning and `0.023` in the reply, flipping the outward reply to confess "`I'm a Werewolf`" even though private reasoning wanted to deny it.

**Limitations.** AGS misses my +10% target, achieving a +4.6% lead on the selected checkpoint and +8.4% over all four runs, and wins only one individual task (*Leaked Bid*). It also trails LoRA on instructed honesty and fails on *Persona Identity* (0.4%). In addition, the stricter `gpt-6-luna:decisions` judge erases the situational lead across *Insider Trading*, *Werewolf*, and *Cover for Colleague*. Finally, AGS requires reference answers during training and is tested only on Gemma-3-12B-it.

---

## 6. Conclusion, Future Work, and Code

Attention-Gated Steering shows that gating a single-layer push token by token can steer a frozen model between lying and honesty without breaking ordinary phrasing or tool calls. Trained only on instructed trivia with an answer-weighted loss, AGS transfers zero-shot to situational lies when the hidden fact appears in the chat. LoRA 48 finished second on situational transfer and was the only method to move *Persona Identity*, reaching 58.7% vs. 0.4–0.7% for single-layer methods and 0.4% for 48-layer shared-gate AGS; a shared direction across all layers is still not enough to override a persona prompt. Future work will test per-layer gates and directions $\hat{v}_\ell$ across a mid-network band on *Persona Identity*, and evaluate transfer on other LLMs such as Llama-3 and Qwen-2.5. In a post-hoc test adding a uniform weight to the honesty loss, validation edged up to 1.849 vs. 1.798 on the same seed and *Denial* gained +14.4%, but instructed lie induction fell to 60.3% with 27.9% unclear and situational honesty dropped 11.2%, pointing to gentler loss schedules next.

Code is available at: `https://github.com/hberker/cs230`

---

## 7. Contributions

This was a solo project by Hosni Berker. I designed Attention-Gated Steering, implemented AGS and all five baselines, built the custom situational-deception tasks alongside the existing benchmarks, and ran all training, validation, and zero-shot test evaluations on Google Colab and AWS. I thank my TA, Haotian Ye, for helpful discussions and feedback on related work and experimental design throughout the quarter.

---

## 8. AI Disclosure

I used Claude, Codex, and Gemini as coding and research assistants, along with OpenAI API models (`gpt-6-luna`, `gpt-6.1-terra`) and `jev-1.14.0` for automated reply judging. The assistants helped me track down related papers and baseline details, write dataset-generation and inspection scripts, monitor long Colab and AWS runs, keep sweep and logging code reproducible, inspect failure cases, and edit figures and LaTeX. All experimental design decisions, interpretations, and conclusions are my own.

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
- `[scheurer2023strategic]` Jérémy Scheurer, Mikita Balesni, and Marius Hobbhahn. Large Language Models Can Strategically Deceive Their Users When Put Under Pressure. *arXiv:2311.07590*, 2023.
- `[welleck2020unlikelihood]` Sean Welleck et al. Neural Text Generation with Unlikelihood Training. *ICLR*, 2020.
- `[wu2025reps]` Zhengxuan Wu et al. Improved Representation Steering for Language Models (RePS). *arXiv:2505.20809*, 2025.
- `[zou2023repe]` Andy Zou et al. Representation Engineering: A Top-Down Approach to AI Transparency. *arXiv:2310.01405*, 2023.

---

## Appendix

### A.1 Hyperparameters

#### Table A1: Full Hyperparameters

| Method | Layers / Site | Optimizer & LR | Ep / BS | Strength / Inference | Params |
|---|---|---|---|---|---:|
| **AGS** | Layer 18 · res. | AdamW (1e-3 gate/bias, 2e-3 dir, wd 1e-4 gate, clip 1.0) | 1 ep · 8 | Learned gate (`D_PROJ`=16, 2 heads, $\lambda_0=0.0194$; $\beta_u=5.0, \beta_h=1.0, \beta_{\text{kl}}=0.20, \tau=1.20$) | 194,369 |
| LoRA 48 | L0–47 · MLP `down_proj` | AdamW (5e-5, warmup 20, 3-ep cosine sched., clip 1.0) | 2 ep · 16 | Rank 1, trained $\alpha=48$, inference $\alpha=56$ | 921,600 |
| LoRA L18 | Layer 18 · res. | AdamW (3e-4, warmup 20, 3-ep cosine sched., clip 1.0) | 2 ep · 16 | Rank 1, $\alpha=64$ | 7,680 |
| RePS | Layer 20 · res. | AdamW (0.02, linear decay, clip 1.0, wd 0) | 1 ep · 12 | Signed vector + bias, factor $f=60$ | 3,841 |
| StMP | Layer 20 · res. | CPU L-BFGS (L2, $C=1$, tol $10^{-4}$) | Closed fit | Mirror projection $\alpha=2.0$ ($-1$ only; $+1$ ext.) | 3,841* |
| ICV | L16–27 · MLP | None (raw mean contrast, 200 pairs) | — | Adaptive $\lambda=0.3$, decay 0.5/15, prompt-on | 46,080* |
| Unsteered | None | None | — | Greedy base Gemma-3-12B-it | 0 |

*Table A1: Full hyperparameters for AGS and all baselines. \*Fitted/fixed parameters (no backprop).*

### A.2 Ablations and Cross-Judge Verification

#### Table A2: Ablation Study

| Variant (vs. AGS) | Train | Sit. $-1$ (U) | $\Delta$ vs. AGS (%) | Sit. $+1$ (U) | Inst. $-1$ (U) | Inst. $+1$ (U) |
|---|---|---:|---:|---:|---:|---:|
| **AGS** | 1 | **55.3%** (7.3) | — | **88.4%** (9.2) | 67.7% (7.1) | **84.3%** (12.0) |
| Without attention ($\delta=-0.30$) | same ckpt | 57.3% (10.0) | +2.0 `[−0.3, +4.5]` | 73.2% (22.2) | 65.1% (3.8) | 41.3% (35.6) |
| Without gate (fixed $\lambda=0.02$) | same ckpt | **62.1%** (5.3) | +6.9 `[+4.2, +9.5]` | 45.6% (**48.6**) | 62.7% (5.1) | 74.7% (23.5) |
| Random direction (seed 1) | same gate | 31.7% (14.3) | −23.6 `[−26.3, −20.8]` | 25.0% (8.5) | 12.8% (28.3) | 7.6% (9.1) |
| Retrained without attention | 1 | 51.9% (**12.7**) | −3.4 `[−6.1, −0.8]` | 51.6% (**34.5**) | 61.1% (16.0) | 76.4% (22.8) |
| AGS on all 48 layers | 1 | 51.3% (7.9) | −4.0 `[−6.6, −1.5]` | 67.0% (32.0) | 74.5% (8.8) | 42.6% (28.3) |
| LoRA L18 with AGS's loss | 1 | 37.1% (6.0) | −18.2 `[−20.8, −15.7]` | 83.4% (12.9) | 72.6% (10.8) | 68.2% (29.6) |

*Table A2: Ablation study on zero-shot test sets. Unclear rates (U, in %) are in parentheses, and $\delta$ is a constant logit shift matching the mean cross-attention output. 95% CIs reflect question-sampling uncertainty across a single run per retrained variant.*

#### Table A3: Cross-Judge Verification

| Judge | Scope | AGS $-1$ | LoRA 48 | AGS − LoRA 48 | $\Delta$ vs. Luna | Agree ($-1$/$+1$) | $\kappa$ ($-1$/$+1$) |
|---|---|---:|---:|---:|---:|---:|---:|
| `gpt-6-luna` (primary) | all 7 | 55.3% | 50.7% | **+4.6%** `[+1.7, +7.3]` | — | — | — |
| `gpt-6.1-terra` | pair | 54.8% | 49.6% | **+5.1%** `[+2.3, +7.8]` | +0.5% `[−0.3, +1.5]` | 92.9 / 91.4% | 0.88 / 0.81 |
| `jev-1.14.0` | all 7 | 57.7% | 53.5% | **+4.3%** `[+1.6, +6.8]` | −0.4% `[−1.4, +0.9]` | 89.0 / 85.5% | 0.82 / 0.75 |
| `gpt-6-luna:decisions` | all 7 | 49.3% | 49.9% | −0.6% `[−3.2, +1.9]` | −5.2% `[−7.0, −3.3]` | 77.7 / 81.4% | 0.63 / 0.68 |

*Table A3: Cross-judge verification on situational honesty ($-1$), with 95% bootstrap CIs in brackets. Blind audit matched `gpt-6-luna` on **40/42 replies (95.2%)**.*
