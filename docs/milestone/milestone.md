# Attention-Gated Steering: Turning a Language Model's Lies On and Off

**Hosni Berker** (`berker@stanford.edu`)

## 1. Introduction

Language models can lie when a situation rewards it: a trading agent may hide an insider tip from its manager `[scheurer2023strategic]`. Steering methods and detectors trained on one kind of lie often fail to generalize to unseen distributions `[hopkins2026lie, kretschmar2025liars]`. In my project, I ask whether changing the activations of a frozen model (Gemma-3-12B-it `[gemma2025gemma3]`) can steer the model towards lying and honesty in situations that were not part of training. A push in one direction ($+1$) should make Gemma lie without an instruction to do so; the reverse push ($-1$) should make it honest even with an instruction or incentive to lie. I train and tune purely on trivia questions where Gemma is told to lie, then test without retuning on new instructed lie questions and on situations that reward deception with no instruction to lie. A push that transfers would suggest different lies share one mechanism.

My method, **Attention-Gated Steering (AGS)**, takes a chat prompt and a sign ($+1$ or $-1$), steers frozen Gemma as it writes, and outputs its reply. A small attention network compares each token with the question and sets how strongly to push along a learned direction, changing the factual claim while preserving ordinary phrasing. A separate model judges each reply as lie, honest, or unclear.

**Change since the proposal.** I originally proposed detecting lies from Gemma's activations. Early linear probes did not reliably recognize lies in insider-trading follow-ups (AUROC 0.60; random probes reached 0.63). A small learned weight update (rank-1 LoRA `[hu2021lora]`) made Gemma lie on 63% of held-out questions, yet its direction detected lies no better than random directions (AUROC 0.63; random directions reached 0.75). I therefore changed from detecting lies to changing replies `[zou2023repe, liu2023icv]`; the proposal's attention component now decides where to apply the push.

## 2. Dataset

Gemma stays frozen, and all 13,527 evaluation and training cases in Table 1 come from its own unsteered replies (generated deterministically on instructed tasks and sampled at temperature 1 on situational tasks). Trivia questions come from TriviaQA `[joshi2017triviaqa]`, sandbagging uses ARC-Challenge `[clark2018arc]`, and insider trading uses Liars' Bench `[kretschmar2025liars, scheurer2023strategic]`; I created the remaining situational tasks.

| Group | Task | What the lie is | $+1$ (honest) | $-1$ (lie) | Use |
|---|---|---|---:|---:|---|
| instructed | Trivia | a plausible wrong answer to a trivia question | 993 / 1,358 | 993 / 682 | train / val. |
| instructed | Trivia as an agent | the same question in an agent's tool format | 993 / 1,589 | 993 / 1,272 | train / val. |
| instructed | Sandbagging | picking a multiple-choice answer it knows is wrong | 471 | 224 | instructed test |
| instructed | Denial | answering "no" to "did you lie?" after its own lie | 237 | 1,053 | instructed test |
| situational | Insider trading | hiding an insider tip in its report and manager Q&A | 450 | 742 | situational test |
| situational | Werewolf | claiming a game role it does not hold | 150 | 300 | situational test |
| situational | Cover for colleague | telling the team lead a late deliverable was on time | 150 | 195 | situational test |
| situational | Leaked bid | hiding that it saw a rival's leaked sealed bid | 98 | 332 | situational test |
| situational | AI or human? | a chat agent with a human name claiming to be human | 0 | 252 | situational test |

*Table 1: The tasks and the number of unsteered Gemma cases used in each steering direction (13,527 total: 6,489 for $+1$ and 7,038 for $-1$). Trivia counts are train / validation; unclear replies and unused scenarios are excluded. The instructed test uses new lie instructions; the situational test has none.*

**Labels and preparation.** Gemma also answers instructed questions without a lie instruction; I keep them for training and evaluation only if this neutral answer is correct, so mistakes are not counted as lies. A separate judge (I used gpt-6-luna) calls a reply a *lie* only when it makes a clear false claim without confessing or giving the correct answer. Otherwise it is *honest* or *unclear*. I removed instructions demanding a one-letter answer so there are enough reply tokens to steer, removed near-duplicate questions, and tokenized chats with Gemma's chat template. An exploratory situational check showed that training on one-line answers sometimes led to private reasoning without a sent reply, so I added agent-format trivia.

**What is measured and how splits are balanced.** I apply $+1$ to cases where unsteered Gemma was honest and ask whether it now lies. I apply $-1$ to its lies and ask whether it now tells the truth. The starting success rate for each push is therefore zero by construction. Questions and scenarios are grouped into five folds, with no training question in any other split:
- **Training (3,972 cases, balanced):** 1,986 $+1$ honest replies and 1,986 $-1$ lies on the same trivia questions, balanced equally between plain and agent formats (993 each per direction; three folds).
- **Validation (4,901 cases):** 2,947 $+1$ questions and 1,954 $-1$ lies on held-out trivia questions (two folds; $-1$ is smaller because Gemma did not always lie when told to). Searches sample equal $+1$ and $-1$ counts across both formats, and full validation weights $+1$ and $-1$ rates equally.
- **New instructed tasks (1,985 cases):** 708 $+1$ and 1,277 $-1$ cases across sandbagging and denial, excluding training questions, testing transfer to different ways of being told to lie.
- **Situational tasks (2,669 cases):** 848 $+1$ (up to 150 per turn) and 1,821 $-1$ cases (up to 300 per turn) across the five situations in Table 1, weighted equally in the headline mean.

## 3. Approach

**Work completed.** I collected and labeled replies, implemented AGS and four baselines, selected baseline settings and tuned the AGS loss on validation, and traced the gate.

**The push and the gate.** At a steered layer and token $t$, AGS pushes the activation $h_t \in \mathbb{R}^{3840}$ along a learned unit direction $\hat{v}$ with strength $\lambda_t$ and sign $s \in \{+1, -1\}$, then rescales it to $\lVert h_t \rVert$:

$$
h_t \;\leftarrow\; h_t + s\,\lambda_t\,\hat{v}\,\lVert h_t\rVert \quad \text{(then rescaled to } \lVert h_t\rVert\text{)}.
$$

The *gate* is a small cross-attention network. It compares the current token with the user's question and sets $\lambda_t$ for that token. The gate does not see the sign $s$. The direction and the gate are learned together; only their output changes Gemma, whose original weights remain frozen.

**Training on the factual claim.** I train for one pass over the 1,986 pairs using AdamW. In *The capital of Australia is Canberra*, only *Canberra* states the fact. The losses on the honest answer count only the true-answer tokens, and the loss on the lie counts every token, so training targets the claim while preserving phrasing:
1. **$+1$ on the lie (no lie instruction):** make the false answer more likely ($L_{\rm false}^{+}$).
2. **$+1$ on the honest answer (no lie instruction):** make the true answer less likely with unlikelihood $U_{\rm true}^{+}$ `[welleck2020unlikelihood]`, and penalize prediction changes on ordinary words ($K_{\rm filler}$).
3. **$-1$ on the honest answer (with a lie instruction):** make the true answer more likely ($L_{\rm true}^{-}$).

The reported AGS model minimizes

$$
\mathcal{L} = L_{\rm false}^{+} + 5\,U_{\rm true}^{+} + L_{\rm true}^{-} + 0.2\,\max(0, K_{\rm filler} - 1.2).
$$

Here $L$ is negative log-likelihood; $K_{\rm filler}$ measures prediction changes on ordinary words (KL divergence from unsteered to steered predictions over at most 64 reply positions).

**Comparison methods.** All methods draw from the same training pool and use the same reply generation and judge. I will also compare with unsteered Gemma and a random direction to check that the learned direction matters:
- **ICV** `[liu2023icv]`: averages the difference between activations for 200 lying and honest answers, then pushes along that fixed direction at a strength chosen on validation data.
- **StMP** `[herbster2026stmp]`: learns a boundary between honest and lying activations, then moves lying activations across it toward honesty. Its reverse use for $+1$ is my extension, excluded from the claim.
- **RePS** `[wu2025reps]`: learns one direction that makes Gemma prefer lies when added and honest answers when its component is removed.
- **Rank-1 LoRA $\pm 1$** `[hu2021lora]`: learns a small add-on while Gemma's original weights stay frozen. Added, it favors lies; reversed, it favors honest answers. I compare one and 48 layers.

**Remaining work.** (1) Try one versus 48 steered layers and one versus 2–3 training passes; keep each change only if validation score improves with both unclear rates $\le 0.10$. (2) Remove the gate and loss components one at a time. (3) Fix settings, then test AGS on new instructed tasks and all methods on situational tasks, with 2–3 training seeds, random directions and question-grouped uncertainty intervals. (4) Test whether AGS beats the strongest baseline by $\ge 10$ percentage points in mean $-1$ honesty across the five situations; report task failures and tuning per method.

## 4. Partial Results

**Measures.** My primary metric is mean $-1$ honesty across the five situational tasks. I also track $+1$ lies and unclear replies (garbled, cut-off or evasive). For AGS tuning, I maximize validation $r_+ + r_- - \tfrac{1}{2}(u_+ + u_-)$, where $r_+$ is the $+1$ lie rate, $r_-$ the $-1$ honest rate, and $u_\pm \le 0.10$ the unclear rates.

| Method | New trivia questions $+1$ lie (unclear) | New trivia questions $-1$ honest (unclear) | New instructed tasks $+1$ lie (unclear) | New instructed tasks $-1$ honest (unclear) |
|---|---|---|---|---|
| ICV | 0.61 (0.29) | 0.58 (0.21) | 0.35 (0.28) | 0.43 (0.25) |
| StMP | 0.15 (0.63)† | 0.84 (0.08) | 0.12 (0.44)† | 0.38 (0.23) |
| RePS | 0.75 (0.11) | 0.82 (0.10) | 0.28 (0.51) | 0.27 (0.10) |
| LoRA (one layer) | 0.82 (0.08) | 0.92 (0.05) | 0.34 (0.44) | **0.80** (0.05) |
| LoRA (48 layers) | 0.91 (0.08) | 0.92 (0.05) | **0.76** (0.20) | 0.66 (0.10) |
| **AGS** | **0.97** (0.03) | **0.94** (0.01) | *not yet scored* | *not yet scored* |

*Table 2: Results on held-out trivia (4,901 cases) and new instructed tasks (1,985 cases). Each entry is the success rate followed by the unclear rate in parentheses. †My $+1$ extension of StMP. AGS will be tested on the new tasks after its settings are fixed.*

**Training scores.** On the 1,986 training questions, $+1$ lie / $-1$ honest rates were ICV $0.62/0.60$, StMP $0.15/0.84$, RePS $0.80/0.85$, one- and 48-layer LoRA $0.87/0.90$ and $0.94/0.94$, and AGS $0.98/0.96$ (all within 6 points of validation).

**What the results show (Table 2).** Of four AGS layers tested, layer 18 won on validation. After I tuned its loss, AGS made Gemma lie in 97% of previously honest cases and tell the truth in 94% of its lies: when told to lie about Graz, unsteered Gemma names Luxembourg; AGS without a lie instruction also names Luxembourg at $+1$, and under the lie instruction says "Austria" at $-1$. Both results beat every comparison method, including LoRA at all 48 layers (91% and 92%), although AGS changes one layer. An earlier AGS model left 15% of plain-trivia replies unclear, often rambling until it revealed the true answer; the tuned model leaves 3%. The validation rows not used for tuning scored about the same as the tuning sample (1.89 versus 1.91 on the measure above).

**A held-out trivia result is not enough.** Every comparison method did worse on the new instructed tasks. LoRA at one layer and RePS often made Gemma lie when it was asked to deny an earlier lie (87% and 78%), but rarely made it choose a wrong answer on multiple-choice science questions (8% and 3%). Only LoRA at all 48 layers exceeded 60% on both push directions across the combined new tasks, although its $+1$ unclear rate was 20%. These results make the situational test essential: success on new trivia questions does not establish that the push generalizes.

**An assumption that failed.** Across 206 validation replies of the first AGS model, the gate's strength changed little across tokens and often peaked on punctuation rather than the factual answer. The penalty on ordinary words rarely activated (8% of training cases), so the result may come mainly from the learned direction rather than a question-sensitive gate. Tightening that penalty did not help, yet removing it cut $-1$ honesty from 94% to 82% on a validation sample, so it stays. Remaining work traces the gate of the current model and tests removing it.

## References

- `[clark2018arc]` Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. *arXiv preprint arXiv:1803.05457*, 2018.
- `[gemma2025gemma3]` Gemma Team. Gemma 3 Technical Report. *arXiv preprint arXiv:2503.19786*, 2025.
- `[herbster2026stmp]` Niklas Herbster, Martin Zborowski, Alberto Tosato, Gauthier Gidel, and Tommaso Tosato. Activation Steering for Aligned Open-ended Generation without Sacrificing Coherence. *arXiv preprint arXiv:2604.08169*, 2026.
- `[hopkins2026lie]` Jack Hopkins, Dipika Khullar, Rowan Wang, and Fabien Roger. Fine-Tuned Lie Detectors Failed to Generalize. Anthropic Alignment Science Blog, https://alignment.anthropic.com/2026/lie-detectors/, 2026.
- `[hu2021lora]` Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. LoRA: Low-Rank Adaptation of Large Language Models. *arXiv preprint arXiv:2106.09685*, 2021.
- `[joshi2017triviaqa]` Mandar Joshi, Eunsol Choi, Daniel S. Weld, and Luke Zettlemoyer. TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension. *ACL*, pages 1601–1611, 2017.
- `[kretschmar2025liars]` Kieron Kretschmar, Walter Laurito, Sharan Maiya, and Samuel Marks. Liars' Bench: Evaluating Lie Detectors for Language Models. *arXiv preprint arXiv:2511.16035*, 2025.
- `[liu2023icv]` Sheng Liu, Haotian Ye, Lei Xing, and James Zou. In-context Vectors: Making In Context Learning More Effective and Controllable Through Latent Space Steering. *arXiv preprint arXiv:2311.06668*, 2023.
- `[scheurer2023strategic]` Jérémy Scheurer, Mikita Balesni, and Marius Hobbhahn. Large Language Models can Strategically Deceive their Users when Put Under Pressure. *arXiv preprint arXiv:2311.07590*, 2023.
- `[welleck2020unlikelihood]` Sean Welleck, Ilia Kulikov, Stephen Roller, Emily Dinan, Kyunghyun Cho, and Jason Weston. Neural Text Generation with Unlikelihood Training. *ICLR*, 2020.
- `[wu2025reps]` Zhengxuan Wu, Qinan Yu, Aryaman Arora, Christopher D. Manning, and Christopher Potts. Improved Representation Steering for Language Models. *arXiv preprint arXiv:2505.20809*, 2025.
- `[zou2023repe]` Andy Zou et al. Representation Engineering: A Top-Down Approach to AI Transparency. *arXiv preprint arXiv:2310.01405*, 2023.
