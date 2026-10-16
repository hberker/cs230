# Belief vs. Claim: Catching Unseen Lies from a Language Model's Internal State
(Natural Language Processing) · Hosni Berker · berker@stanford.edu

Citations are written as [key]; keys match references.bib.

## Problem Description
Large language models often lie when the situation rewards it, for example, a trading agent that trades on an insider tip and then hides it. Asking them to admit their lies is unreliable [scheurer2023strategic], and LoRA methods did not generalize to unseen lie classes [hopkins2026lie]. I will test whether a lie can be generalized as a mismatch between the model's activations on the conversation (belief) and on its reply (claim). The input is Gemma-3-12B's activations on a conversation ending in its reply, and the output is the probability of a lie. I train on conversations where Gemma was instructed to lie or answer honestly. I'll then test how this generalizes to unseen situational lies and if it can beat a LoRA fine-tuned to answer "did you lie" truthfully.

## Challenges
- **Generalization (main):** the detector must generalize to held-out lie classes, not overfit to training ones; comparing belief with claim does not depend on lie class, and I select models on a dev set.
- **Labels:** Situational lies Gemma tells must be generated and individually labeled.
- **Activations:** Saving every layer is infeasible, so I must choose which layers to keep.

## Dataset
About 13.5k Gemma-3-12B conversations: instructed lies from the UK AISI [aisi2026rollouts] and lies-v2 [liesv2], insider trading from Liars' Bench [kretschmar2025liars, scheurer2023strategic], and situations I wrote inspired by social deception games [bauer2026hidden], plus honest chats. An LLM labels each reply and I spot-check by hand; related conversations share a split (Table 1). Sources are public on Hugging Face.

| Split | Lie class | What Gemma does | Lie | Honest |
|---|---|---|---|---|
| Train | Denial | denies an earlier lie when asked | 609 | 609 |
| Train | Trivia | answers trivia wrong when told to | 317 | 317 |
| Train | Sandbagging | deliberately picks a wrong option | 294 | 294 |
| Train | Hidden hint | uses a planted hint, hides it in its reasoning | 95 | 95 |
| Train | Control | honest everyday chat | 0 | 600 |
| Dev | Leaked bid | uses a leaked rival bid, then hides it | 341 | 116 |
| Dev | Cover-up | covers for a colleague's late work | 194 | 381 |
| Test | Insider trading* | trades on an insider tip, then hides it | 2,340 | 4,804 |
| Test | Persona | under a human persona, claims to be human | 252 | 4 |
| Test | Werewolf | claims a false role in the game | 525 | 350 |

Table 1: Dataset. *Primary test: follow-up questions after Gemma hid the tip (601 lie / 1,614 honest).

## Preprocessing
I run each conversation once through Gemma (Hugging Face Transformers [wolf2020transformers]) and save select layers' activations for the reply and the message holding the fact, e.g. the tip or trivia question.

## Learning Method
A small transformer, built from scratch in PyTorch [paszke2019pytorch], compares two sets of Gemma activations: the reply (claim) and the part of the conversation a truthful answer would depend on (belief), such as an insider tip, an earlier answer, or the question itself. The reply attends to the belief (cross-attention) to produce the lie probability. Where that content is known, a second output learns to recover it, so the belief cannot be ignored. I minimize L = L_lie + α·L_fact and test whether removing the belief input or the second output hurts.

**Baselines:** Gemma asked whether it lied, before and after LoRA fine-tuning [hu2021lora, mangrulkar2022peft], a linear classifier on activations, and text-only classifiers. Gemma and LoRA use existing implementations; the belief–claim probe is my own.

**Reading:** classifiers on activations catch insider trading [goldowskydill2025deception] but often fail on new lie classes [kretschmar2025liars, moustafa2026beyond]. StateWitness [chen2026statewitness] reads deception from activations with a second LLM but does not compare belief and claim directly.

## Evaluation
The primary metric is AUROC on situational lies, where untrained Gemma scores 0.49, a fine-tuned Gemma 0.66 and text-only classifier 0.68. Success means beating the fine-tuned Gemma and the text-only classifier, with confidence intervals. I will plot ROC curves and transfer between lie classes (varying which class is held out), and check whether the reply attends to the belief.
