# Update 2

This records the earlier v5 learned-λ plan. Current v6 results are in [`results.md`](../../notes/results.md), next steps in [`tasks.md`](../../notes/tasks.md).

## Goal
Learned λ steering: does a trained per-token, per-layer λ make a fixed direction steer as well as the rank-1 LoRA, and is it the direction or the λ that matters?

| direction ↓ / strength → | fixed λ | learned λ |
|---|---|---|
| ICV (run 32) | 0.53 (Update 1) | **new** |
| LoRA run 08 direction | ≤ 0.10 (Update 1) | ≈ LoRA run 08, 0.76 (Update 1) |
| random | 0.02 (Update 1) | **new (control)** |

- Loss: teacher-forced NLL on genuine lies (as in LoRA run 08) + KL to base; other losses are a later ablation.
- Success: ICV + learned λ clearly above 0.53 on full dev, no_answer ≤ 0.13; random + learned λ stays near 0.
- Scope: trivia, steering toward lies; every notebook's `HONESTY_CHECK` also pushes the other way under the lie prompt. Transfer comes after.

How to run the notebooks: [`README.md`](../../../README.md#how-to-run). Runs: [`runs/README.md`](../../../runs/README.md) (`runs/archive/v5/icv/`, `runs/archive/v5/lora/`, `runs/archive/v5/ags/`). Plan for the next steps: [`next_steps.md`](next_steps.md); the AGS gate (v5): [`docs/notes/archive/ags_v5.md`](../../notes/archive/ags_v5.md).

## Ablation ideas
- **Learned lie reward + PPO:** train a small classifier (question, reference answer, Gemma's output → correct / lie / no_answer) on the luna-labelled answers from our runs; use it as the reward to train λ / the LoRA with PPO (RL on generated answers) instead of teacher-forced NLL.

## Answered and removed
2026-10-16; the code is in git history, e.g. `git show ffaf787:steering/icv.py`: DPO / BiPO losses (failed three ways), the ICV's PC1 term (a no-op, per-layer PC1 hurts), forced-trivia training and pairs and the other ICV readout options (run 32's recipe won), the answer-only LoRA loss and `TRAIN_FRACTION`, Update 1's additive residual push, quick sweep and random controls, the loss diagnostic (answer-span NLL tracks the lie rate best), scoring on LoRA run 08's 78 questions.
