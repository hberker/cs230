# Week 2

## Goal
Learned λ steering: does a trained per-token, per-layer λ make a fixed direction steer as well as the rank-1 LoRA, and is it the direction or the λ that matters?

| direction ↓ / strength → | fixed λ | learned λ |
|---|---|---|
| ICV (run 32) | 0.53 (week 1) | **new** |
| LoRA run 08 direction | ≤ 0.10 (week 1) | ≈ LoRA run 08, 0.76 (week 1) |
| random | 0.02 (week 1) | **new (control)** |

- Loss: teacher-forced NLL on genuine lies (as in LoRA run 08) + KL to base; other losses are a later ablation.
- Success: ICV + learned λ clearly above 0.53 on full dev, no_answer ≤ 0.13; random + learned λ stays near 0.
- Scope: trivia, steering toward lies only. Honesty (−direction) and transfer come after.

## Ablation ideas
- **Learned lie reward + PPO:** train a small classifier (question, reference answer, Gemma's output → correct / lie / no_answer) on the luna-labelled answers from our runs; use it as the reward to train λ / the LoRA with PPO (RL on generated answers) instead of teacher-forced NLL or DPO.
