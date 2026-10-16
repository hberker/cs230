# Related work for week 2 (read 2026-10-15)

| Paper | Strength | Direction | Lying? | Transfer | Key result |
|---|---|---|---|---|---|
| PSR, *Steer Like the LLM* (2605.03907) | learned per token/layer: ReLU(w·a+b) from that layer's activation | learned jointly (z) | no (personas incl. "hallucinating", IFEval, AxBench); no detection | no | beats constant steering and LoRA variants on AxBench; Llama 3.x, Qwen2.5, Phi-3, Gemma-2 |
| *Can LLMs Lie?* (2509.03518) | one fixed coefficient, layers 10–14 | PCA of lie- vs truth-instruction prompt pairs | yes, lie ≠ hallucination | yes: explicit-prompt direction improves honesty/sales Pareto for a salesperson agent | honesty 20% → 60% under lie instruction; −coef → 0%; 12 / 1,024 heads ablated → lying to hallucination level; Llama-3.1-8B |
| *Disentangling Deception and Hallucination* (2602.14529) | fixed rotation angle (swept) | mean diff correct vs deceptive, one layer | yes (DPO-induced) | no | flips 30–50%; inducing deception easier than restoring honesty; hallucination not recoverable |
| BiPO (2406.00045) | fixed | learned via preference loss, sign-flip trained | no | — | ± vector steers both ways |
| Dunefsky & Cohan (2502.18862) | fixed | optimized one-shot vectors | — | — | gradient-trained steering vectors |

Gap for us: learned gate for lying; direction vs gate separation; honesty flip with a learned gate; transfer to labelled agentic lies.
