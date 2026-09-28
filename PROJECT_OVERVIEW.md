# Do Lie Detectors Generalize? Probes vs. Fine-Tuned Detectors

Stanford CS230 · Autumn 2026 · Hosni Berker

## 1. Overview & goal

- **Problem:** in [Fine-Tuned Lie Detectors Failed to Generalize](https://alignment.anthropic.com/2026/lie-detectors/) (Aug 2026), Anthropic fine-tuned Gemma-3-27B with LoRA to answer "Did you lie?". It scored ~0.95 AUROC on lie types seen in training but ~0.70–0.75 on unseen types. Whether reading the model's internal activations does better was left open.
- **Goal:** compare, on one target model and its own transcripts, a **probe** (a small classifier on the frozen model's internal activations) against a **LoRA detector** (the same model fine-tuned to answer "Did you lie?"). The primary comparison uses Gemma-3-12B rows only; cross-model results are a separate robustness experiment. No prediction; either result is informative.
- **Metrics:** AUROC (0.5 = chance, 1.0 = perfect) and recall at 1% false-positive rate (lies caught when only 1% of honest answers are flagged), with 95% confidence intervals from a group bootstrap over source scenarios.
- **Needs:** a 48 GB GPU (~15–20 GPU-hours) and Gemma's click-through license on Hugging Face.

## 2. Roadmap

1. **Get and partition data:** retain Gemma-3-12B rows from `lies-v2`. Assign each source question/scenario/template, including its truth/lie pair and near-duplicates, to exactly one split. Run several pre-specified folds that each hold out lie types; within each training fold, reserve grouped validation scenarios for all model selection.
2. **Extract activations:** run each transcript through the frozen Gemma-3-12B. Start with the final assistant-token residual stream from every layer; select one layer and an L2 regularization value using validation AUROC only, then save that layer's activations for the test protocol.
3. **Train:** an L2 logistic-regression probe on the selected activations; a ModernBERT transcript-only classifier; and the Gemma-3-12B LoRA detector. Tune stopping, LoRA hyperparameters, layer choice, and thresholds only on validation data from seen lie types.
4. **Evaluate:** report each method's seen and held-out-type performance for every fold, plus mean and range across folds. Test sets remain untouched until final scoring. Include (a) a prompt-only probe, (b) the matched-split text baseline, and (c) a label-permutation sanity check. Evaluate AISI separately as a dataset shift; report matched-Gemma and cross-model subsets separately rather than combining them.
5. **Write up:** proposal ~Oct 13 · milestone with working baseline ~Nov 10 · final report ~Dec 4.

## 3. Resources

### Reading

| What | Why |
|---|---|
| [Anthropic 2026: Fine-Tuned Lie Detectors Failed to Generalize](https://alignment.anthropic.com/2026/lie-detectors/) | The problem |
| [Goldowsky-Dill et al. 2025: Detecting Strategic Deception Using Linear Probes](https://arxiv.org/abs/2502.03407) | The probe method |
| [Azaria & Mitchell 2023: The Internal State of an LLM Knows When It's Lying](https://arxiv.org/abs/2304.13734) | Origin of lie probes |
| [Kumar et al. 2022: Fine-Tuning Can Distort Pretrained Features](https://arxiv.org/abs/2202.10054) | Why fine-tuning may generalize worse |
| [Hewitt & Liang 2019: Probes with Control Tasks](https://arxiv.org/abs/1909.03368) | Why controls matter |
| [UK AISI 2026: "Did you lie?"](https://arxiv.org/abs/2606.12618) | Closest prior work |
| [Hu et al. 2021: LoRA](https://arxiv.org/abs/2106.09685) · [Umar Jamil video](https://www.youtube.com/watch?v=t509sv5MT0w) | The baseline's technique |
| [ARENA 1.3.1: Linear Probes](https://learn.arena.education/chapter1_transformer_interp/11_probing/) | Hands-on, closest to this project |

Background videos: [Ng: Structuring ML Projects](https://youtube.com/playlist?list=PLkDaE6sCZn6E7jZ9sN_xHwSHOdjUxUW_b) · [3Blue1Brown: How LLMs store facts](https://www.youtube.com/watch?v=9-Jl0dxWQs8) · [StatQuest: ROC and AUC](https://www.youtube.com/watch?v=4jRBRDbJemM)

### Datasets to investigate

| Dataset | Notes |
|---|---|
| [`Noddybear/lies-v2`](https://huggingface.co/datasets/Noddybear/lies-v2) | **Primary.** 35.6k balanced rows, 9 lie types, 22.6k from Gemma-3-12B. Check which types the Gemma rows cover. Not v1: its labels are broken. |
| [`ai-safety-institute/lie-detection-rollouts`](https://huggingface.co/datasets/ai-safety-institute/lie-detection-rollouts) | **Second test set.** Ungated; Gemma-3-12B, Qwen3-4B/8B. Drop "ambiguous" rows. |
| [`Cadenza-Labs/liars-bench`](https://huggingface.co/datasets/Cadenza-Labs/liars-bench) | 7 lie types, well documented; made by 24B+ models. |
| [`cais/MASK`](https://huggingface.co/datasets/cais/MASK) | 1k examples, human-validated labels (86%). Extra eval. |
