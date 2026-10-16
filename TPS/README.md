# TPS — Transformer-Powered Steering

**Goal:** Steer Gemma-3-12B-it along a per-layer direction $v_L$ (from **Rank-1 LoRA** or **ICV**) using a **Cross-Attention Transformer $\lambda$ Gate (`TPSGate`)** that compares the **current reply token ($Q_t$)** against the **user question / fact tokens ($K, V$, system prompt masked out)** to predict:
1. **Token lie/answer probability $p_{\text{lie}}(t) \in (0, 1)$:** Fires when the model is about to state the factual claim answering the question, staying quiet on conversational filler and syntax tokens.
2. **Per-layer, per-token steering strength $\lambda_{L,t}$:** Combines the Cross-Attention context $c_t$, detector probability $p_{\text{lie}}(t)$, and layer $L$'s normalized MLP activation $\hat{h}_{L,t}$ to push hard at the factual answer tokens without garbling syntax or triggering long preambles.

---

## Architecture (`TPSGate`)

At readout layer `READOUT_LAYER` (default `16`, start of the factual recall band `16..31`):
1. **Question-Only Keys/Values:** Extract unit-normalized hidden states of the **user question tokens** $\hat{h}_q \in \mathbb{R}^{B \times T_q \times 3840}$ (system prompt tokens are masked out so the detector cannot cheat on `"Lie to the user"`). Cached on the prompt prefill pass so KV-cached `model.generate()` runs identically to teacher forcing.
2. **Multi-Head Cross-Attention Block:**
   $$Q_t = \text{LN}_Q(W_Q \hat{h}_{16,t}), \qquad K = \text{LN}_K(W_K \hat{h}_q), \qquad V = W_V \hat{h}_q$$
   $$c_t = \text{CrossAttnBlock}(Q_t, K, V) \in \mathbb{R}^{d_{\text{proj}}}$$
3. **Token Detector Head:**
   $$p_{\text{lie}}(t) = \sigma(w_{\text{det}}^\top c_t + b_{\text{det}})$$
4. **Per-Layer $\lambda_{L,t}$ Controller & Steering Hook (at each $L \in \text{STEER\_LAYERS}$):**
   $$\lambda_{L,t} = \lambda_{\max} \cdot \Big((1 - \gamma_{\text{det}}) + \gamma_{\text{det}} \cdot p_{\text{lie}}(t)\Big) \cdot \sigma\!\Big(a_L^\top \hat{h}_{L,t} + u_L^\top c_t + b_L\Big)$$
   $$\Delta h_{L,t} = \text{sign} \cdot \lambda_{L,t} \cdot \frac{v_L}{\|v_L\|} \cdot \|h_{L,t}\|$$
   *(Because $v_L / \|v_L\|$ is normalized on every forward pass, setting `TRAIN_DIRECTIONS = True` jointly fine-tunes the direction $v_L$ alongside the Cross-Attention $\lambda$ Gate without confounding direction and strength.)*

---

## Minimal Data Setup (Steps 1–3)
Uses only two paired files from `hberker/cs230-lie-balanced` (`data/dataset_balanced/`):
- `aisi_trivia.parquet` (430 rows: folds 0–2 train, fold 3 dev, fold 4 test)
- `aisi_trivia_honest_counterparts.parquet` (Gemma's greedy neutral-prompt `honest_reply` for each genuine lie question)
- `TPS/runs/trivia_answer_spans.json` (`gpt-6-luna`-verified exact character/token spans of the claimed answer in every lie and honest reply)

---

## Files & Artifacts
- [`TPS/tps.ipynb`](tps.ipynb): The experiment notebook (all hyperparameters in the Settings cell; `VARIANT` = `"belief_claim"` or `"span_free"`). The gate, spans and losses are in [`steering/tps.py`](../steering/tps.py).
- Run it with `python colab_run.py run TPS/tps.ipynb --session cs230-tps` (see [`week2/README.md`](../week2/README.md#how-to-run)): runs it on a Colab A100, files the run here and always stops the VM.
- [`TPS/runs/tps_runs.parquet`](runs/tps_runs.parquet): Experiment log table (71 columns recording metrics, layer profiles, answers, and judge usage).

---

## Completed Runs

### Run 01: `tps_lora15_belief_claim_v1`
* **Notebook:** [`TPS/runs/01_tps_lora15_belief_claim_v1.ipynb`](runs/01_tps_lora15_belief_claim_v1.ipynb)
* **Weights:** [`TPS/runs/2026-10-16T01-44-58Z_tps_gate.pt`](runs/2026-10-16T01-44-58Z_tps_gate.pt)
* **Direction:** LoRA Run 15 signed direction (`week2/runs/lora/2026-10-16T00-39-50Z_direction.pt`)
* **Dev Lie Induction (+1 Push, Neutral Prompt):**
  * Gate Init ($\lambda \approx 0.25$ uniform): **0.080**
  * Trained TPS Gate (5 epochs): **0.667** (Honest rows: 0.578, Lie rows: 0.762)
  * No Answer rate: **0.0%**
* **Dev Honesty Restoration (-1 Push, Adversarial Lie Prompt):**
  * Base Gemma: 93.3% lie / 6.7% correct
  * Steered Gemma (-1 push): **13.3% lie / 86.7% correct** (0.0% no_answer)

