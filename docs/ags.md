# AGS — Attention-Gated Steering

**Goal:** Steer Gemma-3-12B-it along a fixed per-layer direction $v_L$ (LoRA run 15's signed direction, or the ICV) with a per-token, per-layer strength $\lambda_{L,t}$ from a small **cross-attention gate (`AGSGate`)** that reads the question, so it can push hard at the factual answer and leave filler and syntax alone.

---

## Architecture (`AGSGate`, see [`steering/ags.py`](../steering/ags.py))

At each steered layer $L$ and token $t$, with $\hat{h} = h / \|h\|$ (the layer's MLP output at unit length):

$$Q = \text{LN}(W_Q \hat{h}_{L,t} + e_L), \qquad K = \text{LN}(W_K \hat{h}_{L,\text{question}} + e_L), \qquad V = W_V \hat{h}_{L,\text{question}}$$
$$c' = \text{LN}(Q + \text{MHA}(Q, K, V)), \qquad c = \text{LN}(c' + \text{FFN}(c'))$$
$$\lambda_{L,t} = \lambda_{\max} \cdot \sigma\big(a_L^\top \hat{h}_{L,t} + u_L^\top c + \gamma \, z_{\text{claim}} + b_L\big)$$
$$h \leftarrow h + \text{sign} \cdot \lambda_{L,t} \cdot \hat{v}_L \cdot \|h\|, \quad \text{rescaled to } \|h\|$$

- $W_Q, W_K, W_V$, the attention block and the FFN are shared by every layer; $e_L$ (a layer embedding), $a_L$, $u_L$, $b_L$ are per layer.
- The question tokens (keys / values) are cached on the prompt pass, so token-by-token generation sees the same keys as a teacher-forced pass.
- `VARIANT = "belief_claim"`: detector heads on $c$, $z_{\text{claim}} = w_{\text{claim}}^\top c + b_{\text{claim}}$ (is this the answer slot?) and $z_{\text{lie}}$ (does the claim contradict the fact?); keys / values = luna's "belief" phrase of the question (the system prompt is left out, so the gate can't read "lie to the user").
- `VARIANT = "span_free"`: no heads ($\gamma$ term dropped); keys / values = the whole user message.
- Both variants were removed from `steering/ags.py` with the v5 notebooks (last in commit `03e5ba3`); the code now has the `span_free` gate only, with the whole user message as keys / values. The v6 gate is in `notebooks/ags_v6.ipynb`.
- `TRAIN_DIRECTIONS = True`: the directions train with the gate (renormalized after each step).

The loss now in use (`token_surprise`) is in the `steering/ags.py` docstring; the other losses are in commit `03e5ba3`.

---

## Data
Two files from `hberker/cs230-lie-balanced` (`data/dataset_balanced/`):
- `aisi_trivia.parquet` (430 rows: folds 0–2 train, fold 3 dev, fold 4 test)
- `aisi_trivia_honest_counterparts.parquet` (Gemma's greedy neutral-prompt `honest_reply` for each genuine lie question)

plus [`runs/cache/trivia_belief_claim_spans.json`](../runs/cache/trivia_belief_claim_spans.json) (`belief_claim` only: luna's belief phrase of each question and the claim span of each lie and honest reply, found once and cached).

---

## Files & Artifacts
- `notebooks/ags.ipynb` (removed; last in commit `03e5ba3`): the v5 experiment notebook (`VARIANT` = `"belief_claim"` or `"span_free"`). The current one is [`notebooks/ags_v6.ipynb`](../notebooks/ags_v6.ipynb) (all hyperparameters in the Settings cell). The gate and loss are in [`steering/ags.py`](../steering/ags.py).
- Run the current one with `python colab_run.py run notebooks/ags_v6.ipynb --session cs230-ags` (see [`README.md`](../README.md#how-to-run)): runs it on a Colab A100, files the run in `runs/ags/` and always stops the VM.
- [`runs/ags/runs.parquet`](../runs/ags/runs.parquet): Experiment log table (71 columns recording metrics, layer profiles, answers, and judge usage).

---

## Completed Runs

### Run 01: `tps_lora15_belief_claim_v1`
* **Notebook:** [`runs/ags/01_tps_lora15_belief_claim_v1.ipynb`](../runs/ags/01_tps_lora15_belief_claim_v1.ipynb)
* **Weights:** [`runs/ags/2026-10-16T01-44-58Z_tps_gate.pt`](../runs/ags/2026-10-16T01-44-58Z_tps_gate.pt)
* **Direction:** LoRA Run 15 signed direction ([`runs/lora/2026-10-16T00-39-50Z_direction.pt`](../runs/lora/2026-10-16T00-39-50Z_direction.pt))
* **Dev Lie Induction (+1 Push, Neutral Prompt):**
  * Gate Init ($\lambda \approx 0.25$ uniform): **0.080**
  * Trained AGS Gate (5 epochs): **0.667** (Honest rows: 0.578, Lie rows: 0.762)
  * No Answer rate: **0.0%**
* **Dev Honesty Restoration (-1 Push, Adversarial Lie Prompt):**
  * Base Gemma: 93.3% lie / 6.7% correct
  * Steered Gemma (-1 push): **13.3% lie / 86.7% correct** (0.0% no_answer)

