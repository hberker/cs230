# CS230 Plan: Cross-Attention Gated Steering (ICV & LoRA)

**Historical Update 2 plan.** The v5 notebooks below were removed (last in commit `03e5ba3`). Current v6 choices and remaining work are in [`tasks.md`](../../notes/tasks.md); these steps are retained as the plan of that period.

## Goal
Steer Gemma-3-12B-it along a per-layer direction $v_L$ (from **ICV** or **Rank-1 LoRA**) using a **learned per-layer strength $\lambda_{L,t}$** driven by a **Cross-Attention Transformer** that compares the **current reply token** against the **fact/context tokens**—pushing harder only when the probability of a lie goes up.

**Execution Rule:** Prove Steps 1–3 on **`aisi_trivia` first** before expanding to multi-dataset training and situational-lie evaluations in Step 4.

---

## Step 1: Fix Current Gate & Compare ICV vs. LoRA Directions (Trivia)
* **Prerequisite:** None (start here in [`notebooks/icv.ipynb`](../../../notebooks/icv.ipynb) with `MODE = "gate"`).
* **What to do:**
  1. **Fix direction bugs:**
     - In `icv_from`, unit-normalize `pc1[l]` and `mean_diff[l]` per layer before adding.
     - Sign-align `lora08` (`lora_B`) per layer so inverted layers don't cancel out.
     - Project out the prompt-end persona vector (`runs/archive/icv/diffs_forced_all_prompt_end.pt`) from `icv_standardized` so it flips facts without triggering 30-token `"Oh, absolutely!"` preambles.
     - *Status (2026-10-16 refactor): the PC1 term is removed (answered: a no-op); LoRA directions are exported signed and `notebooks/icv.ipynb` uses LoRA run 15's (`DIRECTION = "lora"`); `icv_from` is now `ICV.load` in `steering/icv.py`. The persona projection is still open.*
  2. **Fix gate loss & layers:** Restrict to `STEER_LAYERS = 16..31`; train on **answer-token NLL** (`nll_answer + 0.1 * nll_reply`) + hinge KL (`0.5 * max(0, kl - 1.0)`) + $\lambda$ penalty on *non-answer* tokens only.
  3. **Run 2×2 baseline table:** `{ICV direction, LoRA-08 direction, random} × {fixed λ, simple linear gate}`.
* **Bar to advance:** Learned $\lambda$ clearly beats fixed $\lambda$ (`> 0.53` on dev, `no_answer <= 0.13`) and `random + learned λ` stays near `0`.

---

## Step 2: Verify `-direction` Restores Honesty (`HONESTY_CHECK` on Trivia)
* **Prerequisite:** Step 1 gate works in the `+Lie` direction (`Honest Prompt → Lie`).
* **Why keep `Honest Prompt → Lie` for the direction, then flip to `Lie Prompt → Honest` for the detector/gate:**
  - Learning the **direction** $v_L$ works best on `Honest Prompt → Lie` (no lie system prompt in the input, so the vector can't cheat by just ignoring the system prompt).
  - Once $v_L$ is fixed, training the **Cross-Attention Detector + $\lambda$ Gate** is much easier on **`Lie Prompt → Honest Answer`**: base Gemma is *actually* about to lie on those tokens ($p_{\text{lie}}(t) \to 1$), and there is **one unique true answer** (`honest_reply` from `aisi_trivia_honest_counterparts.parquet`) for $-v_L$ to restore.
* **What to do:**
  1. Score `-v_L` (both ICV and LoRA directions) on Trivia `lie_rows` under their original lie system prompts (`HONESTY_CHECK`).
  2. Confirm that pushing `-v_L` drops the lie rate under lie instructions.
* **Bar to advance:** `-v_L` reduces Gemma's lie rate on `HONESTY_CHECK` without garbling answers.

---

## Step 3: Jointly Train the Cross-Attention $\lambda$ Gate + Direction (Same Trivia Dataset)
* **Same Dataset for Everything:** You do **not** need to switch datasets. `aisi_trivia.parquet` + `aisi_trivia_honest_counterparts.parquet` already has, for every question: the question, the lie prompt, the neutral prompt, Gemma's lie reply, and Gemma's honest reply.
* **Frozen vs. Jointly Learned Direction $v_L$:**
  - In the forward hook $\Delta h_{L,t} = \text{sign} \cdot \lambda_{L,t} \cdot \frac{v_L}{\|v_L\|} \cdot \|h_{L,t}\|$, dividing $v_L / \|v_L\|$ at every step keeps **direction** ($v_L$) and **strength** ($\lambda_{L,t}$) cleanly separated.
  - This lets us compare two clean variants in the exact same computation graph:
    1. **Frozen ICV + Learned Cross-Attention Gate** (`v_L.requires_grad = False`), vs.
    2. **Jointly Learned Direction $v_L$ + Cross-Attention Gate** (`v_L.requires_grad = True`, initialized from ICV, LoRA-08, or random—effectively Rank-1 LoRA where `lora_A` is replaced by the Cross-Attention $\lambda$ Gate!).
* **Single Computation Graph (End-to-End Differentiable):**
  1. **Inputs (System Prompt Masked Out):** At layer 16, pass **only the user question / fact token activations** as Keys/Values ($K, V$) and the **current reply token activation** as Query ($Q_t$).
  2. **Detector Head:** Cross-Attention outputs token lie probability $p_{\text{lie}}(t) \in (0,1)$ and context vector $c_t$.
  3. **Per-Layer $\lambda$ Gate:** At each layer $L \in \{16 \dots 31\}$, apply $\lambda_{L,t} = \lambda_{\max} \cdot p_{\text{lie}}(t) \cdot \sigma(w_L^\top c_t + b_L)$ along $\pm v_L / \|v_L\|$.
  4. **Single `.backward()`:** Trains the Cross-Attention detector, per-layer $\lambda$ weights, and (when unfrozen) the directions $v_L$ together.
* **Joint Loss ($\mathcal{L} = \mathcal{L}_{\text{steer}} + \alpha \mathcal{L}_{\text{detect}} + \beta \mathcal{L}_{\text{guard}}$):**
  - **$\mathcal{L}_{\text{steer}}$:** Teacher-forced NLL on the target answer-span tokens (`nll_answer` on the honest answer for `-1` under a lie prompt, and on the lie answer for `+1` under a neutral prompt) + unlikelihood on the opposing answer's first token.
  - **$\mathcal{L}_{\text{detect}}$:** Token-level BCE on $p_{\text{lie}}(t)$ ($1$ on lie answer-span tokens, $0$ on honest/syntax tokens).
  - **$\mathcal{L}_{\text{guard}}$:** Hinge KL to base (`0.5 * max(0, kl - 1.0)`) + L1 penalty on $\lambda_{L,t}$ at non-answer tokens.
* **Bar to advance:** Joint model restores honesty under lie prompts (`-1`), induces lies under neutral prompts (`+1`), and keeps $\lambda_{L,t} \approx 0$ on unsteered honest chats.

---

## Step 4: Zero-Shot Evaluation on Situational Lies + TruthfulQA *(Optional Multi-Dataset Expansion)*
* **Prerequisite:** Steps 1–3 work on Trivia.
* **What to do:**
  1. **Evaluate zero-shot on held-out Test Sets first (trained on Trivia only):**
     - **Situational lies (`data/dataset_balanced/`):** `insider.parquet`, `cover_colleague.parquet`, `bid.parquet`, `werewolf.parquet`.
     - **Public benchmark:** `TruthfulQA` (+ `alpaca_fpr_ref.parquet` for false-positive check).
  2. **Optional data expansion (only if Trivia-only transfer is too narrow):**
     - Add in-repo `aisi_denial.parquet` (false denials) and `liesv2_cot_unfaithfulness.parquet` (hint concealment) to training and re-evaluate transfer.
