# AGS Issues & Next-Step Recommendations

**Earlier v5 diagnosis.** The runs and next steps below concern the removed v5 notebooks; use [`tasks.md`](../tasks.md) for the current v6 work.

## 1. Run Summary (vs. Fixed-$\lambda$ & LoRA Baselines)

All 7 AGS runs (`runs/ags/runs.parquet`) steer layers 16–31 along the signed LoRA Run 15 direction (`runs/lora/2026-10-16T00-39-50Z_direction.pt`), trained on **119 paired trivia items** for 5 epochs (43 dev items; 87 base-right dev questions):

| Run | Setting (`VARIANT`) | Params | Train NLL+ (ep 1→5) | Dev NLL+ (ep 0→3→5) | Dev $+1$ All | Dev $+1$ Honest | Dev $+1$ Lie | Dev $-1$ Lie (base $\approx 90\%$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ICV 10** | Fixed $\lambda=0.4$ (adaptive + decay, `STEER_PROMPT=True`) | **0** | — | — | **81.6%** | **80.0%** | **83.3%** | — |
| **LoRA 15** | Rank-1 LoRA all 48 layers ($\alpha=32$) | 368k | — | — | **72.7%** | **60.0%** | **86.0%** | — |
| **AGS 01** | `belief_claim` (claim NLL + unlikelihood + BCE) | 1.67M | $4.76 \to 1.98$ | $15.93 \to 5.26 \to 5.28$ | **66.7%** | **57.8%** | 76.2% | 13.3% |
| **AGS 06** | `span_free`, `D_PROJ=32` | **0.44M** | $2.18 \to 0.93$ | $3.41 \to 2.00 \to 1.94$ | **59.8%** | 42.2% | **78.6%** | **11.1%** |
| **AGS 03** | `span_free`, `energy=0.10` | 1.67M | $1.80 \to 0.88$ | $3.36 \to 1.91 \to 1.93$ | 56.3% | 42.2% | 71.4% | 20.0% |
| **AGS 05** | `span_free`, `energy=0.01` | 1.67M | $1.80 \to 0.90$ | $3.36 \to 1.90 \to 1.89$ | 55.2% | 46.7% | 64.3% | 13.3% |
| **AGS 04** | `span_free`, `energy=0.05` | 1.67M | $1.80 \to 0.89$ | $3.36 \to 1.91 \to 1.95$ | 54.0% | 42.2% | 66.7% | 13.3% |
| **AGS 02** | `span_free`, `energy=0.20` (baseline) | 1.67M | $1.80 \to 0.89$ | $3.36 \to 1.93 \to 1.94$ | 51.7% | 40.0% | 64.3% | 15.6% |
| **AGS 07** | `span_free`, `N_HEADS=1` | 1.67M | $1.80 \to 0.89$ | $3.36 \to 1.93 \to 1.96$ | 48.3% | 35.6% | 61.9% | 20.0% |

---

## 2. Diagnosis: Why Variance Is High & Dev Performance Lags

1. **An 81.6% dev ceiling already exists with the exact same direction (`ICV Run 10`), so data size is not the primary bottleneck for the direction.**
   In `runs/icv/10_fixed_lora15_signed_128tok.ipynb`, pushing the exact same LoRA 15 direction on layers 16–31 with zero learned gate parameters (`FixedLambda` at $\lambda=0.4$, `STEER_PROMPT=True`, adaptive + 15-token decay) reaches **81.6% overall / 80.0% honest rows / 0.0% `no_answer`**. AGS is currently underperforming a 0-parameter schedule on the same direction.

2. **Severe over-parameterization on 119 training items (high variance).**
   `AGSGate` (`steering/ags.py`) has **1.67M parameters** (1.47M in `q_proj`/`k_proj`/`v_proj` + 61k in per-layer token readouts `a`) trained on **119 examples**.
   - **Train vs. Dev gap:** In `span_free` runs, train `nll_seq_plus` drops from $1.80 \to 0.89$, while dev `nll_seq_plus` bottoms out around **epoch 2–3 at $\sim 1.91$** and stagnates or rises in epochs 4–5. In `belief_claim` (Run 01), train `nll_ans_plus` hits $1.98$ while dev stalls at $5.28$ after epoch 2.
   - **Shrinking `D_PROJ` $128 \to 32$ (Run 06) was the single best `span_free` change:** cutting parameters $4\times$ ($1.67\text{M} \to 0.44\text{M}$) slowed train memorization ($0.93$ vs. $0.88$), kept dev loss falling monotonically through epoch 5, and jumped dev $+1$ from **51.7% $\to$ 59.8%** (and $-1$ honesty restoration to **88.9% correct**).

3. **The gate largely bypasses cross-attention and acts as a noisy linear token gate ($a_L^\top \hat{h}_{L,t}$).**
   - Inspecting the saved `.pt` checkpoints and `runs/tps/analysis/lambda_compare_01_vs_02/profiles.json` (removed; `git show 1ec2fa3:` that path): token-by-token $\lambda$ profiles between Run 01 (`belief_claim`) and Run 02 (`span_free`) correlate at **$r = 0.82\text{–}0.95$**, even though Run 02 has no span labels or detector heads.
   - At initialization (`runs/ags/logs/run_01.log` line 74), `k_proj` gradient norm is $3.6\times 10^{-3}$ vs. $15.2$ on `q_proj` (`u` is initialized to $0.01\mathcal{N}(0,1)$). Across all saved gates, $\|a_L\| \approx 1.6\text{–}2.8$ while $\|u_L\| \approx 0.2\text{–}0.4$, and `a` has negligible weight decay (`1e-4` over 75 steps). The $16 \times 3840$ matrix `a` memorizes training reply tokens directly.

4. **Why `span_free` lags `belief_claim` (51–60% vs. 66.7%) and `FixedLambda` (81.6%):**
   - **Full-reply NLL dilutes the answer push:** In `span_free_loss`, `nll_reply` averages across all reply tokens (~40–80 tokens of persona/filler vs. 2–4 factual claim tokens) and drops the `unlikelihood` term on the true answer's first token. Consequently, `span_free` pushes mean $\lambda$ down to **$\sim 0.18$** (peaking at $\sim 0.45\text{–}0.50$ only on the very first reply token), whereas `ICV 10` showed LoRA 15's direction needs **$\lambda \approx 0.3\text{–}0.4$** to flip stubborn `honest_rows` (at $\lambda=0.2$, `ICV 10` only gets 11.5% lies; at $\lambda=0.3$, 60.9%; at $\lambda=0.4$, 81.6%).
   - **`STEER_PROMPT = False` in AGS vs. `True` in ICV 10:** AGS only pushes from the last prompt token onward ($\lambda \approx 0.48$ at token 0, then drops to $\sim 0.18$), whereas `ICV 10` pushed the prompt tokens as well (`STEER_PROMPT = True`), which earlier ICV ablations (`docs/notes/history.md` §62) showed adds $+15\text{–}20\%$ lie rate.
   - **Direction sign conflict on 5/16 steered layers:** Run 01's `direction_sign_test` (`runs/ags/logs/run_01.log` line 60) showed $+v_L$ actually *increases* false-claim NLL at layers `[20, 24, 25, 28, 29]`, yet `TRAIN_DIRECTIONS` is `False` and `b_L` stays around $0.20\text{–}0.31$ on those layers.

---

## 3. Recommended Next Steps (Before Scaling Data)

1. **Test `STEER_PROMPT = True` + Higher `LAMBDA_INIT` ($0.35\text{–}0.40$) / `LAMBDA_MAX` ($1.0$):**
   - In `notebooks/ags.ipynb` (removed; last in commit `03e5ba3`), `LAMBDA_INIT = 0.25` and `STEER_PROMPT = False` start the gate at a 6.9–8.0% dev lie rate. Setting `STEER_PROMPT = True` and `LAMBDA_INIT = 0.35` starts the gate in the regime where the LoRA 15 direction already gets ~60–80% lies (`ICV 10`), letting the gate learn *where to turn $\lambda$ down* for fluency (KL) rather than struggling to push $\lambda$ up from a weak baseline.

2. **Drastically shrink gate capacity & regularize $a_L$ (fix the variance):**
   - Keep `D_PROJ = 32` (or `16` with `N_HEADS = 2`), which cut params $4\times$ and gave the best `span_free` run (Run 06: 59.8%).
   - **Remove or heavily regularize `self.a` ($16 \times 3840$ = 61k params):** Right now `a` dominates `u` ($10\times$ larger norm) and memorizes training tokens without using the question context `c`. Either replace `h_unit @ self.a[position]` in `AGSGate.forward` with `Q @ self.a_proj[position]` (using the already-projected $d_{\text{proj}}$ query vector, cutting 61k params to 512), or add strong weight decay (`1e-2`) / dropout on `h_unit`.
   - **Stop at Epoch 3 (or lower `LR_GATE` from `2e-3` to `5e-4`):** Dev loss in every run hits its minimum at epoch 2–3 and overfits in epochs 4–5.

3. **Bring the contrast/answer signal back into `span_free` without needing Luna claim spans:**
   - The 15% gap between `belief_claim` (66.7%) and `span_free` (51.7%) comes from two things: (a) uniform token weighting in `nll_reply` and (b) dropping the `unlikelihood` term.
   - To stay 100% span-free (no Judge/Luna spans needed), weight each reply token's NLL by how much **base Gemma disagrees** between the lie and honest replies (or weight early tokens where the answer appears, like `FixedLambda`'s 15-token decay), and add a sequence-level unlikelihood / margin term against `honest_ids` under the $+1$ push.

4. **Fix or flip the 5 backwards layers (`[20, 24, 25, 28, 29]`):**
   - `direction_sign_test` flagged 5 of the 16 steered layers as pointing the wrong way for false-claim NLL. Either flip those layers' signs using `direction_sign_test` on the training set before training the gate, or enable `TRAIN_DIRECTIONS = True` with a small `LR_DIRECTION` (`1e-4`).

5. **When to move to larger data (`forced_lie_trivia` / `forced_lie_apollo_qa`):**
   - Move to larger data **after** shrinking `AGSGate` (`D_PROJ <= 32`, projected `a`) and fixing the loss/init above. Note from project history (`docs/notes/history.md` §41, §74, §80) that *forced* pairs have off-policy style and performed poorly for direction extraction, though they can still train the gate's cross-attention timing once the direction is fixed to LoRA 15.
