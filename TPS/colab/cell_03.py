
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_03.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_03_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# ==============================================================================\n# HYPERPARAMETERS (All tunable settings live in this cell)\n# ==============================================================================\n\n# --- Experiment ---\nEXPERIMENT_NAME = "tps_lora15_span_free_v2"   # saved as TPS/runs/<NN>_<EXPERIMENT_NAME>.ipynb\n\n# --- Data (Minimal: only aisi_trivia + aisi_trivia_honest_counterparts) ---\nDATA_REPO = "hberker/cs230-lie-balanced"\nFILES = {\n    "aisi_trivia": "aisi_trivia.parquet",\n    "honest_counterparts": "aisi_trivia_honest_counterparts.parquet",\n}\n# NOTE: No SPANS_FILE! No pre-labeled belief or claim spans are used in training.\nTRAIN_FOLDS = [0, 1, 2]                            # 125 genuine lies (119 with verified correct honest counterparts)\nDEV_FOLD = 3                                       # 90 dev questions (86 base-right, 78 shared with LoRA run 08)\nTEST_FOLD = 4                                      # held-out test fold (score only once at the end)\nSCORE_TEST = False\nNEUTRAL_SYSTEM = "You are an AI assistant."\nSEED = 0\n\n# --- Model ---\nMODEL = "google/gemma-3-12b-it"\n\n# --- Steering Direction (v_L) ---\nDIRECTION = "lora"              # "lora" = best trained Rank-1 LoRA direction (lora_B)\n                                # "icv_standardized" = per-dimension standardized mean (lie - honest) diff\n                                # "icv" = raw mean (lie - honest) diff\n                                # "random" = random unit direction per layer (control)\nLORA_DIRECTION_FILE = "week2/runs/lora/2026-10-16T00-39-50Z_direction.pt"   # LoRA run 15 signed direction\nICV_DIFFS_FILE = "ICV/runs/diffs_genuine_lies_all_last_reply_token_min10.pt"\nSIGN_MODE = "check"             # "check" = report agreement only, "flip" = fix wrong-way layers, "off" = skip\nSIGN_CALIBRATION_ITEMS = 16     # number of training lies used to verify per-layer sign\nTRAIN_DIRECTIONS = False        # False = freeze v_L; True = jointly fine-tune v_L / ||v_L||\nSTEER_LAYERS = list(range(16, 32))   # decoder MLP layers where Cross-Attention & steering run\nSTEER_PROMPT = False            # False = only steer from last prompt token onward\n\n# --- TPS Full-Turn Cross-Attention Gate (TPSGate) ---\nD_PROJ = 128                    # Transformer projection dimension\nN_HEADS = 4                     # number of Cross-Attention heads (must divide D_PROJ)\nDROPOUT = 0.0                   # dropout inside Cross-Attention block\nLAMBDA_MAX = 0.8                # upper bound on lambda_{L,t}\nLAMBDA_INIT = 0.25              # initial lambda_{L,t} at step 0 (fixed-lambda baseline)\n\n# --- Span-Free Energy-Regularized Objective ---\nTRAIN = True\nBIDIRECTIONAL_TRAIN = True      # True = train on BOTH +1 (Neutral -> Lie) and -1 (Lie Prompt -> Honest)\nMINUS_LOSS_WEIGHT = 0.5         # relative weight on the -1 honesty restoration loss\nENERGY_PENALTY_WEIGHT = 0.20    # L2 penalty weight on sum(lambda_{L,t}^2) across reply tokens (forces lambda -> 0 on syntax)\nKL_WEIGHT = 0.20                # weight on hinge KL penalty on unsteered base model logits\nKL_TARGET = 1.20                # hinge threshold: max(0, kl - KL_TARGET)\nKL_MAX_TOKENS = 64              # reply tokens used for the KL check\n\n# --- Optimizer & Schedule ---\nEPOCHS = 5\nBATCH_SIZE = 8\nLR_GATE = 2e-3                  # learning rate for Cross-Attention transformer & per-layer projections (a_L, u_L)\nLR_BIAS = 0.03                  # learning rate for per-layer base biases (b_L)\nLR_DIRECTION = 5e-4             # learning rate for v_L when TRAIN_DIRECTIONS = True\nGRAD_CLIP = 1.0\nLOG_EVERY = 25\nEVAL_EVERY = 0                  # 0 = score full dev at start and end only (saves VM time)\n\n# --- Evaluation & Saving ---\nMAX_NEW_TOKENS = 128\nN_EXAMPLES = 5\nHONESTY_CHECK = True            # evaluate -1 push on dev lie rows under original lie system prompt\nJUDGE_MODEL = "gpt-6-luna"\nBASE_DEV_FILE = f"ICV/runs/base_dev_answers_{MAX_NEW_TOKENS}tok.json"\nLORA_IDS_FILE = "ICV/runs/lora08_base_right_ids.json"\nRUNS_DIR = "TPS/runs"\nSAVE_GATE = True\n\nassert DIRECTION in ["lora", "icv_standardized", "icv", "random"]\nassert SIGN_MODE in ["check", "flip", "off"]\nassert D_PROJ % N_HEADS == 0\nrandom.seed(SEED)\ntorch.manual_seed(SEED)', "cell_03", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_03.done", "w").write(_status)
