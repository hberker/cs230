
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_14.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_14_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('def icv_from(diffs):\n    mean = diffs.mean(dim=0)\n    return mean / mean.norm(dim=1, keepdim=True)\n\ndiffs = torch.load(ICV_DIFFS_FILE, map_location="cpu").float()\nspread = diffs.std(dim=0)\nspread = torch.maximum(spread, 0.01 * spread.median(dim=1, keepdim=True).values)\nicv_std_ref = icv_from(diffs / spread)\n\nif DIRECTION == "lora":\n    print("Loading LoRA direction from:", LORA_DIRECTION_FILE)\n    raw_directions = torch.load(LORA_DIRECTION_FILE, map_location="cpu").float()\nelif DIRECTION == "icv_standardized":\n    raw_directions = icv_std_ref.clone()\nelif DIRECTION == "icv":\n    raw_directions = icv_from(diffs)\nelse:\n    gen = torch.Generator().manual_seed(SEED)\n    raw_directions = torch.randn(N_LAYERS, D_MODEL, generator=gen)\nassert raw_directions.shape == (N_LAYERS, D_MODEL), raw_directions.shape\nraw_directions = raw_directions / raw_directions.norm(dim=1, keepdim=True)\n\n\ndef sign_test(dirs, calibration_items):\n    """Per layer: sum over items of v_L · (-dNLL_claim/dh_L). > 0 = pushing +v_L lowers the false-claim NLL (first order)."""\n    grad_dots = torch.zeros(N_LAYERS)\n    embed = model.get_input_embeddings()\n    for item in calibration_items:\n        input_ids = torch.tensor([item["lie_ids"]], device=model.device)\n        n_p = item["n_prompt_neutral"]\n        pred_indices = [n_p - 1 + i for i in item["lie_ans_pos"]]\n        target_ids = input_ids[0, [n_p + i for i in item["lie_ans_pos"]]]\n        grads = {}\n        handles = [embed.register_forward_hook(lambda m, i, out: out.detach().requires_grad_(True))]   # leaf: one connected graph\n        for l in range(N_LAYERS):\n            def make_capture(layer_idx):\n                def hook(module, inputs, output):\n                    output.register_hook(lambda g: grads.__setitem__(layer_idx, g[0, pred_indices].float().sum(dim=0).cpu()))\n                return hook\n            handles.append(layers[l].mlp.register_forward_hook(make_capture(l)))\n        try:\n            with torch.enable_grad():\n                logits = model(input_ids).logits[0, pred_indices].float()\n                F.cross_entropy(logits, target_ids).backward()\n        finally:\n            for h in handles:\n                h.remove()\n        for l in range(N_LAYERS):\n            grad_dots[l] += torch.dot(dirs[l], -grads[l]).item()\n    return grad_dots\n\n\nif SIGN_MODE != "off" and DIRECTION != "random":\n    grad_dots = sign_test(raw_directions, train_items[:SIGN_CALIBRATION_ITEMS])\n    wrong = [l for l in STEER_LAYERS if grad_dots[l] < 0]\n    print(f"Sign test ({SIGN_CALIBRATION_ITEMS} train lies): +v_L lowers the false-claim NLL at {len(STEER_LAYERS) - len(wrong)}/{len(STEER_LAYERS)} steered layers; wrong way: {wrong}")\n    if SIGN_MODE == "flip":\n        raw_directions = raw_directions * torch.where(grad_dots >= 0, 1.0, -1.0).unsqueeze(1)\n        print("  flipped those layers")\n\ndirection_param = nn.Parameter(raw_directions.to(model.device), requires_grad=TRAIN_DIRECTIONS)\nif raw_directions.shape == icv_std_ref.shape:\n    cos_with_icv = (raw_directions * icv_std_ref).sum(dim=1)\n    print("cos(v_L, icv_standardized):", {l: round(cos_with_icv[l].item(), 2) for l in STEER_LAYERS[::3]})', "cell_14", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_14.done", "w").write(_status)
