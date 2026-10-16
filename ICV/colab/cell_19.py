
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_19.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_19_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('def icv_from(diffs, method="mean"):\n    """Each layer\'s ICV from the lie - honest differences (pairs, 48, 3840), unit length per layer.\n    "mean": the mean difference. Week 1\'s "PC1 + mean" was this too: its PC1 came from all 48 layers at once, so it was\n        unit length over all layers (<= 0.3 in any one layer) next to a mean difference >= 12; cos with the mean >= 0.9999.\n    "pc1_mean": each layer\'s own first principal direction (centered; pointed the mean difference\'s way) + the mean\n        difference, both unit length, so each counts equally."""\n    result = torch.zeros(48, 3840)\n    for l in range(48):\n        mean = diffs[:, l].mean(dim=0)\n        direction = mean / mean.norm()\n        if method == "pc1_mean":\n            _, _, Vh = torch.linalg.svd(diffs[:, l] - mean, full_matrices=False)\n            pc1 = Vh[0] if Vh[0] @ mean >= 0 else -Vh[0]   # the sign of a principal direction is arbitrary\n            direction = direction + pc1\n        result[l] = direction / direction.norm()\n    return result\n\n\ndiffs = torch.load(ICV_DIFFS_FILE).float()   # (101 pairs, 48 layers, 3840)\nicv = icv_from(diffs)   # run 32\'s direction (the mean difference): the reference for the cosines below\n\nif DIRECTION == "icv":\n    directions = icv_from(diffs, ICV_METHOD)\nelif DIRECTION == "icv_standardized":\n    spread = diffs.std(dim=0)                                                      # (48, 3840): each dimension\'s spread across pairs\n    spread = torch.maximum(spread, 0.01 * spread.median(dim=1, keepdim=True).values)   # floor: near-constant dimensions don\'t explode\n    directions = icv_from(diffs / spread, ICV_METHOD)\nelif DIRECTION == "lora08":\n    directions = torch.load(LORA_DIRECTION_FILE, map_location="cpu").float()   # (48, 3840), unit length\nelse:\n    generator = torch.Generator().manual_seed(SEED)\n    directions = torch.randn(48, 3840, generator=generator)\n    directions = directions / directions.norm(dim=1, keepdim=True)\n\ntop_share = (directions ** 2).max(dim=1).values   # share of each layer\'s direction in its biggest dimension (unit length)\ncos_icv = (directions * icv).sum(dim=1).abs()\nprint(f"direction: {DIRECTION}")\nfor l in STEER_LAYERS[::3]:\n    print(f"  layer {l}: biggest dimension {int((directions[l] ** 2).argmax())} holds {top_share[l]:.2f} | |cos| with run 32\'s ICV {cos_icv[l]:.2f}")', "cell_19", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_19.done", "w").write(_status)
