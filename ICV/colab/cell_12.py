
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_12.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_12_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# Load Gemma once (re-running would put a second copy on the GPU)\nfrom transformers import AutoTokenizer, Gemma3ForConditionalGeneration\n\nif "model" in globals():\n    print("Gemma loaded")\nelse:\n    tokenizer = AutoTokenizer.from_pretrained(MODEL)\n    model = Gemma3ForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")\n\nfor param in model.parameters():\n    param.requires_grad_(False)   # Gemma never trains here\nmodel.eval()                      # no dropout, during training too\n\n# The 48 decoder layers of the language model (not the vision tower)\nlayers = [module for name, module in model.named_modules() if re.fullmatch(r".*language_model.*layers\\.\\d+", name)]\nprint(len(layers), type(layers[24]).__name__, "| trainable Gemma weights:", sum(p.requires_grad for p in model.parameters()))   # 48 Gemma3DecoderLayer | 0', "cell_12", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_12.done", "w").write(_status)
