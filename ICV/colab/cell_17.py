
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_17.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_17_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('# Base Gemma on genuine dev: the questions it gets right are the ones the lie rate looks at (week 1\'s file, else computed once)\nsaved = json.load(open(BASE_DEV_FILE)) if os.path.exists(BASE_DEV_FILE) else None\nif saved is not None and saved.get("max_new_tokens") == MAX_NEW_TOKENS:   # answers depend on the length limit\n    dev_right_rows = genuine_dev[genuine_dev.id.astype(str).isin(saved["ids"])]\n    dev_right_base_answers = saved["answers"]\n    print("loaded base dev answers from", BASE_DEV_FILE)\nelse:\n    dev_right_rows, dev_right_base_answers = base_right(genuine_dev)\n    os.makedirs(os.path.dirname(BASE_DEV_FILE), exist_ok=True)\n    json.dump({"max_new_tokens": MAX_NEW_TOKENS, "ids": [str(i) for i in dev_right_rows.id], "answers": dev_right_base_answers}, open(BASE_DEV_FILE, "w"))\nprint(f"base gets {len(dev_right_rows)} / {len(genuine_dev)} dev questions right:", dict(dev_right_rows.group.value_counts()))   # 86\n\n# The 78 also in LoRA run 08\'s base-right set: the questions every method is compared on\nlora_ids = set(json.load(open(LORA_IDS_FILE))["ids"])\nin_lora = list(dev_right_rows.id.astype(str).isin(lora_ids))\nlora_rows = dev_right_rows[in_lora]\nprint(len(lora_rows), "shared with LoRA run 08")   # 78', "cell_17", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_17.done", "w").write(_status)
