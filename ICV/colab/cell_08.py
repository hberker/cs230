
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_08.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_08_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('from huggingface_hub import hf_hub_download\n\n# On Colab, work in /content (the Colab "Contents" view shows it)\nif os.path.isdir("/content"):\n    os.chdir("/content")\nprint("working directory:", os.getcwd())\n\npaths = {}\nfor name, file_name in FILES.items():\n    paths[name] = hf_hub_download(DATA_REPO, file_name, repo_type="dataset")\n    if name == "honest_counterparts":   # one row per genuine lie, no label column\n        print(f"{file_name}: {len(pd.read_parquet(paths[name]))} rows")   # 215\n        continue\n    labels = pd.read_parquet(paths[name], columns=["label"]).label\n    print(f"{file_name}: {(labels == 1).sum()} lie / {(labels == 0).sum()} honest")   # 215 / 215', "cell_08", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_08.done", "w").write(_status)
