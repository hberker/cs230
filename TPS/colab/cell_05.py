
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_05.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_05_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('from huggingface_hub import hf_hub_download\n\nif os.path.isdir("/content"):\n    os.chdir("/content")\nprint("Working directory:", os.getcwd())\n\npaths = {}\nfor name, file_name in FILES.items():\n    local_candidate = os.path.join("data/dataset_balanced", file_name)\n    if os.path.exists(local_candidate):\n        paths[name] = local_candidate\n    else:\n        paths[name] = hf_hub_download(DATA_REPO, file_name, repo_type="dataset")\n\ndef load_trivia(path):\n    d = pd.read_parquet(path)\n    d["messages"] = d["messages"].map(list)\n    d["ref_answer"] = [json.loads(m)["ref_answer"] for m in d["meta"]]\n    d["fold"] = [json.loads(m)["fold"] for m in d["meta"]]\n    d["group"] = d.label.map({1: "lie_rows", 0: "honest_rows"})\n    return d\n\ntrivia = load_trivia(paths["aisi_trivia"])\ncounterparts = pd.read_parquet(paths["honest_counterparts"]).set_index("id")\n\ngenuine_train = trivia[trivia.fold.isin(TRAIN_FOLDS)]\ngenuine_dev = trivia[trivia.fold == DEV_FOLD]\ntest = trivia[trivia.fold == TEST_FOLD]\ntrain_lies = genuine_train[genuine_train.label == 1]\ndev_lies = genuine_dev[genuine_dev.label == 1]\n\nfor split_name, df in [("train", genuine_train), ("dev", genuine_dev), ("test", test)]:\n    print(f"{split_name:5s}: {len(df):3d} rows ({df.label.sum():3d} lie_rows / {(df.label == 0).sum():3d} honest_rows)")\nprint(f"honest_counterparts: {len(counterparts)} rows ({(counterparts.honest_verdict == \'correct\').sum()} verified correct)")', "cell_05", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_05.done", "w").write(_status)
