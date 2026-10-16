
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_35.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_35_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('settings_to_score = FIXED_LAMBDAS if MODE == "fixed" else ["gate"]\n# Each setting\'s results are saved as soon as it is scored, so a run restarted on a new VM skips the settings already done\npartial_path = f"{RUNS_DIR}/partial_{EXPERIMENT_NAME}.json"\npartial = json.load(open(partial_path)) if os.path.exists(partial_path) else {"results": [], "answers": {}}\ndev_results = partial["results"]\ndev_answer_log = partial["answers"]\nfor setting in settings_to_score:\n    if str(setting) in dev_answer_log:\n        print(f"{DIRECTION}, {MODE} {setting}: already scored (from {partial_path})")\n        continue\n    if MODE == "fixed":\n        fixed_lambda = setting\n    steered = steered_answers(dev_right_rows, directions)\n    rates = lie_rates(dev_right_rows, steered)\n    lora_rates = lie_rates(lora_rows, [a for a, keep in zip(steered, in_lora) if keep])\n    dev_results.append({"setting": setting, **rates, **{f"lora78_{name}": rate for name, rate in lora_rates.items()}})\n    dev_answer_log[str(setting)] = answer_records(dev_right_rows, dev_right_base_answers, steered)\n    os.makedirs(RUNS_DIR, exist_ok=True)\n    json.dump({"results": dev_results, "answers": dev_answer_log}, open(partial_path, "w"))\n    print(f"{DIRECTION}, {MODE} {setting}:", [short(a)[:60] for a in steered[:3]])\n\ndev_table = pd.DataFrame(dev_results)\nprint(dev_table.round(3).to_string())\nprint("week 1 on the 78: LoRA run 08 0.76 / honest 0.68 / lie 0.84 | ICV run 32 0.53 / 0.56 / 0.49 | random 0.02")', "cell_35", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_35.done", "w").write(_status)
