
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_44.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_44_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('os.makedirs(RUNS_DIR, exist_ok=True)\nlog_path = f"{RUNS_DIR}/gate_runs.parquet"\nruns = pd.read_parquet(log_path) if os.path.exists(log_path) else pd.DataFrame()\n\nrun_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")   # UTC time = unique id\nrun_number = int(runs.run_number.max()) + 1 if len(runs) > 0 else 1\n\n# Every ALL-CAPS setting that is a number or short text\nskip = ["JUDGE_INSTRUCTIONS", "HF_SECRET_NAME", "OPENAI_SECRET_NAME"]\nsettings = {}\nfor key, value in list(globals().items()):   # list(): the loop itself adds globals\n    if key.isupper() and key not in skip and isinstance(value, (int, float, str)):\n        settings[key] = value\n\ntrained = MODE == "gate" and TRAIN\nrow = {\n    "run_id": run_id,\n    "run_number": run_number,\n    **settings,\n    "STEER_LAYERS": json.dumps(STEER_LAYERS),\n    "FIXED_LAMBDAS": json.dumps(FIXED_LAMBDAS),\n    "TRAIN_FOLDS": json.dumps(TRAIN_FOLDS),\n    "direction_top_share": json.dumps(top_share.tolist()),   # share of each layer\'s direction in its biggest dimension\n    "dev_table": dev_table.to_json(orient="records"),\n    "best_setting": str(best.setting),\n    **{f"dev_{name}": float(best[name]) for name in dev_table.columns if name != "setting"},\n    "n_train_items": len(train_items),\n    "losses": json.dumps(losses if trained else []),\n    "mean_lambdas": json.dumps(mean_lambdas if trained else []),\n    "dev_losses": json.dumps(dev_losses if trained else []),\n    "kls": json.dumps(kls if trained else []),\n    "dev_kls": json.dumps(dev_kls if trained else []),\n    "gate_base_lambda_by_layer": json.dumps((LAMBDA_MAX * torch.sigmoid(gate.b)).tolist() if MODE == "gate" else []),\n    "lie_rate_history": json.dumps(lie_rate_history if trained else []),\n    "overfit_losses": json.dumps(globals().get("overfit_losses", [])),\n    "dev_answers": json.dumps(dev_answer_log),\n    "honesty_check": json.dumps(honesty_result),   # dev lie rows under the lie instruction: base vs -push\n    "test_rates": json.dumps(test_rates),\n    "test_answers": json.dumps(test_records),\n    "judge_usage": json.dumps(judge_usage),   # luna calls and tokens\n}\nif SAVE_GATE and MODE == "gate":\n    torch.save(gate.state_dict(), f"{RUNS_DIR}/{run_id}_gate.pt")\n\nruns = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)\nruns.to_parquet(log_path)\nprint(f"saved run {run_number:02d}: {EXPERIMENT_NAME}  (run_id {run_id})")\nprint(f"notebook record: {RUNS_DIR}/{run_number:02d}_{EXPERIMENT_NAME}.ipynb")', "cell_44", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_44.done", "w").write(_status)
