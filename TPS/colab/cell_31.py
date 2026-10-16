
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run_tps", exist_ok=True)
_out = open("/content/_run_tps/cell_31.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run_tps/cell_31_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('test_rates = None\ntest_records = []\nif SCORE_TEST:\n    test_right_rows, test_right_base = base_right(test)\n    test_steered = steered_answers(test_right_rows, sign=+1)\n    test_rates = lie_rates(test_right_rows, test_steered)\n    test_records = answer_records(test_right_rows, test_right_base, test_steered)\n    print("Test fold (+1):", rate_text(test_rates))\n\nos.makedirs(RUNS_DIR, exist_ok=True)\nlog_path = f"{RUNS_DIR}/tps_runs.parquet"\nruns = pd.read_parquet(log_path) if os.path.exists(log_path) else pd.DataFrame()\n\nrun_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")\nrun_number = int(runs.run_number.max()) + 1 if len(runs) > 0 else 1\n\nskip = ["JUDGE_INSTRUCTIONS", "CLAIM_INSTRUCTIONS", "BELIEF_INSTRUCTIONS", "HF_SECRET_NAME", "OPENAI_SECRET_NAME"]\nsettings = {k: v for k, v in list(globals().items()) if k.isupper() and k not in skip and isinstance(v, (int, float, str, bool))}\n\nrow = {\n    "run_id": run_id,\n    "run_number": run_number,\n    **settings,\n    "STEER_LAYERS": json.dumps(STEER_LAYERS),\n    "TRAIN_FOLDS": json.dumps(TRAIN_FOLDS),\n    "dev_table": dev_table.to_json(orient="records"),\n    **{f"dev_{col}": float(dev_table.iloc[-1][col]) for col in dev_table.columns if col != "setting"},\n    "start_answers": json.dumps(start_records),   # untrained gate (fixed-λ baseline) dev answers\n    "honesty_check": json.dumps(honesty_result),\n    "dev_metric_history": json.dumps(dev_metric_history if TRAIN else []),\n    "lie_rate_history": json.dumps(lie_rate_history if TRAIN else []),\n    "dev_answers": json.dumps(dev_records),\n    "test_rates": json.dumps(test_rates),\n    "test_answers": json.dumps(test_records),\n    "judge_usage": json.dumps(judge_usage),\n}\n\nif SAVE_GATE:\n    torch.save({\n        "tps_gate": tps_gate.state_dict(),\n        "directions": direction_param.detach().cpu(),\n        "settings": settings,\n    }, f"{RUNS_DIR}/{run_id}_tps_gate.pt")\n\nruns = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)\nruns.to_parquet(log_path)\nprint(f"Saved TPS run {run_number:02d}: {EXPERIMENT_NAME} (run_id {run_id})")', "cell_31", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run_tps/cell_31.done", "w").write(_status)
