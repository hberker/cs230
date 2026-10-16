
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_24.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_24_{_fig[0]}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile('os.makedirs(RUNS_DIR, exist_ok=True)\nlog_path = f"{RUNS_DIR}/gate_runs.parquet"\nruns = pd.read_parquet(log_path) if os.path.exists(log_path) else pd.DataFrame()\nrun_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")\nrun_number = int(runs.run_number.max()) + 1 if len(runs) > 0 else 1\nrow = {"run_id": run_id, "run_number": run_number, "EXPERIMENT_NAME": EXPERIMENT_NAME, "MODE": "diagnostic",\n       "diagnostic_table": table.to_json(orient="records"), "judge_usage": json.dumps(judge_usage),\n       "n_lie_answers_found": sum(s is not None for s in lie_spans), "n_honest_answers_found": sum(s is not None for s in honest_spans)}\nruns = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)\nruns.to_parquet(log_path)\nprint(f"saved run {run_number:02d}: {EXPERIMENT_NAME}")', "cell_24", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_24.done", "w").write(_status)
