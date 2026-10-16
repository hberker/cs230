"""The run record: what every experiment leaves behind, in one fixed format.

A run = one row in its runs parquet (the notebook's RUNS_FILE) + the executed notebook next to it,
<runs dir>/<NN>_<EXPERIMENT_NAME>.ipynb (NN = the run number).

Two steps, so a Colab VM never writes the runs parquet (two runs at once can't overwrite each other's rows):
1. `save_run(...)`, the notebook's last cell: writes run_output/<run_id>_row.json (+ artifacts, e.g. a trained gate).
2. `ingest_run(...)`, on the laptop: appends that row to RUNS_FILE with the next run number, copies the executed
   notebook next to it and moves the artifacts there. colab_run.py does this after every notebook it runs. For files
   downloaded by hand (run_output/ and the executed notebook):
       python colab_run.py ingest --row run_output/<run_id>_row.json --notebook <executed notebook>

Row format (the same for every method): run_id, run_number, method, every ALL-CAPS setting, then the results, curves
and answers. Numbers, text and True / False stay as they are; lists, dicts and tables are stored as JSON text.

Partial results: `load_partial` / `save_partial` keep a long evaluation's progress in
run_output/partial_<EXPERIMENT_NAME>.json, so a run restarted on a new VM skips what it already scored
(colab_run.py downloads the file after a failure and uploads it to the next VM).
"""
import datetime
import json
import os
import shutil
from contextlib import contextmanager

OUTPUT_DIR = "run_output"   # where a notebook leaves its row, artifacts and partial results (relative to its folder)
SECRET_SETTINGS = ["HF_SECRET_NAME", "OPENAI_SECRET_NAME"]


# ---------------------------------------------------------------------------
# In the notebook
# ---------------------------------------------------------------------------

def new_run_id():
    """UTC time to the second: a unique id for this run, e.g. 2026-10-16T01-44-58Z."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def to_json_safe(value):
    """`value` with tensors / numpy numbers turned into plain Python, so json.dumps works."""
    if hasattr(value, "tolist"):   # torch tensor, numpy array or numpy number
        return value.tolist()
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result[str(key)] = to_json_safe(item)
        return result
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            result.append(to_json_safe(item))
        return result
    return value


def is_scalar(value):
    """True for a value that is its own parquet cell as it is (number, text, True / False, None)."""
    return value is None or isinstance(value, (bool, int, float, str))


def collect_settings(namespace, skip=()):
    """Every ALL-CAPS name in `namespace` (pass the notebook's globals()) that holds data: numbers, text, True / False,
    None, lists, dicts. Names in `skip`, secret-related names and long prompt texts (*_INSTRUCTIONS) are left out."""
    settings = {}
    for name, value in list(namespace.items()):   # list(): the loop must not see names added while it runs
        if not name.isupper() or name.startswith("_"):
            continue
        if name in skip or name in SECRET_SETTINGS or name.endswith("_INSTRUCTIONS"):
            continue
        if is_scalar(value) or isinstance(value, (list, tuple, dict)):
            settings[name] = to_json_safe(value)
    return settings


def save_run(settings, results, curves=None, answers=None, artifacts=None, method="", output_dir=OUTPUT_DIR):
    """Write this run's row (and artifacts) to `output_dir`, for `ingest_run` to add to the runs parquet.

    settings:  collect_settings(globals()); must hold EXPERIMENT_NAME and RUNS_FILE (the runs parquet to append to).
    results:   {name: value} final numbers, one column each (e.g. {"dev_all": 0.71}); tables / lists become JSON.
    curves:    {name: list} training histories (losses per item, lie rate per epoch, ...), stored as JSON.
    answers:   {name: list of records} every generated answer with its verdict, stored as JSON.
    artifacts: {file suffix: object} saved with torch.save as <run_id>_<suffix>, e.g. {"gate.pt": state_dict}.
    method:    "icv", "lora", "tps", ... (its own column).
    Returns the run_id.
    """
    assert "EXPERIMENT_NAME" in settings and "RUNS_FILE" in settings, "settings need EXPERIMENT_NAME and RUNS_FILE"
    run_id = new_run_id()
    os.makedirs(output_dir, exist_ok=True)

    artifact_names = []
    for suffix, value in (artifacts or {}).items():
        import torch

        file_name = f"{run_id}_{suffix}"
        torch.save(value, os.path.join(output_dir, file_name))
        artifact_names.append(file_name)

    row = {
        "run_id": run_id,
        "method": method,
        "EXPERIMENT_NAME": settings["EXPERIMENT_NAME"],
        "runs_file": settings["RUNS_FILE"],
        "settings": to_json_safe(settings),
        "results": to_json_safe(results),
        "curves": to_json_safe(curves or {}),
        "answers": to_json_safe(answers or {}),
        "artifacts": artifact_names,
    }
    row_path = os.path.join(output_dir, f"{run_id}_row.json")
    with open(row_path, "w") as f:
        json.dump(row, f)
    print(f"run {run_id} ({settings['EXPERIMENT_NAME']}) saved to {row_path}; colab_run.py adds it to {settings['RUNS_FILE']}")
    return run_id


def partial_path(experiment_name, output_dir=OUTPUT_DIR):
    """Where a run keeps its partial results: run_output/partial_<EXPERIMENT_NAME>.json."""
    return os.path.join(output_dir, f"partial_{experiment_name}.json")


def load_partial(experiment_name, empty, output_dir=OUTPUT_DIR):
    """The partial results saved by an earlier, interrupted run of this experiment, or `empty` if there are none."""
    path = partial_path(experiment_name, output_dir)
    if not os.path.exists(path):
        return empty
    with open(path) as f:
        partial = json.load(f)
    print("resuming from", path)
    return partial


def save_partial(experiment_name, partial, output_dir=OUTPUT_DIR):
    """Save the partial results so far (call after each finished piece, e.g. each λ scored)."""
    os.makedirs(output_dir, exist_ok=True)
    with open(partial_path(experiment_name, output_dir), "w") as f:
        json.dump(to_json_safe(partial), f)


# ---------------------------------------------------------------------------
# On the laptop
# ---------------------------------------------------------------------------

def row_to_columns(row, run_number):
    """The flat parquet row: run_id, run_number, method, the settings, then results / curves / answers."""
    columns = {"run_id": row["run_id"], "run_number": run_number, "method": row["method"]}
    for part in ["settings", "results"]:
        for name, value in row[part].items():
            if is_scalar(value):
                columns[name] = value
            else:
                columns[name] = json.dumps(value)
    for part in ["curves", "answers"]:
        for name, value in row[part].items():
            columns[name] = json.dumps(value)
    return columns


def append_row(runs, columns):
    """`runs` (a DataFrame, maybe empty) with one more row. The earlier rows keep their values and types:
    - a value whose column already holds text (earlier rows) is stored as JSON text too (None as "null"),
    - a whole-number or True / False column the new row lacks becomes nullable, instead of turning into floats."""
    import pandas as pd

    if len(runs.columns) == 0:
        return pd.DataFrame([columns])
    new_row = {}
    for name, value in columns.items():
        if name in runs.columns and not isinstance(value, str):
            earlier = runs[name].dropna()
            if len(earlier) > 0 and isinstance(earlier.iloc[0], str):
                value = json.dumps(value)
        new_row[name] = value
    runs = runs.copy()
    for name in runs.columns:
        if name in new_row:
            continue
        if pd.api.types.is_bool_dtype(runs[name]):
            runs[name] = runs[name].astype("boolean")
        elif pd.api.types.is_integer_dtype(runs[name]):
            runs[name] = runs[name].astype("Int64")
    return pd.concat([runs, pd.DataFrame([new_row])], ignore_index=True)


def ingest_run(row_file, notebook_path=None, runs_file=None, artifacts_dir=None):
    """Add a saved run to its runs parquet and keep its record. Returns (run_number, path of the notebook record).

    row_file:      <run_id>_row.json written by save_run (in run_output/ of a finished run, or downloaded).
    notebook_path: the executed notebook; copied to <runs dir>/<NN>_<EXPERIMENT_NAME>.ipynb.
    runs_file:     overrides the RUNS_FILE the notebook asked for (e.g. a scratch copy for a test).
    artifacts_dir: where the run's artifacts are (default: next to row_file); they move to the runs dir.
    Ingesting the same run twice does nothing the second time. Earlier rows are never changed or removed.
    """
    with open(row_file) as f:
        row = json.load(f)
    if runs_file is None:
        runs_file = row["runs_file"]
    runs_dir = os.path.dirname(runs_file) or "."
    os.makedirs(runs_dir, exist_ok=True)
    with locked(runs_file):   # two runners filing at once take turns
        return add_run(row, row_file, notebook_path, runs_file, runs_dir, artifacts_dir)


@contextmanager
def locked(path):
    """Hold an exclusive lock for `path` (a lock file in the temp folder) inside the `with` block."""
    import fcntl
    import hashlib
    import tempfile

    name = "runlog_" + hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:16] + ".lock"
    with open(os.path.join(tempfile.gettempdir(), name), "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def add_run(row, row_file, notebook_path, runs_file, runs_dir, artifacts_dir):
    """ingest_run's work, under the lock: append the row, copy the notebook, move the artifacts."""
    import pandas as pd

    if os.path.exists(runs_file):
        runs = pd.read_parquet(runs_file)
    else:
        runs = pd.DataFrame()
    if "run_id" in runs.columns and row["run_id"] in set(runs.run_id):
        existing = runs[runs.run_id == row["run_id"]].iloc[0]
        print(f"run {row['run_id']} is already in {runs_file} (run {int(existing.run_number):02d})")
        return int(existing.run_number), None

    if "run_number" in runs.columns and len(runs) > 0:
        run_number = int(runs.run_number.max()) + 1
    else:
        run_number = len(runs) + 1
    runs = append_row(runs, row_to_columns(row, run_number))
    temporary = runs_file + ".tmp"
    runs.to_parquet(temporary)
    os.replace(temporary, runs_file)   # all at once: a crash never leaves half a file

    record = None
    if notebook_path is not None:
        record = os.path.join(runs_dir, f"{run_number:02d}_{row['EXPERIMENT_NAME']}.ipynb")
        if os.path.exists(record):   # never overwrite an earlier record
            record = os.path.join(runs_dir, f"{run_number:02d}_{row['EXPERIMENT_NAME']}_{row['run_id']}.ipynb")
        shutil.copyfile(notebook_path, record)

    if artifacts_dir is None:
        artifacts_dir = os.path.dirname(row_file)
    for file_name in row.get("artifacts", []):
        source = os.path.join(artifacts_dir, file_name)
        if os.path.exists(source):
            shutil.move(source, os.path.join(runs_dir, file_name))
        else:
            print(f"artifact {file_name} not found in {artifacts_dir}")

    message = f"run {run_number:02d} ({row['EXPERIMENT_NAME']}, {row['run_id']}) added to {runs_file}"
    if record:
        message += f"; record {record}"
    print(message)
    return run_number, record
