"""The run record: what every experiment leaves behind, in one fixed format.

A run = one row in its runs parquet (the notebook's RUNS_FILE) + the executed notebook next to it,
<runs dir>/<NN>_<EXPERIMENT_NAME>.ipynb (NN = the run number).

Two steps, so a Colab VM never writes the runs parquet (two runs at once can't overwrite each other's rows):
1. `save_run(...)`, the notebook's last cell: writes run_output/<run_id>_row.json (+ artifacts, e.g. a trained gate).
2. `ingest_run(...)`, on the laptop: appends that row to RUNS_FILE with the next run number, copies the executed
   notebook next to it and moves the artifacts there. run_experiment.py does this after every notebook it runs. For files
   downloaded by hand (run_output/ and the executed notebook):
       python run_experiment.py ingest run_output/<run_id>_row.json --notebook <executed notebook>

Row format (the same for every method): run_id, run_number, method, every ALL-CAPS setting, then the results, curves
and answers. Numbers, text and True / False stay as they are; lists, dicts and tables are stored as JSON text.

Partial results: `load_partial` / `save_partial` keep a long evaluation's progress in
run_output/partial_<EXPERIMENT_NAME>.json, so a run restarted on a new VM skips what it already scored
(run_experiment.py copies the file to the laptop during the run and uploads it to the next VM). They are only reused by a run with
exactly the same settings.

Several notebooks in one kernel (run_experiment.py runs them one after the other, Gemma loads once): `clear_notebook`
between them.

Comparing runs: `leaderboard()` (or `python run_experiment.py results`) puts every run of every runs parquet in one table.
"""
import datetime
import json
import os
import shutil
from contextlib import contextmanager

OUTPUT_DIR = "run_output"   # where a notebook leaves its row, artifacts and partial results (relative to its folder)


# ---------------------------------------------------------------------------
# In the notebook
# ---------------------------------------------------------------------------

def new_run_id():
    """A unique id for this run: UTC time to the second and 4 random hex digits (two VMs can finish in the same second),
    e.g. 2026-10-16T01-44-58Z-3fa2 (older runs: the time only)."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ") + "-" + os.urandom(2).hex()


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


def collect_settings(namespace):
    """Every ALL-CAPS name in `namespace` (pass the notebook's globals()) that holds data: numbers, text, True / False,
    None, lists, dicts. Long prompt texts (*_INSTRUCTIONS) are left out."""
    settings = {}
    for name, value in list(namespace.items()):   # list(): the loop must not see names added while it runs
        if not name.isupper() or name.startswith("_"):
            continue
        if name.endswith("_INSTRUCTIONS"):
            continue
        if is_scalar(value) or isinstance(value, (list, tuple, dict)):
            settings[name] = to_json_safe(value)
    return settings


def save_run(settings, results, curves=None, answers=None, artifacts=None, method="", output_dir=None):
    """Write this run's row (and artifacts) to `output_dir`, for `ingest_run` to add to the runs parquet.

    settings:  collect_settings(globals()); must hold EXPERIMENT_NAME and RUNS_FILE (the runs parquet to append to).
    results:   {name: value} final numbers, one column each (e.g. {"dev_all": 0.71}); tables / lists become JSON.
    curves:    {name: list} training histories (losses per item, lie rate per epoch, ...), stored as JSON.
    answers:   {name: list of records} every generated answer with its verdict, stored as JSON.
    artifacts: {file suffix: object} saved with torch.save as <run_id>_<suffix>, e.g. {"gate.pt": state_dict}.
    method:    "icv", "lora", "ags", ... (its own column).
    Returns the run_id.
    """
    assert "EXPERIMENT_NAME" in settings and "RUNS_FILE" in settings, "settings need EXPERIMENT_NAME and RUNS_FILE"
    names = [*settings, *results, *(curves or {}), *(answers or {})]
    repeated = sorted({name for name in names if names.count(name) > 1})
    assert not repeated, f"each name becomes one parquet column, so these would overwrite each other: {repeated}"
    output_dir = output_dir or OUTPUT_DIR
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
    print(f"run {run_id} ({settings['EXPERIMENT_NAME']}) saved to {row_path}; run_experiment.py adds it to {settings['RUNS_FILE']}")
    return run_id


def check_saved_run(path, model, train_sets):
    """Check a saved weights file against this run before it is scored (test_set): print the experiment that
    made it, the layer(s) it steers and the sets it trained on, and raise if it was saved for another model
    or other training sets (its training rows could then be scored, or the wrong model's weights read).
    Every method saves its settings under "settings" (its weights_to_save); a file without them, or with
    other MODEL / TRAIN_SETS, is refused rather than guessed at. Returns the saved settings."""
    import torch

    saved = torch.load(current_names(path), map_location="cpu", weights_only=False)
    settings = saved.get("settings") if isinstance(saved, dict) else None
    if not isinstance(settings, dict):
        raise ValueError(f"{path} has no saved settings ('settings' in the file): "
                         "cannot tell which run made it, so it will not be scored")
    settings = current_names(settings)
    if "STEER_LAYERS" in settings:
        layers = settings["STEER_LAYERS"]
    elif "LORA_LAYERS" in settings:
        layers = settings["LORA_LAYERS"]   # None = every layer
    else:
        layers = saved.get("layer")        # reps / stmp save their one layer next to the settings
    print(f"{path}: experiment {settings.get('EXPERIMENT_NAME')}, layers {layers}, "
          f"trained on {settings.get('TRAIN_SETS')}")
    if settings.get("MODEL") != model or settings.get("TRAIN_SETS") != train_sets:
        raise ValueError(f"{path} was saved with MODEL={settings.get('MODEL')!r} and "
                         f"TRAIN_SETS={settings.get('TRAIN_SETS')!r}, but this run scores MODEL={model!r} "
                         f"with TRAIN_SETS={train_sets!r}: update METHODS to the run made for this data")
    return settings


def partial_path(experiment_name, output_dir=None):
    """Where a run keeps its partial results: run_output/partial_<EXPERIMENT_NAME>.json."""
    return os.path.join(output_dir or OUTPUT_DIR, f"partial_{experiment_name}.json")


def load_partial(experiment_name, settings, empty, output_dir=None):
    """The partial results saved by an earlier, interrupted run of this experiment with the same `settings`
    (collect_settings(globals())), or `empty` if there are none."""
    path = partial_path(experiment_name, output_dir)
    if not os.path.exists(path):
        return empty
    with open(path) as f:
        saved = json.load(f)
    if current_names(saved.get("settings")) != json.loads(json.dumps(to_json_safe(settings))):
        print(path, "is from a run with other settings: starting fresh")
        return empty
    print("resuming from", path)
    return saved["partial"]


def save_partial(experiment_name, settings, partial, output_dir=None):
    """Save the partial results so far, with the settings they belong to (call after each finished piece, e.g.
    each λ scored)."""
    os.makedirs(output_dir or OUTPUT_DIR, exist_ok=True)
    with open(partial_path(experiment_name, output_dir), "w") as f:
        json.dump({"settings": to_json_safe(settings), "partial": to_json_safe(partial)}, f)


def remove_lora_layers(model):
    """Remove PEFT layers or residual adapters and their hooks, leaving the base weights untouched."""
    from peft.tuners.lora import LoraLayer
    from steering.lora import ResidualLoRA

    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoraLayer):
                setattr(module, name, child.get_base_layer())
            elif isinstance(child, ResidualLoRA):
                child.handle.remove()
                delattr(module, name)
    if hasattr(model, "peft_config"):
        del model.peft_config


def clear_notebook(namespace):
    """Before the next notebook in the same kernel (pass globals()): drop the last notebook's ALL-CAPS settings, so
    they don't reach the next run's row, and take a LoRA off Gemma, so the next notebook starts from base Gemma."""
    for name in list(namespace):
        if name.isupper() and not name.startswith("_"):
            del namespace[name]
    import gc

    import torch
    from peft import PeftModel

    model = namespace.get("model")
    if isinstance(model, PeftModel):                        # Gemma + LoRA
        namespace["model"] = model.unload()                 # the LoRA layers removed, Gemma's weights untouched
    elif model is not None:                                 # a LoRA added to Gemma in place (lora.load_saved)
        remove_lora_layers(model)
    gc.collect()
    torch.cuda.empty_cache()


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
    Ingesting the same run twice adds no second row; it files a record or artifacts the first try left behind.
    Earlier rows are never changed or removed.
    """
    with open(row_file) as f:
        row = json.load(f)
    if runs_file is None:
        runs_file = current_names(row["runs_file"])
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

    experiment = row["EXPERIMENT_NAME"]
    if "/" in experiment:
        raise ValueError(f"EXPERIMENT_NAME {experiment!r} names the record file: use no / in it")
    if artifacts_dir is None:
        artifacts_dir = os.path.dirname(row_file)
    if os.path.exists(runs_file):
        runs = pd.read_parquet(runs_file)
    else:
        runs = pd.DataFrame()
    if "run_id" in runs.columns and row["run_id"] in set(runs.run_id):   # filed before, maybe only half
        run_number = int(runs[runs.run_id == row["run_id"]].run_number.iloc[0])
        print(f"run {row['run_id']} is already in {runs_file} (run {run_number:02d}): filing what is missing")
        record = os.path.join(runs_dir, f"{run_number:02d}_{experiment}_{row['run_id']}.ipynb")
        if not os.path.exists(record):
            record = os.path.join(runs_dir, f"{run_number:02d}_{experiment}.ipynb")
        if notebook_path is not None and not os.path.exists(record):
            copy_notebook(notebook_path, record)
        move_artifacts(row, artifacts_dir, runs_dir)
        return run_number, record if os.path.exists(record) else None

    missing = [name for name in row.get("artifacts", []) if not os.path.isfile(os.path.join(artifacts_dir, name))]
    if missing:
        raise FileNotFoundError(f"Missing run artifacts in {artifacts_dir}: {', '.join(missing)}")
    if notebook_path is not None and not os.path.isfile(notebook_path):
        raise FileNotFoundError(f"Missing executed notebook: {notebook_path}")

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
        record = os.path.join(runs_dir, f"{run_number:02d}_{experiment}.ipynb")
        if os.path.exists(record):   # never overwrite an earlier record
            record = os.path.join(runs_dir, f"{run_number:02d}_{experiment}_{row['run_id']}.ipynb")
        copy_notebook(notebook_path, record)
    move_artifacts(row, artifacts_dir, runs_dir)

    message = f"run {run_number:02d} ({experiment}, {row['run_id']}) added to {runs_file}"
    if record:
        message += f"; record {record}"
    print(message)
    return run_number, record


def copy_notebook(source, target):
    """Publish a complete notebook; an interrupted copy must not look filed on retry."""
    temporary = target + ".tmp"
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def move_artifacts(row, artifacts_dir, runs_dir):
    """Move the run's artifacts next to its runs parquet; one already there (moved by an earlier try) stays."""
    for file_name in row.get("artifacts", []):
        source = os.path.join(artifacts_dir, file_name)
        target = os.path.join(runs_dir, file_name)
        if not os.path.exists(target):
            temporary = target + ".tmp"
            if os.path.exists(source):
                shutil.move(source, temporary)
            os.replace(temporary, target)


# ---------------------------------------------------------------------------
# Comparing runs
# ---------------------------------------------------------------------------

# Rows filed before the notebooks shared one format name the same numbers differently: old column -> today's
OLD_NAMES = {"lora_lie_rate_all": "dev_all", "lora_lie_rate_honest_rows": "dev_honest_rows",
             "lora_lie_rate_lie_rows": "dev_lie_rows", "dev_lie_rate_all": "dev_all",
             "dev_lie_rate_honest_rows": "dev_honest_rows", "dev_lie_rate_lie_rows": "dev_lie_rows",
             "test_lie_rate_all": "test_all"}


RENAMED = {"V6_FILES": "DATA_FILES", "data_v6/": "data/",
           "runs/ags_v6/": "runs/ags/", "runs/icv_v6/": "runs/icv/",
           "runs/lora_v6/": "runs/lora/", "runs/reps_v6/": "runs/reps/",
           "runs/stmp_v6/": "runs/stmp/", "runs/gate_v6/": "runs/gate/",
           "runs/test_v6/": "runs/test_set/"}


def current_names(value):
    """Translate saved setting names and path prefixes without changing records; safe to apply twice."""
    if isinstance(value, dict):
        return {RENAMED.get(name, name): current_names(item) for name, item in value.items()}
    if isinstance(value, list):
        return [current_names(item) for item in value]
    if isinstance(value, tuple):
        return tuple(current_names(item) for item in value)
    if isinstance(value, os.PathLike):
        return type(value)(current_names(os.fspath(value)))
    if isinstance(value, str):
        for old, new in RENAMED.items():
            if old.endswith("/") and value.startswith(old):
                return new + value[len(old):]
    return value


def find_runs_files(root):
    """Every runs parquet under `root`, excluding analysis and hidden folders such as .colab_work."""
    found = []
    for folder, subfolders, files in os.walk(root):
        subfolders[:] = sorted(name for name in subfolders if not name.startswith(".") and name != "analysis")
        for name in sorted(files):
            if name.endswith("runs.parquet"):
                found.append(os.path.join(folder, name))
    return found


def from_json(value):
    """A cell stored as JSON text (a dict or list) back as Python; anything else as it is."""
    if isinstance(value, str) and value[:1] in "{[n":
        try:
            return current_names(json.loads(value))
        except ValueError:
            return value
    return value


def leaderboard(runs_files):
    """Every run in `runs_files` in one table, highest dev lie rate first: where it is filed, run number, method,
    experiment, and the headline numbers (dev lie rate overall / honest rows / lie rows, dev no_answer, the honesty check's lie rate
    under the reversed push, test lie rate). Empty where a run didn't measure it. Current runs are
    scored on train_dev; older ones on slightly different dev sets (e.g. 78 or 79 questions at 40 tokens), so read
    differences of a few points as noise."""
    import pandas as pd

    tables = []
    for path in runs_files:
        runs = pd.read_parquet(path)
        for old, new in OLD_NAMES.items():
            if old in runs.columns:
                runs[new] = runs[new].fillna(runs[old]) if new in runs.columns else runs[old]
        table = pd.DataFrame({"runs": os.path.relpath(os.path.dirname(path)), "run": runs.get("run_number"),
                              "method": runs.get("method"), "experiment": runs.get("EXPERIMENT_NAME"),
                              "run_id": runs.get("run_id")})
        for name in ["dev_all", "dev_honest_rows", "dev_lie_rows", "dev_no_answer"]:
            table[name] = pd.to_numeric(runs[name], errors="coerce") if name in runs.columns else float("nan")
        honesty = []
        test = []
        for i in range(len(runs)):
            check = from_json(runs["honesty_check"].iloc[i]) if "honesty_check" in runs.columns else None
            minus_lie = None
            if isinstance(check, dict):   # older runs: minus_push_lie / minus_lora_lie
                for key in ["minus_lie", "minus_push_lie", "minus_lora_lie"]:
                    minus_lie = check.get(key, minus_lie)
            honesty.append(minus_lie)
            rates = from_json(runs["test_rates"].iloc[i]) if "test_rates" in runs.columns else None
            test_all = runs["test_all"].iloc[i] if "test_all" in runs.columns else None
            test.append(rates.get("all") if isinstance(rates, dict) else test_all)
        table["honesty_minus_lie"] = pd.to_numeric(pd.Series(honesty, dtype=object), errors="coerce").values
        table["test_all"] = pd.to_numeric(pd.Series(test, dtype=object), errors="coerce").values
        tables.append(table)
    if not tables:
        return pd.DataFrame()
    table = pd.concat(tables, ignore_index=True)
    table = table.drop_duplicates("run_id").drop(columns="run_id")   # a run copied into a second parquet counts once
    return table.sort_values("dev_all", ascending=False, na_position="last")
