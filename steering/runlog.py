"""The run record: one row per run in a runs parquet, plus the executed notebook as <runs dir>/<NN>_<EXPERIMENT_NAME>.ipynb.

Two halves, so two VMs can never overwrite each other's runs:
- in the notebook (on Colab): `save_run(...)` writes this run's row to run_output/<run_id>_row.json (and any artifacts,
  e.g. a direction, to run_output/<run_id>_<name>). It never touches the runs parquet.
- on the laptop: `ingest_run(...)` appends that row to the runs parquet (giving it the next run number), copies the
  executed notebook next to it and moves the artifacts there. colab_run.py does this after every notebook it runs;
  for a VS Code run, `python colab_run.py ingest --notebook <saved notebook>` does it from the printed row.

Row format (the same for every method):
    run_id, run_number, method, EXPERIMENT_NAME, every ALL-CAPS setting (lists / dicts as JSON), then the results
    (numbers stay numbers, anything else JSON), the curves (JSON) and the answers (JSON), each under its own key.
"""
import base64
import datetime
import json
import os
import shutil

OUTPUT_DIR = "run_output"   # where a notebook leaves its row and artifacts (relative to the working directory)
SECRET_SETTINGS = ["HF_SECRET_NAME", "OPENAI_SECRET_NAME"]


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
    """True for a value that can be its own parquet cell as it is (number, text, True / False, None)."""
    return value is None or isinstance(value, (bool, int, float, str))


def collect_settings(namespace, skip=()):
    """Every ALL-CAPS name in `namespace` (pass the notebook's globals()) that holds data: numbers, text, lists, dicts.

    Names in `skip` and secret-related names are left out, as are long prompt texts (names ending in _INSTRUCTIONS).
    """
    settings = {}
    for name, value in list(namespace.items()):   # list(): the loop must not see names added while it runs
        if not name.isupper() or name.startswith("_"):
            continue
        if name in skip or name in SECRET_SETTINGS or name.endswith("_INSTRUCTIONS"):
            continue
        if is_scalar(value) or isinstance(value, (list, tuple, dict)):
            settings[name] = to_json_safe(value)
    return settings


def save_run(settings, results, curves=None, answers=None, artifacts=None, method="", run_id=None, output_dir=OUTPUT_DIR):
    """Write this run's row (and artifacts) to `output_dir`, for `ingest_run` to add to the runs parquet.

    settings:  collect_settings(globals()); must hold EXPERIMENT_NAME and RUNS_FILE (the runs parquet to append to).
    results:   {name: value} final numbers (one column each), e.g. {"dev_all": 0.71}; tables / lists are stored as JSON.
    curves:    {name: list} training histories (losses per step, lie rate per epoch, ...), stored as JSON.
    answers:   {name: list of records} every generated answer with its verdict, stored as JSON.
    artifacts: {file suffix: object} saved with torch.save as <run_id>_<suffix>, e.g. {"direction.pt": directions}.
    Returns the run_id.
    """
    import torch

    assert "EXPERIMENT_NAME" in settings and "RUNS_FILE" in settings, "settings need EXPERIMENT_NAME and RUNS_FILE"
    if run_id is None:
        run_id = new_run_id()
    os.makedirs(output_dir, exist_ok=True)

    artifact_names = []
    for suffix, value in (artifacts or {}).items():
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


def print_for_download(run_id, output_dir=OUTPUT_DIR):
    """VS Code + Colab runs only: print this run's files as text (base64), so `colab_run.py ingest --notebook` can
    rebuild them from the saved notebook. colab_run.py skips the cell that calls this."""
    for file_name in sorted(os.listdir(output_dir)):
        if not file_name.startswith(run_id):
            continue
        with open(os.path.join(output_dir, file_name), "rb") as f:
            data = f.read()
        print("FILE", file_name, len(data))   # file name and size in bytes (used to check the copy)
        print(base64.b64encode(data).decode())


def files_from_notebook(notebook_path, out_dir):
    """Rebuild the files printed by `print_for_download` from a saved notebook's outputs into out_dir. Returns their paths."""
    with open(notebook_path) as f:
        notebook = json.load(f)
    text_lines = []
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                text_lines.extend("".join(output["text"]).splitlines())
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for index, line in enumerate(text_lines):
        parts = line.split(" ")
        if len(parts) == 3 and parts[0] == "FILE" and index + 1 < len(text_lines):
            data = base64.b64decode(text_lines[index + 1])
            assert len(data) == int(parts[2]), f"{parts[1]}: size does not match"
            path = os.path.join(out_dir, parts[1])
            with open(path, "wb") as f:
                f.write(data)
            paths.append(path)
    return paths


def row_to_columns(row, run_number):
    """The flat parquet row: run_id, run_number, method, settings, then results / curves / answers (fixed format)."""
    columns = {"run_id": row["run_id"], "run_number": run_number, "method": row["method"]}
    for name, value in row["settings"].items():
        columns[name] = value if is_scalar(value) else json.dumps(value)
    for name, value in row["results"].items():
        columns[name] = value if is_scalar(value) else json.dumps(value)
    for name, value in row["curves"].items():
        columns[name] = json.dumps(value)
    for name, value in row["answers"].items():
        columns[name] = json.dumps(value)
    return columns


def ingest_run(row_file, notebook_path=None, runs_file=None, artifacts_dir=None):
    """Add a saved run to its runs parquet and keep its record. Returns (run_number, path of the notebook record).

    row_file:      run_output/<run_id>_row.json written by save_run.
    notebook_path: the executed notebook; copied to <runs dir>/<NN>_<EXPERIMENT_NAME>.ipynb.
    runs_file:     overrides the RUNS_FILE the notebook asked for (e.g. a scratch file for a test run).
    artifacts_dir: where the run's artifacts are (default: next to row_file); they move to the runs dir.
    Ingesting the same run twice does nothing the second time.
    """
    import pandas as pd

    with open(row_file) as f:
        row = json.load(f)
    if runs_file is None:
        runs_file = row["runs_file"]
    runs_dir = os.path.dirname(runs_file) or "."
    os.makedirs(runs_dir, exist_ok=True)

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
    columns = row_to_columns(row, run_number)

    # A value whose column already holds text (in earlier rows) is stored as text too (None as "null"), so the
    # column keeps one type and old readers that json.loads it still work
    for name, value in list(columns.items()):
        if name in runs.columns and not isinstance(value, str):
            earlier = runs[name].dropna()
            if len(earlier) > 0 and isinstance(earlier.iloc[0], str):
                columns[name] = json.dumps(value)

    runs = pd.concat([runs, pd.DataFrame([columns])], ignore_index=True)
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

    print(f"run {run_number:02d} ({row['EXPERIMENT_NAME']}, {row['run_id']}) added to {runs_file}"
          + (f"; record {record}" if record else ""))
    return run_number, record
