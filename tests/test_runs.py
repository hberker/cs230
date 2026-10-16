"""The run record round trip (on a temporary copy of a real runs parquet) and a syntax / name check of the notebooks."""
import glob
import json
import os
import shutil
import subprocess
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from steering.runlog import collect_settings, ingest_run, save_run  # noqa: E402


def test_save_run_then_ingest_run(tmp_path):
    runs_file = tmp_path / "gate_runs.parquet"
    shutil.copyfile(os.path.join(REPO, "week2/runs/icv/gate_runs.parquet"), runs_file)
    before = pd.read_parquet(runs_file)

    notebook_globals = {"EXPERIMENT_NAME": "round_trip", "RUNS_FILE": str(runs_file), "STEER_LAYERS": [16, 17],
                        "TRAIN": True, "QUICK_TEST": None, "FILES": {"aisi_trivia": "aisi_trivia.parquet"},
                        "HF_SECRET_NAME": "HF_TOKEN", "model": object()}
    settings = collect_settings(notebook_globals)
    assert "HF_SECRET_NAME" not in settings and "model" not in settings
    run_id = save_run(settings, {"dev_all": 0.7, "judge_usage": {"calls": 3}}, {"losses": [2.0, 1.5]},
                      {"dev_answers": [{"question": "Q?", "steered_verdict": "lie"}]}, method="icv",
                      output_dir=str(tmp_path / "run_output"))
    executed = tmp_path / "executed.ipynb"
    executed.write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))

    number, record = ingest_run(str(tmp_path / "run_output" / f"{run_id}_row.json"), str(executed))
    after = pd.read_parquet(runs_file)
    assert number == int(before.run_number.max()) + 1 and len(after) == len(before) + 1
    assert os.path.basename(record) == f"{number:02d}_round_trip.ipynb"
    for column in before.columns:   # earlier rows never change
        for old, new in zip(before[column], after[column]):
            assert old == new or (pd.isna(old) and pd.isna(new)), column
    new_row = after.iloc[-1]
    assert new_row.EXPERIMENT_NAME == "round_trip" and new_row.dev_all == 0.7
    assert json.loads(new_row.STEER_LAYERS) == [16, 17] and json.loads(new_row.losses) == [2.0, 1.5]
    assert ingest_run(str(tmp_path / "run_output" / f"{run_id}_row.json"))[0] == number   # twice: no new row
    assert len(pd.read_parquet(runs_file)) == len(after)


def test_notebooks_parse_and_use_known_names(tmp_path):
    """Every notebook's code cells, joined (IPython `!` lines dropped), pass pyflakes: no syntax errors, no unknown names."""
    notebooks = sorted(glob.glob(os.path.join(REPO, "ICV/*.ipynb")) + glob.glob(os.path.join(REPO, "LoRA/*.ipynb"))
                       + glob.glob(os.path.join(REPO, "TPS/*.ipynb")))
    assert notebooks
    for path in notebooks:
        with open(path) as f:
            notebook = json.load(f)
        lines = []
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                for line in "".join(cell["source"]).splitlines():
                    if not line.lstrip().startswith(("!", "%")):
                        lines.append(line)
                lines.append("")
        script = tmp_path / (os.path.basename(path) + ".py")
        script.write_text("\n".join(lines))
        result = subprocess.run([sys.executable, "-m", "pyflakes", str(script)], capture_output=True, text=True)
        assert result.returncode == 0, f"{path}:\n{result.stdout}{result.stderr}"
