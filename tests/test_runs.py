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

import colab_run  # noqa: E402
from steering.runlog import collect_settings, ingest_run, save_partial, save_run  # noqa: E402


def test_save_run_then_ingest_run(tmp_path):
    runs_file = tmp_path / "runs.parquet"
    shutil.copyfile(os.path.join(REPO, "runs/icv/runs.parquet"), runs_file)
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


def test_check_saved_run_matches_the_run_that_scores_it(tmp_path, capsys):
    """test_v6's guard: a saved weights file prints its experiment and is refused when it was made for another
    model or other training sets (including an older file that never saved them)."""
    import pytest
    import torch

    from steering.runlog import check_saved_run

    settings = {"EXPERIMENT_NAME": "run_x", "MODEL": "tiny/model", "TRAIN_SETS": ["trivia", "trivia_agent"],
                "STEER_LAYERS": [16, 17]}
    path = tmp_path / "weights.pt"
    torch.save({"directions": {}, "settings": settings}, path)
    assert check_saved_run(str(path), "tiny/model", ["trivia", "trivia_agent"]) == settings
    printed = capsys.readouterr().out
    assert "run_x" in printed and "[16, 17]" in printed and "trivia" in printed
    with pytest.raises(ValueError, match="TRAIN_SETS"):
        check_saved_run(str(path), "tiny/model", ["trivia"])
    with pytest.raises(ValueError, match="MODEL"):
        check_saved_run(str(path), "other/model", ["trivia", "trivia_agent"])
    torch.save({"directions": {}, "settings": {"MODEL": "tiny/model"}}, path)   # older file: no TRAIN_SETS saved
    with pytest.raises(ValueError, match="TRAIN_SETS"):
        check_saved_run(str(path), "tiny/model", ["trivia", "trivia_agent"])
    torch.save({"directions": {}}, path)   # no settings at all: refused, not guessed at
    with pytest.raises(ValueError, match="no saved settings"):
        check_saved_run(str(path), "tiny/model", ["trivia", "trivia_agent"])


class FakeColab:
    """The VM's run_output folder as a local folder (only what collect_results asks for)."""

    def __init__(self, folder):
        self.folder = folder

    def list_dir(self, remote):
        return sorted(os.listdir(self.folder))

    def download(self, remote, local, tries=5):
        shutil.copyfile(os.path.join(self.folder, os.path.basename(remote)), local)
        return True

    def list_files(self, paths):
        return []


def test_runner_collects_its_own_run_and_files_it_under_runs_root(tmp_path, monkeypatch):
    """After a notebook: its row and its own partial results come back (not an earlier notebook's on the same VM), and
    with --runs-root the row goes to <root>/<method folder>/runs.parquet."""
    monkeypatch.setattr(colab_run, "REPO", str(tmp_path))
    vm = tmp_path / "vm"
    settings = {"EXPERIMENT_NAME": "smoke", "RUNS_FILE": "runs/icv/runs.parquet"}
    run_id = save_run(settings, {"dev_all": 0.5}, method="icv", output_dir=str(vm))
    save_partial("smoke", settings, {"scored": ["0.3"]}, output_dir=str(vm))
    save_partial("earlier_notebook", {"EXPERIMENT_NAME": "earlier_notebook"}, {}, output_dir=str(vm))
    state = {"output_dir": str(tmp_path / "downloaded"), "filed": [], "runs_root": str(tmp_path / "smoke")}

    colab_run.collect_results(FakeColab(vm), state, settings)
    assert sorted(os.listdir(state["output_dir"])) == [f"{run_id}_row.json", "partial_smoke.json"]
    assert os.listdir(tmp_path / ".colab_work" / "partials") == ["partial_smoke.json"]

    executed = tmp_path / "executed.ipynb"
    executed.write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    colab_run.file_runs(state, str(executed))
    filed = pd.read_parquet(tmp_path / "smoke" / "icv" / "runs.parquet")
    assert list(filed.run_id) == [run_id] and os.path.exists(tmp_path / "smoke" / "icv" / "01_smoke.ipynb")
    assert os.listdir(tmp_path / ".colab_work" / "partials") == []   # filed: the partial results are done with

    quick_test = {"runs_file": "runs/icv/runs.parquet", "settings": {"QUICK_TEST": 3}}   # never into runs/
    assert colab_run.filing_path(quick_test, None) == str(tmp_path / ".colab_work/quick_tests/icv/runs.parquet")
    assert colab_run.filing_path({**quick_test, "settings": {"QUICK_TEST": None}}, None) == str(tmp_path / "runs/icv/runs.parquet")


def test_runner_waits_for_a_cell_still_running_on_the_vm(tmp_path, monkeypatch):
    """A cell whose `colab exec` call was lost (or found on resume) is read if done, waited for if started, and run
    again only if it never started: never twice."""
    import pytest

    class VM(FakeColab):
        polls = 0

        def list_dir(self, remote):
            self.polls += 1
            if self.polls == 3:   # the cell finishes while the runner waits
                (self.folder / "nb_cell001.done").write_text(json.dumps({"status": "ok", "figures": 0}))
            return super().list_dir(remote)

        def status(self):
            return "Status: BUSY"

    monkeypatch.setattr(colab_run.time, "sleep", lambda seconds: None)
    notebook = tmp_path / "nb.ipynb"
    notebook.write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    vm = tmp_path / "vm"
    vm.mkdir()
    runner = colab_run.NotebookRunner(VM(vm), str(notebook), "/content/_run/x", str(tmp_path / "cells"))
    launched = []
    runner.launch = lambda index, script: launched.append(index)   # every call is lost (no done line)
    (vm / "nb_cell001.started").write_text("")
    assert runner.run_cell(1, "x = 1", resume=True) == {"status": "ok", "figures": 0} and launched == []

    with pytest.raises(colab_run.DriverError):   # never started: run again, up to 4 times
        runner.run_cell(2, "x = 2")
    assert launched == [2, 2, 2, 2]


def test_set_values_and_overrides():
    import pytest

    overrides = colab_run.parse_overrides(["EPOCHS=4", "MODE=gate", 'NAME="a b"', "STEER_LAYERS=[16, 17]", "X=None"])
    assert overrides == {"EPOCHS": 4, "MODE": "gate", "NAME": "a b", "STEER_LAYERS": [16, 17], "X": None}
    for bad in ["LORA_LAYERS=range(20, 28)", "EPOCHS", "LAYERS={1, 2}", "SCORE_TEST=false"]:   # code, no value, not
        # JSON, lowercase false (the text 'false' would count as true): refused
        with pytest.raises(SystemExit):
            colab_run.parse_overrides([bad])
    source = 'NEUTRAL = "λλλλ"   # λ comment\nEPOCHS = 5   # λ\n'
    changed = colab_run.set_values(source, {"NEUTRAL": "x", "EPOCHS": 2})   # non-ASCII before the comment
    namespace = {}
    exec(changed, namespace)
    assert namespace["NEUTRAL"] == "x" and namespace["EPOCHS"] == 2 and "# λ comment" in changed


def test_notebooks_parse_and_use_known_names(tmp_path):
    """Every notebook's code cells, joined (IPython `!` lines dropped), pass pyflakes: no syntax errors, no unknown names."""
    notebooks = sorted(glob.glob(os.path.join(REPO, "notebooks/*.ipynb")))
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
