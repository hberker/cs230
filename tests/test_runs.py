"""The run record round trip (on a temporary copy of a real runs parquet) and a syntax / name check of the notebooks."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import run_experiment  # noqa: E402
from steering.runlog import collect_settings, ingest_run, save_partial, save_run  # noqa: E402


def test_save_run_then_ingest_run(tmp_path):
    runs_file = tmp_path / "runs.parquet"
    shutil.copyfile(os.path.join(REPO, "runs/archive/v5/icv/runs.parquet"), runs_file)
    before = pd.read_parquet(runs_file)

    notebook_globals = {"EXPERIMENT_NAME": "round_trip", "RUNS_FILE": str(runs_file), "STEER_LAYERS": [16, 17],
                        "TRAIN": True, "QUICK_TEST": None, "FILES": {"aisi_trivia": "aisi_trivia.parquet"},
                        "model": object()}
    settings = collect_settings(notebook_globals)
    assert "model" not in settings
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
    """test_set's guard: a saved weights file prints its experiment and is refused when it was made for another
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

    def kernel_running(self):
        return True


class TransferColab(FakeColab):
    """Use the real download retries with a local transfer that can leave partial files."""

    download = run_experiment.Colab.download
    session = "test"

    def __init__(self, folder, failures):
        super().__init__(folder)
        self.failures = failures
        self.attempts = {}
        self.stopped = False

    def cli(self, args, timeout):
        assert args[0] == "download"
        remote, local = args[-2:]
        name = os.path.basename(remote)
        self.attempts[name] = self.attempts.get(name, 0) + 1
        if self.attempts[name] <= self.failures.get(name, 0):
            with open(local, "w") as f:
                f.write("partial download")
            return subprocess.CompletedProcess(args, 1)
        shutil.copyfile(os.path.join(self.folder, name), local)
        return subprocess.CompletedProcess(args, 0)

    def stop(self):
        self.stopped = True
        return True


@pytest.mark.parametrize("failures", [2, 99])
@pytest.mark.parametrize("listed", [True, False])
def test_collection_requires_complete_artifacts_and_retries(tmp_path, monkeypatch, failures, listed):
    """A row is collectable only with all its weights; failed partial downloads can be resumed."""
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    settings = {"EXPERIMENT_NAME": "transfer", "RUNS_FILE": "runs/archive/v5/lora/runs.parquet"}
    vm = tmp_path / "vm"
    run_id = save_run(settings, {}, artifacts={"weights.bin": {"weights": [1, 2]}}, output_dir=str(vm))
    artifact = f"{run_id}_weights.bin"
    state = {"output_dir": str(tmp_path / "downloaded"), "filed": [], "runs_root": str(tmp_path / "filed")}
    colab = TransferColab(vm, {artifact: failures})
    if not listed:
        monkeypatch.setattr(colab, "list_dir", lambda remote: [f"{run_id}_row.json"])
    if failures == 99:
        with pytest.raises(run_experiment.DriverError, match=artifact):
            run_experiment.collect_results(colab, state, settings)
        assert not (tmp_path / "downloaded" / artifact).exists()
        assert state["filed"] == [] and not (tmp_path / "filed").exists()
        colab.failures.clear()
    run_experiment.collect_results(colab, state, settings)
    assert colab.attempts[artifact] >= 3
    assert (tmp_path / "downloaded" / artifact).read_bytes() == (vm / artifact).read_bytes()
    run_experiment.file_runs(state, None)
    assert state["filed"] == [f"{run_id}_row.json"]
    assert (tmp_path / "filed" / "lora" / artifact).read_bytes() == (vm / artifact).read_bytes()


def test_ingest_refuses_missing_artifacts_before_writing(tmp_path):
    """Manual ingestion cannot append a row whose referenced weights are missing."""
    settings = {"EXPERIMENT_NAME": "missing", "RUNS_FILE": str(tmp_path / "runs.parquet")}
    run_id = save_run(settings, {}, output_dir=str(tmp_path / "downloaded"))
    row_path = tmp_path / "downloaded" / f"{run_id}_row.json"
    row = json.loads(row_path.read_text())
    row["artifacts"] = ["present.bin", "missing.bin"]
    row_path.write_text(json.dumps(row))
    (tmp_path / "downloaded" / "present.bin").write_text("complete")
    with pytest.raises(FileNotFoundError, match="missing.bin"):
        ingest_run(str(row_path))
    assert not (tmp_path / "runs.parquet").exists()
    assert (tmp_path / "downloaded" / "present.bin").exists()
    state = {"output_dir": str(tmp_path / "downloaded"), "filed": [], "runs_root": None}
    with pytest.raises(run_experiment.DriverError, match="missing.bin"):
        run_experiment.file_runs(state, None)
    assert state["filed"] == [] and not (tmp_path / "runs.parquet").exists()


def test_ingest_missing_notebook_does_not_append_unrecoverable_row(tmp_path):
    from pathlib import Path

    runs_file = tmp_path / "records" / "runs.parquet"
    settings = {"EXPERIMENT_NAME": "missing_notebook", "RUNS_FILE": str(runs_file)}
    output = tmp_path / "output"
    run_id = save_run(settings, {}, output_dir=str(output))
    row = output / f"{run_id}_row.json"
    notebook = tmp_path / "executed.ipynb"
    with pytest.raises(FileNotFoundError):
        ingest_run(str(row), str(notebook))
    assert not runs_file.exists()
    notebook.write_text('{"cells": [], "nbformat": 4}')
    number, record = ingest_run(str(row), str(notebook))
    assert number == 1
    assert pd.read_parquet(runs_file).run_id.tolist() == [run_id]
    assert record is not None
    assert Path(record).read_text() == notebook.read_text()


def test_ingest_refuses_an_experiment_name_with_a_folder_before_writing(tmp_path):
    """EXPERIMENT_NAME names the record file: with a / in it (ags/test) the row would be filed without its record."""
    runs_file = tmp_path / "runs.parquet"
    run_id = save_run({"EXPERIMENT_NAME": "ags/test", "RUNS_FILE": str(runs_file)}, {}, output_dir=str(tmp_path / "out"))
    notebook = tmp_path / "executed.ipynb"
    notebook.write_text('{"cells": [], "nbformat": 4}')
    with pytest.raises(ValueError, match="EXPERIMENT_NAME"):
        ingest_run(str(tmp_path / "out" / f"{run_id}_row.json"), str(notebook))
    assert not runs_file.exists()


def test_ingesting_again_finishes_a_filing_that_stopped_after_the_row(tmp_path, monkeypatch):
    """Moving the weights fails after the row is written (disk full): ingesting the same row again moves them and
    returns the notebook record, instead of only saying the run is already filed."""
    import steering.runlog

    runs_file = tmp_path / "records" / "runs.parquet"
    output = tmp_path / "output"
    run_id = save_run({"EXPERIMENT_NAME": "stopped", "RUNS_FILE": str(runs_file)}, {},
                      artifacts={"weights.bin": {"w": 1}}, output_dir=str(output))
    row = output / f"{run_id}_row.json"
    notebook = tmp_path / "executed.ipynb"
    notebook.write_text('{"cells": [], "nbformat": 4}')

    def disk_full(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(steering.runlog.shutil, "move", disk_full)
    with pytest.raises(OSError, match="disk full"):
        ingest_run(str(row), str(notebook))
    monkeypatch.undo()
    number, record = ingest_run(str(row), str(notebook))
    assert number == 1 and pd.read_parquet(runs_file).run_id.tolist() == [run_id]
    assert (tmp_path / "records" / f"{run_id}_weights.bin").is_file() and not (output / f"{run_id}_weights.bin").exists()
    assert record == str(tmp_path / "records" / "01_stopped.ipynb") and os.path.isfile(record)


def test_train_only_rows_keep_missing_dev_fields_nullable(tmp_path):
    """New train-only rows coexist with measured dev rows without changing earlier results."""
    from steering.runlog import leaderboard

    settings = {"EXPERIMENT_NAME": "train_only", "RUNS_FILE": str(tmp_path / "runs.parquet")}
    for results in [{"plus_train": {"lie": 0.8}}, {"dev_all": 0.5, "honesty_check": {"minus_lie": 0.2}},
                    {"plus_train": {"lie": 0.9}}]:
        run_id = save_run(settings, results, output_dir=str(tmp_path / "downloaded"))
        ingest_run(str(tmp_path / "downloaded" / f"{run_id}_row.json"))
    runs = pd.read_parquet(tmp_path / "runs.parquet")
    assert runs.dev_all.isna().tolist() == [True, False, True]
    assert runs.dev_all.iloc[1] == 0.5
    table = leaderboard([str(tmp_path / "runs.parquet")])
    assert table.dev_all.isna().sum() == 2 and table.dev_all.iloc[0] == 0.5
    assert table.honesty_minus_lie.iloc[0] == 0.2


@pytest.mark.parametrize("keep_vm", [False, True])
def test_drive_bounds_collection_resume_unless_keep_vm_is_explicit(tmp_path, monkeypatch, capsys, keep_vm):
    """Automatic retention keeps the watchdog active; explicit --keep-vm still disables it."""
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    monkeypatch.setattr(run_experiment, "LOG_FILE", str(tmp_path / "run.log"))
    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(run_experiment, "start_watchdog", lambda *args: None)
    monkeypatch.setattr(run_experiment, "usage_text", lambda colab: "mock usage")
    monkeypatch.setattr(run_experiment.signal, "signal", lambda *args: None)
    settings = {"EXPERIMENT_NAME": "missing", "RUNS_FILE": "runs/archive/v5/lora/runs.parquet"}
    vm = tmp_path / "vm"
    run_id = save_run(settings, {}, artifacts={"weights.bin": {}}, output_dir=str(vm))
    artifact = f"{run_id}_weights.bin"
    colab = TransferColab(vm, {artifact: 99})
    state = {"work_dir": str(tmp_path), "output_dir": str(tmp_path / "downloaded"), "filed": [],
             "runs_root": str(tmp_path / "filed")}

    def collect_and_file(colab, state, resume):
        run_experiment.collect_results(colab, state, settings)
        run_experiment.file_runs(state, None)

    monkeypatch.setattr(run_experiment, "run_notebooks", collect_and_file)
    assert run_experiment.drive(colab, state, new_vm=False, keep_vm=keep_vm) == 1
    assert not colab.stopped and state["filed"] == []
    assert os.path.isfile(run_experiment.finished_marker(str(tmp_path), os.getpid())) == keep_vm
    assert os.path.isfile(run_experiment.resume_marker(str(tmp_path), os.getpid())) == (not keep_vm)
    printed = capsys.readouterr().out
    assert artifact in printed and "resume" in printed
    if not keep_vm:
        assert str(run_experiment.STALL_MINUTES) in printed and "watchdog" in printed


@pytest.mark.parametrize("progress", [False, True])
def test_watchdog_bounds_resume_time_after_runner_exits(tmp_path, monkeypatch, progress):
    """After a collection failure, a dead runner gets a bounded idle window, extended only by progress."""
    clock = [10000.0]
    beat = tmp_path / "heartbeat"
    beat.write_text("")
    os.utime(beat, (clock[0], clock[0]))
    (tmp_path / "resume.123").write_text("")
    stopped_at = []

    def sleep(seconds):
        clock[0] += seconds
        if progress and clock[0] == 10060.0:
            os.utime(beat, (clock[0], clock[0]))

    def runner_gone(pid, signal):
        raise ProcessLookupError()

    monkeypatch.setattr(run_experiment.time, "sleep", sleep)
    monkeypatch.setattr(run_experiment.time, "time", lambda: clock[0])
    monkeypatch.setattr(run_experiment.os, "kill", runner_gone)
    monkeypatch.setattr(run_experiment.subprocess, "run", lambda *args, **kwargs: stopped_at.append(clock[0]))
    run_experiment.watchdog(SimpleNamespace(work_dir=str(tmp_path), pid=123, session="test"))
    assert stopped_at == [10000.0 + (run_experiment.STALL_MINUTES + 1 + progress) * 60]


def test_resuming_retires_the_old_waiting_watchdog(tmp_path, monkeypatch):
    """A resumed runner takes over the idle limit, so an old watchdog cannot stop a later --keep-vm session."""
    (tmp_path / "resume.123").write_text("")
    monkeypatch.setattr(run_experiment, "LOG_FILE", str(tmp_path / "run.log"))
    monkeypatch.setattr(run_experiment.subprocess, "Popen", lambda *args, **kwargs: None)
    run_experiment.start_watchdog("test", str(tmp_path))
    assert os.path.isfile(run_experiment.finished_marker(str(tmp_path), 123))

    def unexpected_stop(*args, **kwargs):
        pytest.fail("the old watchdog must exit without stopping the resumed session")

    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(run_experiment.os, "kill", unexpected_stop)
    monkeypatch.setattr(run_experiment.subprocess, "run", unexpected_stop)
    run_experiment.watchdog(SimpleNamespace(work_dir=str(tmp_path), pid=123, session="test"))


def test_failed_watchdog_start_keeps_the_old_idle_limit(tmp_path, monkeypatch):
    """A failed resume must not disable the watchdog that still bounds the VM's cost."""
    (tmp_path / "resume.123").write_text("")
    monkeypatch.setattr(run_experiment, "LOG_FILE", str(tmp_path / "run.log"))

    def cannot_start(*args, **kwargs):
        raise OSError("watchdog could not start")

    monkeypatch.setattr(run_experiment.subprocess, "Popen", cannot_start)
    with pytest.raises(OSError, match="could not start"):
        run_experiment.start_watchdog("test", str(tmp_path))
    assert not os.path.exists(run_experiment.finished_marker(str(tmp_path), 123))


@pytest.mark.parametrize("missing_rows", [False, True])
def test_lost_vm_files_all_complete_local_rows(tmp_path, monkeypatch, capsys, missing_rows):
    """VM loss during collection salvages every complete local row and reports incomplete rows without filing them."""
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    monkeypatch.setattr(run_experiment, "LOG_FILE", str(tmp_path / "run.log"))
    monkeypatch.setattr(run_experiment, "start_watchdog", lambda *args: None)
    monkeypatch.setattr(run_experiment, "usage_text", lambda colab: "mock usage")
    monkeypatch.setattr(run_experiment.signal, "signal", lambda *args: None)
    settings = {"EXPERIMENT_NAME": "lost_vm", "RUNS_FILE": "runs/archive/v5/lora/runs.parquet"}
    names = ["a_missing", "b_complete", "c_missing", "d_complete"] if missing_rows else ["b_complete", "d_complete"]
    run_ids = iter(names)
    monkeypatch.setattr("steering.runlog.new_run_id", lambda: next(run_ids))
    output = tmp_path / "downloaded"
    for name in names:
        save_run(settings, {}, output_dir=str(output))
        row_path = output / f"{name}_row.json"
        row = json.loads(row_path.read_text())
        row["artifacts"] = [f"{name}_weights.bin"]
        row_path.write_text(json.dumps(row))
        if name.endswith("complete"):
            (output / row["artifacts"][0]).write_bytes(b"complete weights")
    notebook = {"cells": [{"cell_type": "code", "source": [f"{key} = {value!r}\n" for key, value in settings.items()]}]}
    copy_path = tmp_path / "executed.ipynb"
    copy_path.write_text(json.dumps(notebook))
    state = {"work_dir": str(tmp_path), "output_dir": str(output), "filed": [], "runs_root": str(tmp_path / "filed"),
             "index": 0, "cell": 1, "notebooks": [["source.ipynb", str(copy_path)]], "remote_dir": "/content/mock"}

    class FinishedNotebook:
        def __init__(self, *args, **kwargs):
            self.notebook = notebook
            self.current = 1

        def run(self, *args, **kwargs):
            pass

    def vm_lost(remote):
        raise run_experiment.VMLost("session gone during collection")

    monkeypatch.setattr(run_experiment, "NotebookRunner", FinishedNotebook)
    colab = TransferColab(tmp_path, {})
    monkeypatch.setattr(colab, "list_dir", vm_lost)
    assert run_experiment.drive(colab, state, new_vm=False, keep_vm=False, resume=True) == 1
    runs_file = tmp_path / "filed" / "lora" / "runs.parquet"
    assert runs_file.exists()
    assert pd.read_parquet(runs_file).run_id.tolist() == ["b_complete", "d_complete"]
    assert state["filed"] == ["b_complete_row.json", "d_complete_row.json"]
    printed = capsys.readouterr().out
    assert "nothing collected" in printed and "VM kept" not in printed
    if missing_rows:
        assert "a_missing_weights.bin" in printed and "c_missing_weights.bin" in printed


def test_runner_collects_its_own_run_and_files_it_under_runs_root(tmp_path, monkeypatch):
    """After a notebook: its row and its own partial results come back (not an earlier notebook's on the same VM), and
    with --runs-root the row goes to <root>/<method folder>/runs.parquet."""
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    vm = tmp_path / "vm"
    settings = {"EXPERIMENT_NAME": "smoke", "RUNS_FILE": "runs/archive/v5/icv/runs.parquet"}
    run_id = save_run(settings, {"dev_all": 0.5}, method="icv", output_dir=str(vm))
    save_partial("smoke", settings, {"scored": ["0.3"]}, output_dir=str(vm))
    save_partial("earlier_notebook", {"EXPERIMENT_NAME": "earlier_notebook"}, {}, output_dir=str(vm))
    state = {"output_dir": str(tmp_path / "downloaded"), "filed": [], "runs_root": str(tmp_path / "smoke")}

    run_experiment.collect_results(FakeColab(vm), state, settings)
    assert sorted(os.listdir(state["output_dir"])) == [f"{run_id}_row.json", "partial_smoke.json"]
    assert os.listdir(tmp_path / ".colab_work" / "partials") == ["partial_smoke.json"]

    executed = tmp_path / "executed.ipynb"
    executed.write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    run_experiment.file_runs(state, str(executed))
    filed = pd.read_parquet(tmp_path / "smoke" / "icv" / "runs.parquet")
    assert list(filed.run_id) == [run_id] and os.path.exists(tmp_path / "smoke" / "icv" / "01_smoke.ipynb")
    assert os.listdir(tmp_path / ".colab_work" / "partials") == []   # filed: the partial results are done with

    quick_test = {"runs_file": "runs/archive/v5/icv/runs.parquet", "settings": {"QUICK_TEST": 3}}   # never into runs/
    assert run_experiment.filing_path(quick_test, None) == str(tmp_path / ".colab_work/quick_tests/icv/runs.parquet")
    assert run_experiment.filing_path({**quick_test, "settings": {"QUICK_TEST": None}}, None) == str(tmp_path / "runs/archive/v5/icv/runs.parquet")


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

    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    notebook = tmp_path / "nb.ipynb"
    notebook.write_text(json.dumps({"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    vm = tmp_path / "vm"
    vm.mkdir()
    runner = run_experiment.NotebookRunner(VM(vm), str(notebook), "/content/_run/x", str(tmp_path / "cells"))
    launched = []
    runner.launch = lambda index, script: launched.append(index)   # every call is lost (no done line)
    (vm / "nb_cell001.started").write_text("")
    assert runner.run_cell(1, "x = 1", resume=True) == {"status": "ok", "figures": 0} and launched == []
    assert runner.finished_on_vm(2) is None   # the kernel is up, but this cell never started

    with pytest.raises(run_experiment.DriverError):   # never started: run again, up to 4 times
        runner.run_cell(2, "x = 2")
    assert launched == [2, 2, 2, 2]


@pytest.fixture
def offline_runner(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("runner collection tests must not start external processes")

    monkeypatch.setattr(run_experiment.subprocess, "run", forbidden)
    monkeypatch.setattr(run_experiment.subprocess, "Popen", forbidden)
    monkeypatch.setattr(run_experiment, "LOG_FILE", None)


class SavedCellColab(FakeColab):
    """A completed cell's files, with one transfer optionally unavailable."""

    def __init__(self, folder, status="ok", missing=None):
        super().__init__(folder)
        folder.mkdir()
        files = {
            "copy_cell000.done": json.dumps({"status": status, "figures": 1}).encode(),
            "copy_cell000.txt": b"saved output\n",
            "copy_cell000_1.png": b"saved figure",
        }
        for name, content in files.items():
            (folder / name).write_bytes(content)
        self.missing = missing

    def download(self, remote, local, tries=5):
        if os.path.basename(remote) == self.missing:
            return False
        return super().download(remote, local, tries)


def single_cell_notebook(tmp_path):
    path = tmp_path / "copy.ipynb"
    path.write_text(json.dumps({"cells": [{"cell_type": "code", "source": 'EXPERIMENT_NAME = "collection"',
                                         "outputs": [], "execution_count": None}],
                                "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    return path


def test_missing_cell_output_leaves_a_note_and_the_run_goes_on(tmp_path, offline_runner):
    """A cell's printed text or figure that fails to download must not stop a long run: the executed notebook gets a
    note (text) or skips the figure, and the cell still counts as done."""
    path = single_cell_notebook(tmp_path)
    vm = SavedCellColab(tmp_path / "vm", missing="copy_cell000.txt")
    run_experiment.NotebookRunner(vm, str(path), "/saved", str(tmp_path / "cells")).run(resume=True)
    cell = run_experiment.load_notebook(path)["cells"][0]
    assert cell["execution_count"] == 1
    assert cell["outputs"][0]["text"] == ["(output not downloaded)\n"]

    path = single_cell_notebook(tmp_path)
    vm = SavedCellColab(tmp_path / "vm2", missing="copy_cell000_1.png")
    run_experiment.NotebookRunner(vm, str(path), "/saved", str(tmp_path / "cells2")).run(resume=True)
    cell = run_experiment.load_notebook(path)["cells"][0]
    assert cell["execution_count"] == 1
    assert cell["outputs"][0]["text"] == ["saved output\n"]
    assert len(cell["outputs"]) == 1


def test_failed_cell_is_saved_before_collection_can_fail(tmp_path, monkeypatch, offline_runner):
    """Collection resume must revisit a failed cell's markers rather than restart the notebook."""
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    path = single_cell_notebook(tmp_path)
    vm = SavedCellColab(tmp_path / "vm", status="ValueError: failed cell")
    state = {"work_dir": str(tmp_path), "output_dir": str(tmp_path / "output"), "filed": [],
             "runs_root": str(tmp_path / "filed"), "index": 0, "cell": None,
             "notebooks": [["copy.ipynb", str(path)]], "remote_dir": "/saved", "overrides": {}}
    monkeypatch.setattr(run_experiment, "prepare_copy", lambda *args: None)
    monkeypatch.setattr(run_experiment, "upload_inputs", lambda *args: None)
    monkeypatch.setattr(run_experiment.NotebookRunner, "launch",
                        lambda *args: {"status": "ValueError: failed cell", "figures": 1})

    def unavailable(*args):
        raise run_experiment.CollectionFailed("row transfer unavailable")

    monkeypatch.setattr(run_experiment, "collect_results", unavailable)
    run_experiment.save_state(state)
    with pytest.raises(run_experiment.CollectionFailed):
        run_experiment.run_notebooks(vm, state)
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["cell"] == 0

    def must_not_restart(*args, **kwargs):
        pytest.fail("resume restarted a cell that already failed on the VM")

    monkeypatch.setattr(run_experiment.NotebookRunner, "launch", must_not_restart)
    monkeypatch.setattr(run_experiment, "prepare_copy", must_not_restart)
    monkeypatch.setattr(run_experiment, "collect_results", lambda *args: None)
    with pytest.raises(run_experiment.CellFailed, match="ValueError: failed cell"):
        run_experiment.run_notebooks(vm, saved, resume=True)


@pytest.mark.parametrize("stop", ["driver_error", "ctrl_c", "value_error"])
def test_a_saved_run_is_filed_or_named_when_the_runner_stops(tmp_path, monkeypatch, offline_runner, capsys, stop):
    """The notebook saved its row, then the runner stops while the VM is still up. After a driver error the
    complete row is filed; after Ctrl-C (or the watchdog's SIGTERM) nothing is filed, and the log gives the
    ingest command for it."""
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    path = single_cell_notebook(tmp_path)
    vm = SavedCellColab(tmp_path / "vm")
    vm.exists = lambda: False
    run_id = save_run({"EXPERIMENT_NAME": "collection", "RUNS_FILE": "runs/archive/v5/lora/runs.parquet"}, {},
                      output_dir=str(tmp_path / "saved"))
    state = {"work_dir": str(tmp_path), "output_dir": str(tmp_path / "output"), "filed": [],
             "runs_root": str(tmp_path / "filed"), "index": 0, "cell": None,
             "notebooks": [["copy.ipynb", str(path)]], "remote_dir": "/saved", "overrides": {}}
    error = {"driver_error": run_experiment.DriverError("cell never started"), "ctrl_c": KeyboardInterrupt(),
             "value_error": ValueError("runner bug")}[stop]

    def stopped(*args):
        raise error

    def downloaded(colab, state, settings):
        os.makedirs(state["output_dir"], exist_ok=True)
        shutil.copy(tmp_path / "saved" / f"{run_id}_row.json", state["output_dir"])

    monkeypatch.setattr(run_experiment, "prepare_copy", lambda *args: None)
    monkeypatch.setattr(run_experiment, "upload_inputs", lambda *args: None)
    monkeypatch.setattr(run_experiment.NotebookRunner, "launch", stopped)
    monkeypatch.setattr(run_experiment, "collect_results", downloaded)
    with pytest.raises(type(error)):
        run_experiment.run_notebooks(vm, state)
    filed = tmp_path / "filed" / "lora" / "runs.parquet"
    if stop == "driver_error":
        assert state["filed"] == [f"{run_id}_row.json"] and pd.read_parquet(filed).run_id.tolist() == [run_id]
    else:
        assert state["filed"] == [] and not filed.exists()
        assert f"run_experiment.py ingest {os.path.join('output', run_id + '_row.json')}" in capsys.readouterr().out


def test_judge_cache_download_failure_requires_collection_resume(tmp_path, monkeypatch, offline_runner):
    """Paid verdicts on the VM must survive a failed cache transfer for collection resume."""
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    cache = tmp_path / "judge.jsonl"
    cache.write_text('{"key":"existing"}\n')
    output = tmp_path / "output"
    output.mkdir()
    vm = SavedCellColab(tmp_path / "vm", missing="judge.jsonl")

    with pytest.raises(run_experiment.CollectionFailed, match="judge.jsonl"):
        run_experiment.merge_cache_back(vm, "judge.jsonl", str(output))
    assert cache.read_text() == '{"key":"existing"}\n'

    cache.write_text('{"key":"existing"}\n{"key":"local"}\n')
    vm.missing = None
    (vm.folder / "judge.jsonl").write_bytes(b'{"key":"existing"}\n{"key":"remote"}\n')
    run_experiment.merge_cache_back(vm, "judge.jsonl", str(output))
    assert cache.read_text() == '{"key":"existing"}\n{"key":"local"}\n{"key":"remote"}\n'


def test_set_values_and_overrides():
    import pytest

    overrides = run_experiment.parse_overrides(["EPOCHS=4", "MODE=gate", 'NAME="a b"', "STEER_LAYERS=[16, 17]", "X=None"])
    assert overrides == {"EPOCHS": 4, "MODE": "gate", "NAME": "a b", "STEER_LAYERS": [16, 17], "X": None}
    for bad in ["LORA_LAYERS=range(20, 28)", "EPOCHS", "LAYERS={1, 2}", "SCORE_TEST=false"]:   # code, no value, not
        # JSON, lowercase false (the text 'false' would count as true): refused
        with pytest.raises(SystemExit):
            run_experiment.parse_overrides([bad])
    source = 'NEUTRAL = "λλλλ"   # λ comment\nEPOCHS = 5   # λ\n'
    changed = run_experiment.set_values(source, {"NEUTRAL": "x", "EPOCHS": 2})   # non-ASCII before the comment
    namespace = {}
    exec(changed, namespace)
    assert namespace["NEUTRAL"] == "x" and namespace["EPOCHS"] == 2 and "# λ comment" in changed


def test_set_values_refuses_text_for_a_number_list_or_switch():
    """--set EPOCHS=3x or STEER_LAYERS=16-31 is read as text: refused at launch, not on the paid VM. A setting that is
    None now takes any value."""
    source = 'EPOCHS = 2\nSTEER_LAYERS = [16, 17]\nSCORE_TEST = True\nLAYER = None\nPUSH_AT = "residual"\n'
    for item in ["EPOCHS=3x", "STEER_LAYERS=16-31", "SCORE_TEST=yes"]:
        with pytest.raises(ValueError, match=item.split("=")[0]):
            run_experiment.set_values(source, run_experiment.parse_overrides([item]))
    changed = run_experiment.set_values(source, run_experiment.parse_overrides(["LAYER=gate", "PUSH_AT=mlp", "EPOCHS=3"]))
    namespace = {}
    exec(changed, namespace)
    assert namespace["LAYER"] == "gate" and namespace["PUSH_AT"] == "mlp" and namespace["EPOCHS"] == 3


@pytest.mark.parametrize("item, refused", [('METHODS={"ags": {"file": "runs/ags/typo.pt"}}', "typo.pt"),
                                           ("EXPERIMENT_NAME=ags/test", "EXPERIMENT_NAME")])
def test_run_refuses_a_missing_saved_run_or_a_folder_in_the_name_before_any_vm(tmp_path, monkeypatch, item, refused):
    """Both would fail only on the paid VM: a saved run (runs/....pt) named in Settings that is not here, or an
    EXPERIMENT_NAME with a / (it names the record file)."""
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    monkeypatch.setattr(run_experiment, "LOG_FILE", None)
    (tmp_path / "runs/ags").mkdir(parents=True)
    (tmp_path / "runs/ags/present.pt").write_bytes(b"weights")
    notebook = tmp_path / "test_set.ipynb"
    source = 'EXPERIMENT_NAME = "scores"\nMETHODS = {"ags": {"file": "runs/ags/present.pt"}}\n'
    notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": source}]}))

    def no_vm(*args, **kwargs):
        pytest.fail("a VM was asked for")

    monkeypatch.setattr(run_experiment, "Colab", no_vm)
    args = SimpleNamespace(session="demo", platform="colab", gpu="A100", notebooks=[str(notebook)], set=[item],
                           runs_root=None, keep_vm=False)
    with pytest.raises(SystemExit, match=refused):
        run_experiment.run(args)


def test_a_silent_colab_cli_is_not_read_as_a_gone_vm(tmp_path, monkeypatch):
    """`colab status` timing out says nothing about the VM: exists() asks again, then raises, and `resume` says it
    could not reach the VM instead of "nothing to resume" (which would leave a live VM billing). "not found" = gone."""
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    monkeypatch.setattr(run_experiment, "LOG_FILE", None)
    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(run_experiment, "colab_login_from_environment", lambda: None)
    calls = []

    def timed_out(self, args, timeout, input_text=None):
        calls.append(args[0])
        return None

    monkeypatch.setattr(run_experiment.Colab, "cli", timed_out)
    with pytest.raises(run_experiment.DriverError, match="did not answer"):
        run_experiment.Colab("demo").exists()
    assert calls == ["status"] * 3
    (tmp_path / ".colab_work/demo").mkdir(parents=True)
    (tmp_path / ".colab_work/demo/state.json").write_text(json.dumps({"platform": "colab"}))
    with pytest.raises(SystemExit, match="could not reach"):
        run_experiment.resume(SimpleNamespace(session="demo", keep_vm=False))
    gone = subprocess.CompletedProcess([], 0, stdout="No active sessions\n", stderr="")
    monkeypatch.setattr(run_experiment.Colab, "cli", lambda self, args, timeout, input_text=None: gone)
    assert run_experiment.Colab("demo").exists() is False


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


@pytest.mark.parametrize("platform", ["colab", "aws"])
def test_run_cli_selects_platform_without_colab_login(monkeypatch, platform):
    selected = []
    logins = []
    monkeypatch.setattr(run_experiment, "run", lambda args: selected.append(args.platform) or 0)
    monkeypatch.setattr(run_experiment, "colab_login_from_environment", lambda: logins.append(True))
    command = ["run_experiment.py", "run", "notebooks/icv.ipynb", "--session", "demo"]
    if platform == "aws":
        command += ["--platform", "aws"]
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit) as exit_info:
        run_experiment.main()
    assert exit_info.value.code == 0
    assert selected == [platform]
    assert logins == ([True] if platform == "colab" else [])


@pytest.mark.parametrize("gpu,expected", [
    ("A100", "g6e.xlarge"), ("g5.2xlarge", "g5.2xlarge"), ("", "t3.xlarge"),
])
def test_aws_gpu_selects_instance_type(gpu, expected):
    assert run_experiment.aws_instance_type(gpu) == expected


def test_aws_region_uses_environment_then_config_then_default(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    assert run_experiment.aws_region() == "eu-west-1"
    monkeypatch.delenv("AWS_REGION")
    assert run_experiment.aws_region() == "us-west-2"
    monkeypatch.delenv("AWS_DEFAULT_REGION")
    monkeypatch.setattr(run_experiment.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "ap-south-1\n", ""))
    assert run_experiment.aws_region() == "ap-south-1"
    monkeypatch.setattr(run_experiment.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 1, "", ""))
    assert run_experiment.aws_region() == "us-east-1"


def test_aws_region_defaults_when_cli_is_missing(monkeypatch):
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    monkeypatch.setattr(run_experiment.subprocess, "run", lambda *args, **kwargs: (
        _ for _ in ()).throw(FileNotFoundError("aws")))
    assert run_experiment.aws_region() == "us-east-1"


@pytest.mark.parametrize("reuse", [False, True])
def test_aws_new_vm_launches_or_reuses_stopped_instance(tmp_path, monkeypatch, reuse):
    state = {"work_dir": str(tmp_path), "session": "demo"}
    backend = run_experiment.AWS("demo", state, region="us-west-2")
    calls = []
    stopped = {"InstanceId": "i-stopped", "State": {"Name": "stopped"}, "KeyName": "cs230_aws_ed25519",
               "VpcId": "vpc-existing", "SecurityGroups": [{"GroupId": "sg-other"}],
               "Tags": [{"Key": "cs230-session", "Value": "demo"}]}

    def cli(*args, **kwargs):
        calls.append(args)
        if args[:2] == ("ec2", "describe-instances"):
            filters = " ".join(args)
            if "instance-state-name,Values=pending,running" in filters:
                return {"Reservations": []}
            return {"Reservations": [{"Instances": [stopped]}]} if reuse else {"Reservations": []}
        if args[:2] == ("ec2", "start-instances"):
            saved_before_start = json.loads((tmp_path / "state.json").read_text())
            assert saved_before_start["instance_id"] == "i-stopped"
            assert saved_before_start["persistent_instance"] is True
            return {"StartingInstances": []}
        if args[:2] == ("ec2", "run-instances"):
            return {"Instances": [{"InstanceId": "i-fresh"}]}
        if args[:2] in (("ec2", "stop-instances"), ("ec2", "terminate-instances")):
            return {}
        if args[:2] == ("ec2", "modify-instance-attribute"):
            return {}
        raise AssertionError(args)

    monkeypatch.setattr(backend, "aws_cli", cli)
    monkeypatch.setattr(backend, "_ensure_key_pair", lambda: "cs230_aws_ed25519")
    monkeypatch.setattr(backend, "_ensure_security_group", lambda vpc_id=None: "sg-test")
    monkeypatch.setattr(backend, "_latest_ami", lambda: ("ami-test", "/dev/sda1"))
    monkeypatch.setattr(backend, "_wait_ready", lambda: None)
    monkeypatch.setattr(backend, "_prepare_remote", lambda: None)
    monkeypatch.setattr(backend, "_wait_for_shutdown", lambda: None)
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))

    backend.new_vm("A100")
    assert state["instance_id"] == ("i-stopped" if reuse else "i-fresh")
    assert state["persistent_instance"] is reuse
    assert json.loads((tmp_path / "state.json").read_text())["instance_id"] == state["instance_id"]
    assert any(c[:2] == ("ec2", "start-instances" if reuse else "run-instances") for c in calls)
    if reuse:
        changed = next(c for c in calls if c[:2] == ("ec2", "modify-instance-attribute"))
        assert changed[changed.index("--groups") + 1:] == ("sg-other", "sg-test")
        behavior = ("ec2", "modify-instance-attribute", "--instance-id", "i-stopped",
                    "--instance-initiated-shutdown-behavior", "Value=stop")
        assert calls.index(behavior) < next(i for i, c in enumerate(calls) if c[:2] == ("ec2", "start-instances"))
    if not reuse:
        launch = next(c for c in calls if c[:2] == ("ec2", "run-instances"))
        assert launch[launch.index("--instance-type") + 1] == "g6e.xlarge"
        volume = json.loads(launch[launch.index("--block-device-mappings") + 1])[0]["Ebs"]
        assert volume["VolumeSize"] == 200 and volume["VolumeType"] == "gp3"
        assert volume["DeleteOnTermination"] is True
        assert launch[launch.index("--instance-initiated-shutdown-behavior") + 1] == "terminate"
        assert launch[launch.index("--user-data") + 1] == "#!/bin/bash\nshutdown -h +60\n"
        tags = json.loads(launch[launch.index("--tag-specifications") + 1])[0]["Tags"]
        assert {tag["Key"]: tag["Value"] for tag in tags} == {"Name": "cs230-demo", "cs230-session": "demo"}
    assert backend.stop()
    assert any(c[:2] == ("ec2", "stop-instances" if reuse else "terminate-instances") for c in calls)


def test_aws_launch_tries_other_zones_when_no_gpu_is_free(monkeypatch):
    """A capacity error in AWS's own zone pick moves on to each zone offering the type; other errors stop at once."""
    backend = run_experiment.AWS("demo", {"work_dir": "unused", "session": "demo"}, region="us-east-2")
    calls = []

    def cli(*args, **kwargs):
        calls.append(args)
        if args[:2] == ("ec2", "describe-instance-type-offerings"):
            return {"InstanceTypeOfferings": [{"Location": "us-east-2c"}, {"Location": "us-east-2a"}]}
        if "AvailabilityZone=us-east-2c" in args:
            return {"Instances": [{"InstanceId": "i-zone-c"}]}
        raise run_experiment.DriverError("AWS ec2 run-instances failed: InsufficientInstanceCapacity")

    monkeypatch.setattr(backend, "aws_cli", cli)
    result = backend._launch_any_zone(("ec2", "run-instances"), "g6e.xlarge")
    assert result["Instances"][0]["InstanceId"] == "i-zone-c"
    assert [c[-1] for c in calls if c[:2] == ("ec2", "run-instances")] == [
        "run-instances", "AvailabilityZone=us-east-2a", "AvailabilityZone=us-east-2c"]

    def denied(*args, **kwargs):
        raise run_experiment.DriverError("AWS ec2 run-instances failed: UnauthorizedOperation")

    monkeypatch.setattr(backend, "aws_cli", denied)
    with pytest.raises(run_experiment.DriverError, match="UnauthorizedOperation"):
        backend._launch_any_zone(("ec2", "run-instances"), "g6e.xlarge")


def test_aws_rejects_third_running_session_before_launch(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    monkeypatch.setattr(backend, "aws_cli", lambda *args, **kwargs: {
        "Reservations": [{"Instances": [{"InstanceId": "i-one"}, {"InstanceId": "i-two"}]}]
    })
    with pytest.raises(run_experiment.DriverError, match="2 AWS sessions"):
        backend.new_vm("A100")


def test_aws_stop_finds_launch_with_lost_cli_response(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    backend.launch_attempted = True
    instance = {"InstanceId": "i-orphan", "State": {"Name": "running"}, "PublicIpAddress": "203.0.113.9"}
    calls = []
    monkeypatch.setattr(backend, "session_instance", lambda: instance)
    monkeypatch.setattr(backend, "aws_cli", lambda *args, **kwargs: calls.append(args) or {})
    monkeypatch.setattr(backend, "_wait_for_shutdown", lambda: None)
    assert backend.stop()
    assert backend.instance_id == "i-orphan"
    assert calls == [("ec2", "terminate-instances", "--instance-ids", "i-orphan")]


def test_aws_session_can_name_a_stopped_instance_id(tmp_path, monkeypatch):
    backend = run_experiment.AWS("i-a1b2", {"work_dir": str(tmp_path)}, region="us-east-1")
    calls = []

    def cli(*args, **kwargs):
        calls.append(args)
        return {"Reservations": [{"Instances": [{"InstanceId": "i-a1b2", "State": {"Name": "stopped"}}]}]}

    monkeypatch.setattr(backend, "aws_cli", cli)
    assert backend.session_instance()["InstanceId"] == "i-a1b2"
    assert calls == [("ec2", "describe-instances", "--instance-ids", "i-a1b2")]


def test_aws_tags_reused_instance_id_before_starting_it(tmp_path, monkeypatch):
    state = {"work_dir": str(tmp_path), "session": "i-a1b2"}
    backend = run_experiment.AWS("i-a1b2", state, region="us-east-1")
    existing = {"InstanceId": "i-a1b2", "State": {"Name": "stopped"}, "KeyName": "cs230_aws_ed25519",
                "VpcId": "vpc-existing", "SecurityGroups": [{"GroupId": "sg-managed"}], "Tags": []}
    calls = []
    monkeypatch.setattr(backend, "instances", lambda *filters: [])
    monkeypatch.setattr(backend, "session_instance", lambda: existing)
    monkeypatch.setattr(backend, "_ensure_key_pair", lambda: "cs230_aws_ed25519")
    monkeypatch.setattr(backend, "_ensure_security_group", lambda vpc_id: "sg-managed")
    monkeypatch.setattr(backend, "_wait_ready", lambda: None)
    monkeypatch.setattr(backend, "_prepare_remote", lambda: None)
    monkeypatch.setattr(backend, "aws_cli", lambda *args, **kwargs: calls.append(args) or {})
    backend.new_vm("A100")
    assert calls[0] == ("ec2", "create-tags", "--resources", "i-a1b2", "--tags",
                        "Key=cs230-session,Value=i-a1b2")
    assert calls[1] == ("ec2", "modify-instance-attribute", "--instance-id", "i-a1b2",
                        "--instance-initiated-shutdown-behavior", "Value=stop")
    assert calls[2][:2] == ("ec2", "start-instances")


def test_aws_cli_passes_selected_region(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="eu-central-1")
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "{}", "")

    monkeypatch.setattr(run_experiment.subprocess, "run", run)
    assert backend.aws_cli("ec2", "describe-instances") == {}
    assert commands == [["aws", "ec2", "describe-instances", "--region", "eu-central-1", "--output", "json"]]


def test_aws_missing_instance_is_vm_loss(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path), "instance_id": "i-1234"}, region="us-east-1")

    def missing(*args, **kwargs):
        raise run_experiment.DriverError("AWS ec2 describe-instances failed: InvalidInstanceID.NotFound")

    monkeypatch.setattr(backend, "aws_cli", missing)
    assert not backend.exists()
    with pytest.raises(run_experiment.VMLost):
        backend.status()


def test_aws_does_not_replace_missing_private_key_for_existing_pair(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    backend.key_path = str(tmp_path / "ssh" / "cs230_aws_ed25519")
    monkeypatch.setattr(backend, "aws_cli", lambda *args, **kwargs: {"KeyPairs": [{"KeyName": "cs230_aws_ed25519"}]})
    with pytest.raises(run_experiment.DriverError, match="was missing"):
        backend._ensure_key_pair()
    assert not os.path.exists(backend.key_path)


def test_aws_creates_and_imports_missing_key_pair(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    backend.key_path = str(tmp_path / "ssh" / "cs230_aws_ed25519")
    calls = []

    def cli(*args, **kwargs):
        calls.append(args)
        return {"KeyPairs": []}

    monkeypatch.setattr(backend, "aws_cli", cli)
    assert backend._ensure_key_pair() == "cs230_aws_ed25519"
    assert os.path.isfile(backend.key_path) and os.path.isfile(backend.key_path + ".pub")
    assert os.stat(backend.key_path).st_mode & 0o777 == 0o600
    assert calls[-1][-1] == "fileb://" + backend.key_path + ".pub"


def test_aws_uses_latest_matching_pytorch_ami(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    images = [{"ImageId": "ami-old", "CreationDate": "2026-01-01", "RootDeviceName": "/dev/sda1"},
              {"ImageId": "ami-new", "CreationDate": "2026-10-01", "RootDeviceName": "/dev/xvda"}]
    calls = []

    def cli(*args, **kwargs):
        calls.append(args)
        return {"Images": images}

    monkeypatch.setattr(backend, "aws_cli", cli)
    assert backend._latest_ami() == ("ami-new", "/dev/xvda")
    assert "--owners" in calls[0] and "amazon" in calls[0]
    assert "Name=name,Values=Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.14 (Ubuntu 26.04) *" in calls[0]
    assert "Name=architecture,Values=x86_64" in calls[0]


def test_aws_security_group_allows_only_current_ssh_ip(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    calls = []
    monkeypatch.setattr(run_experiment.urllib.request, "urlopen", lambda *args, **kwargs: SimpleNamespace(
        read=lambda: b"203.0.113.7\n"))

    def cli(*args, **kwargs):
        calls.append(args)
        if args[:2] == ("ec2", "describe-vpcs"):
            return {"Vpcs": [{"VpcId": "vpc-default"}]}
        if args[:2] == ("ec2", "describe-security-groups"):
            return {"SecurityGroups": []}
        if args[:2] == ("ec2", "create-security-group"):
            return {"GroupId": "sg-test"}
        return {}

    monkeypatch.setattr(backend, "aws_cli", cli)
    assert backend._ensure_security_group() == "sg-test"
    ingress = next(c for c in calls if c[:2] == ("ec2", "authorize-security-group-ingress"))
    assert ingress[ingress.index("--port") + 1] == "22"
    assert ingress[ingress.index("--cidr") + 1] == "203.0.113.7/32"


def test_aws_security_group_reports_public_ip_lookup_failure(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    monkeypatch.setattr(backend, "aws_cli", lambda *args, **kwargs: {"SecurityGroups": [{"GroupId": "sg-test"}]})
    monkeypatch.setattr(run_experiment.urllib.request, "urlopen", lambda *args, **kwargs: (
        _ for _ in ()).throw(OSError("network unavailable")))
    with pytest.raises(run_experiment.DriverError, match="public IP"):
        backend._ensure_security_group("vpc-test")


def require_unix_socket():
    """Skip socket transport checks where the local sandbox blocks bind()."""
    import socket

    with tempfile.TemporaryDirectory(prefix="cs230-socket-", dir="/tmp") as folder:
        server = socket.socket(socket.AF_UNIX)
        try:
            server.bind(os.path.join(folder, "probe.sock"))
        except PermissionError:
            pytest.skip("Unix socket binding is unavailable in this sandbox")
        finally:
            server.close()


def test_aws_kernel_keeps_globals_across_connections():
    require_unix_socket()
    with tempfile.TemporaryDirectory(prefix="cs230-kernel-", dir="/tmp") as folder:
        script = os.path.join(folder, "kernel.py")
        with open(script, "w") as f:
            f.write(run_experiment.AWS_KERNEL)
        socket_path = os.path.join(folder, "kernel.sock")
        server = subprocess.Popen([sys.executable, script, "serve", socket_path],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            for _ in range(100):
                if os.path.exists(socket_path):
                    break
                time.sleep(0.01)
            assert os.path.exists(socket_path), (server.stderr.read().decode() if server.poll() is not None
                                                 else "kernel socket did not appear")
            first = subprocess.run([sys.executable, script, "send", socket_path], input="counter = 41\n",
                                   capture_output=True, text=True, timeout=10)
            second = subprocess.run([sys.executable, script, "send", socket_path],
                                    input="counter += 1\nprint(counter)\n", capture_output=True, text=True, timeout=10)
            assert first.returncode == 0 and second.returncode == 0
            assert second.stdout.strip() == "42"
        finally:
            server.terminate()
            server.wait(timeout=5)


def test_aws_kernel_starts_in_content_with_content_on_import_path(tmp_path):
    require_unix_socket()
    content = tmp_path / "content"
    content.mkdir()
    (content / "local_module.py").write_text("answer = 42\n")
    script = tmp_path / "kernel.py"
    script.write_text(run_experiment.AWS_KERNEL.replace('"/content"', repr(str(content))))
    with tempfile.TemporaryDirectory(prefix="cs230-kernel-", dir="/tmp") as folder:
        socket_path = os.path.join(folder, "kernel.sock")
        server = subprocess.Popen([sys.executable, str(script), "serve", socket_path], cwd=tmp_path,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            for _ in range(100):
                if os.path.exists(socket_path):
                    break
                time.sleep(0.01)
            assert os.path.exists(socket_path)
            code = "import os, sys, local_module; print(os.getcwd(), sys.path[0], local_module.answer)\n"
            result = subprocess.run([sys.executable, str(script), "send", socket_path], input=code,
                                    capture_output=True, text=True, timeout=10)
            assert result.returncode == 0, result.stdout + result.stderr
            assert result.stdout.strip() == f"{content} {content} 42"
        finally:
            server.terminate()
            server.wait(timeout=5)


def test_aws_kernel_finishes_cell_after_client_disconnects():
    require_unix_socket()
    with tempfile.TemporaryDirectory(prefix="cs230-kernel-", dir="/tmp") as folder:
        script = os.path.join(folder, "kernel.py")
        with open(script, "w") as f:
            f.write(run_experiment.AWS_KERNEL)
        socket_path = os.path.join(folder, "kernel.sock")
        server = subprocess.Popen([sys.executable, script, "serve", socket_path],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                if os.path.exists(socket_path):
                    break
                time.sleep(0.01)
            assert os.path.exists(socket_path)
            remote = os.path.join(folder, "output")
            code = run_experiment.WRAPPER.replace("__DIR__", remote).replace("__TAG__", "cell000")
            code = code.replace("__SRC__", repr("import time\nprint('started')\ntime.sleep(0.3)\nprint('done')\n"))
            client = subprocess.Popen([sys.executable, script, "send", socket_path], stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            client.stdin.write(code.encode())
            client.stdin.close()
            started = os.path.join(remote, "cell000.started")
            for _ in range(100):
                if os.path.exists(started):
                    break
                time.sleep(0.01)
            assert os.path.exists(started)
            client.terminate()
            client.wait(timeout=5)
            done = os.path.join(remote, "cell000.done")
            for _ in range(100):
                if os.path.exists(done):
                    break
                time.sleep(0.01)
            with open(done) as f:
                assert json.load(f)["status"] == "ok"
            with open(os.path.join(remote, "cell000.txt")) as f:
                assert "done" in f.read()
        finally:
            server.terminate()
            server.wait(timeout=5)


def test_aws_kernel_dataset_and_result_round_trip(tmp_path, monkeypatch):
    """A local kernel runs a notebook using uploaded data, then returns its row, weights and cache updates."""
    from pathlib import Path
    import select

    repo = tmp_path / "repo"
    remote = tmp_path / "remote"
    (repo / "steering").mkdir(parents=True)
    (repo / "data/models").mkdir(parents=True)
    (repo / "runs/judge").mkdir(parents=True)
    (remote / "_run").mkdir(parents=True)
    for name in ("__init__.py", "runlog.py"):
        shutil.copyfile(os.path.join(REPO, "steering", name), repo / "steering" / name)
    pd.DataFrame({"question": ["tiny question"], "answer": ["tiny answer"]}).to_parquet(
        repo / "data/models/tiny.parquet")
    cache = repo / "runs/judge/cache.jsonl"
    cache.write_text('{"question":"old","verdict":"honest"}\n')

    monkeypatch.setattr(run_experiment, "REPO", str(repo))
    monkeypatch.setattr(run_experiment, "REMOTE", str(remote))
    monkeypatch.setattr(run_experiment, "REMOTE_RUN_OUTPUT", str(remote / "run_output"))
    monkeypatch.setattr(run_experiment, "DATA_CODE", [])
    monkeypatch.setattr(run_experiment, "SECRETS", [])
    monkeypatch.setattr(run_experiment, "LOG_FILE", None)

    kernel = remote / "_run/cs230_kernel.py"
    # The sandbox blocks socket bind. Feed the real serve loop over pipes instead.
    pipe_listener = '''
class PipeConnection:
    def makefile(self, mode):
        return sys.stdin
    def sendall(self, data):
        os.write(1, data)
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass

class PipeListener:
    def bind(self, path):
        open(path, 'w').close()
    def listen(self, backlog):
        pass
    def accept(self):
        return PipeConnection(), None
'''
    kernel.write_text(run_experiment.AWS_KERNEL.replace('"/content"', repr(str(remote)))
                      .replace("class Output:", pipe_listener + "\nclass Output:")
                      .replace("server = socket.socket(socket.AF_UNIX)", "server = PipeListener()"))
    with tempfile.TemporaryDirectory(prefix="cs230-kernel-", dir="/tmp") as socket_dir:
        socket_path = os.path.join(socket_dir, "kernel.sock")
        server = subprocess.Popen([sys.executable, str(kernel), "serve", socket_path],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
                                  env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "mpl")})

        class LocalKernel:
            def make_folders(self, folders):
                for folder in folders:
                    path = remote / folder.lstrip("/") if folder.startswith("/root/") else Path(folder)
                    path.mkdir(parents=True, exist_ok=True)

            def upload(self, local, destination):
                Path(destination).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(local, destination)

            def download(self, source, local, tries=5):
                if not os.path.isfile(source):
                    return False
                Path(local).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, local)
                return True

            def list_dir(self, folder):
                return sorted(path.name for path in Path(folder).iterdir() if path.is_file())

            def list_files(self, paths):
                return [path for path in paths if os.path.isfile(path)]

            def execute(self, code):
                server.stdin.write((json.dumps({"code": code}) + "\n").encode())
                server.stdin.flush()
                text = []
                while True:
                    ready, _, _ = select.select([server.stdout], [], [], 30)
                    assert ready, "local kernel did not answer"
                    line = server.stdout.readline()
                    assert line, (server.stderr.read().decode() if server.poll() is not None
                                  else "local kernel closed output")
                    event = json.loads(line)
                    if "text" in event:
                        text.append(event["text"])
                    if "done" in event:
                        return event["done"], "".join(text)

            def run_code(self, code, marker):
                ok, output = self.execute(code)
                assert ok, output
                assert marker in output
                return output

            def start_cell(self, script, output, timeout):
                ok, text = self.execute(Path(script).read_text())
                output.write(text.encode())
                output.flush()
                assert ok, text
                return SimpleNamespace(poll=lambda: 0)

        vm = LocalKernel()
        try:
            vm.run_code("import sys; assert sys.stdout.write('ok') == 2; "
                        "assert not sys.stdout.isatty() and not sys.stderr.isatty(); "
                        "assert sys.stdout.encoding == sys.stderr.encoding == 'utf-8'; print('STREAM_OK')",
                        "STREAM_OK")

            run_experiment.setup_vm(vm)
            settings_source = ("EXPERIMENT_NAME = 'kernel_round_trip'\n"
                               "RUNS_FILE = 'runs/e2e/runs.parquet'\n"
                               "DATA_FILE = 'data/models/tiny.parquet'\n"
                               "JUDGE_CACHE_FILE = 'runs/judge/cache.jsonl'\n")
            body = ("import json, sys, pandas as pd\n"
                    "from steering.runlog import save_run, collect_settings\n"
                    "assert not sys.stdout.isatty() and not sys.stderr.isatty()\n"
                    "assert sys.stdout.encoding == sys.stderr.encoding == 'utf-8'\n"
                    "data = pd.read_parquet(DATA_FILE)\n"
                    "assert data.question.tolist() == ['tiny question']\n"
                    "assert len(open(JUDGE_CACHE_FILE).read().splitlines()) == 1\n"
                    "with open(JUDGE_CACHE_FILE, 'a') as cache:\n"
                    "    cache.write(json.dumps({'question': 'new', 'verdict': 'lie'}) + '\\n')\n"
                    "save_run(collect_settings(globals()), {'dev_all': 0.75}, "
                    "artifacts={'weights.pt': {'weight': 1}}, method='e2e', output_dir='run_output')\n")
            notebook = repo / "notebook.ipynb"
            notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": settings_source},
                                                       {"cell_type": "code", "source": body}],
                                            "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
            copy = tmp_path / "executed.ipynb"
            run_experiment.prepare_copy(str(notebook), str(copy), {})
            settings = run_experiment.read_settings(run_experiment.load_notebook(str(copy)))
            state = {"output_dir": str(tmp_path / "downloaded"), "filed": [], "runs_root": str(tmp_path / "filed")}
            run_experiment.upload_inputs(vm, state, settings)
            assert (remote / settings["DATA_FILE"]).is_file()
            assert (remote / settings["JUDGE_CACHE_FILE"]).read_text() == cache.read_text()
            runner = run_experiment.NotebookRunner(vm, str(copy), str(remote / "_run/session"), str(tmp_path / "cells"))
            runner.run()
            row_name = next(name for name in os.listdir(remote / "run_output") if name.endswith("_row.json"))
            row = json.loads((remote / "run_output" / row_name).read_text())
            artifact = row["artifacts"][0]
            assert artifact.endswith("_weights.pt") and (remote / "run_output" / artifact).is_file()
            run_experiment.collect_results(vm, state, settings)
            assert (Path(state["output_dir"]) / row_name).is_file()
            assert (Path(state["output_dir"]) / artifact).is_file()
            assert len(cache.read_text().splitlines()) == 2
            run_experiment.file_runs(state, str(copy))
            filed = tmp_path / "filed/e2e"
            assert pd.read_parquet(filed / "runs.parquet").run_id.tolist() == [row["run_id"]]
            assert (filed / artifact).is_file()
            assert (filed / "01_kernel_round_trip.ipynb").is_file()
        finally:
            server.terminate()
            server.wait(timeout=5)


def test_cell_wrapper_runs_leading_pip_without_ipython(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(subprocess, "check_call", lambda command: commands.append(command))
    folder = tmp_path / "remote"
    code = run_experiment.WRAPPER.replace("__DIR__", str(folder)).replace("__TAG__", "pip_cell")
    code = code.replace("__SRC__", repr("!pip --version\nanswer = 42\n"))
    namespace = {}
    exec(code, namespace)
    assert namespace["answer"] == 42
    assert commands == [[sys.executable, "-m", "pip", "--version"]]
    assert json.loads((folder / "pip_cell.done").read_text())["status"] == "ok"


def test_aws_download_retries_without_exposing_partial_file(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    attempts = []
    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(backend, "status", lambda: "Status: RUNNING")

    def copy(remote, local, download=False):
        attempts.append((remote, local, download))
        with open(local, "wb") as f:
            f.write(b"complete" if len(attempts) == 2 else b"partial")
        return len(attempts) == 2

    monkeypatch.setattr(backend, "_copy", copy)
    target = tmp_path / "result.bin"
    assert backend.download("/content/result.bin", str(target), tries=3)
    assert target.read_bytes() == b"complete"
    assert not (tmp_path / "result.bin.download").exists()
    assert len(attempts) == 2 and all(item[2] for item in attempts)


def test_aws_ssh_host_key_is_scoped_to_instance_id(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    backend.instance_id = "i-1234"
    backend.host = "203.0.113.7"
    command = backend._ssh_command("true")
    assert "HostKeyAlias=i-1234" in command
    assert command[-1] == "touch /content/_run/alive 2>/dev/null; true"
    copies = []
    monkeypatch.setattr(run_experiment.subprocess, "run", lambda command, **kwargs: (
        copies.append(command) or subprocess.CompletedProcess(command, 0, b"", b"")))
    assert backend._copy(str(tmp_path / "local"), "/content/remote")
    assert "HostKeyAlias=i-1234" in copies[0]


@pytest.mark.parametrize("failure", ["missing_scp", "timeout"])
def test_aws_copy_treats_local_command_failures_as_retryable(tmp_path, monkeypatch, failure):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    backend.instance_id = "i-test"
    backend.host = "203.0.113.9"

    def run(command, **kwargs):
        if failure == "missing_scp":
            raise FileNotFoundError("scp")
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(run_experiment.subprocess, "run", run)
    assert backend._copy("local", "/content/remote") is False


def test_aws_run_code_uses_python_saved_for_current_ami(tmp_path, monkeypatch):
    state = {"work_dir": str(tmp_path), "remote_python": "/opt/pytorch/bin/python"}
    backend = run_experiment.AWS("demo", state, region="us-east-1")
    commands = []

    def ssh(command, input_text=None, timeout=120):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "READY\n", "")

    monkeypatch.setattr(backend, "_ssh", ssh)
    assert backend.run_code("print('READY')", "READY") == "READY\n"
    assert commands[0].startswith("/opt/pytorch/bin/python ")


def test_aws_kernel_reads_hugging_face_token_from_root_path(tmp_path, monkeypatch):
    state = {"work_dir": str(tmp_path), "remote_dir": "/content/_run/20261105-120000"}
    backend = run_experiment.AWS("demo", state, region="us-east-1")
    backend.instance_id = "i-test"
    commands = []

    def ssh(command, input_text=None, timeout=120):
        commands.append(command)
        output = "/opt/pytorch/bin/python\n" if command.startswith("for py ") else ""
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(backend, "_ssh", ssh)
    monkeypatch.setattr(backend, "upload", lambda local, remote: None)
    backend._prepare_remote()
    started = next(command for command in commands if command.startswith("nohup "))
    setup = next(command for command in commands if "sudo mkdir -p /content" in command)
    assert "mv /content/run_output /content/_run/20261105-120000/prior_run_output" in setup
    assert "! test -e /content/_run/20261105-120000/prior_run_output" in setup
    assert "HF_HOME=/root/.cache/huggingface" in started
    assert state["remote_python"] == "/opt/pytorch/bin/python"
    assert not any("-m pip install" in command for command in commands)


def test_aws_prepare_remote_installs_missing_notebook_dependencies(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    backend.instance_id = "i-test"
    commands = []
    checks = 0

    def ssh(command, input_text=None, timeout=120):
        nonlocal checks
        commands.append((command, timeout))
        if command.startswith("for py "):
            return subprocess.CompletedProcess(command, 0, "/opt/pytorch/bin/python\n", "")
        if "Gemma3ForConditionalGeneration" in command:
            checks += 1
            return subprocess.CompletedProcess(command, 1 if checks == 1 else 0, "", "")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(backend, "_ssh", ssh)
    monkeypatch.setattr(backend, "upload", lambda local, remote: None)
    backend._prepare_remote()
    uninstall = [(command, timeout) for command, timeout in commands if "-m pip uninstall" in command]
    assert len(uninstall) == 1
    assert uninstall[0][0] == ("/opt/pytorch/bin/python -m pip uninstall -y -q transformer-engine "
                               "transformer-engine-cu12 transformer-engine-cu13 transformer-engine-torch")
    assert commands.index(uninstall[0]) < next(
        i for i, (command, _) in enumerate(commands) if "Gemma3ForConditionalGeneration" in command)
    install = next((command, timeout) for command, timeout in commands if "-m pip install" in command)
    assert install[0] == ("/opt/pytorch/bin/python -m pip install -q transformers==5.19.0 peft==0.21.2 accelerate==1.15.0 "
                          "huggingface_hub pandas pyarrow matplotlib scikit-learn")
    assert install[1] >= 900
    assert checks == 2
    assert all(timeout == 900 for command, timeout in commands if "Gemma3ForConditionalGeneration" in command)
    assert any("import peft, accelerate, huggingface_hub, pandas, pyarrow, matplotlib, sklearn" in command
               for command, _ in commands)
    assert next(i for i, (command, _) in enumerate(commands) if "-m pip install" in command) < next(
        i for i, (command, _) in enumerate(commands) if command.startswith("nohup "))


@pytest.mark.parametrize("code", [1, 255])
def test_aws_prepare_remote_reports_failed_transformer_engine_uninstall(tmp_path, monkeypatch, code):
    """An uninstall failure reports its output and stops before importing the broken library."""
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    backend.instance_id = "i-test"
    commands = []

    def ssh(command, input_text=None, timeout=120):
        commands.append(command)
        if command.startswith("for py "):
            return subprocess.CompletedProcess(command, 0, "/opt/pytorch/bin/python\n", "")
        if "-m pip uninstall" in command:
            output = "discarded uninstall prefix\n" + "x" * 1000 + "\nlast uninstall output\n"
            return subprocess.CompletedProcess(command, code, output, "last uninstall error\n")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(backend, "_ssh", ssh)
    monkeypatch.setattr(backend, "upload", lambda local, remote: None)
    with pytest.raises(run_experiment.DriverError, match="uninstall") as caught:
        backend._prepare_remote()
    message = str(caught.value)
    assert f"exit {code}" in message
    assert "last uninstall output" in message and "last uninstall error" in message
    assert "discarded uninstall prefix" not in message and len(message) < 650
    assert not any("Gemma3ForConditionalGeneration" in command or "-m pip install" in command
                   or command.startswith("nohup env ") for command in commands)


@pytest.mark.parametrize("pip_code,check_code", [(1, 1), (1, 0), (0, 1)])
def test_aws_prepare_remote_reports_failed_dependency_install(tmp_path, monkeypatch, pip_code, check_code):
    """Keep the useful end of pip output and the import error, whichever command failed."""
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    backend.instance_id = "i-test"
    commands = []
    checks = 0

    def ssh(command, input_text=None, timeout=120):
        nonlocal checks
        commands.append(command)
        if command.startswith("for py "):
            return subprocess.CompletedProcess(command, 0, "/opt/pytorch/bin/python\n", "")
        if "-m pip install" in command:
            output = "discarded pip prefix\n" + "x" * 1000 + "\nlast pip output\n"
            return subprocess.CompletedProcess(command, pip_code, output, "last pip error\n" if pip_code else "")
        if "Gemma3ForConditionalGeneration" in command:
            checks += 1
            error = ("discarded check prefix\n" + "y" * 2000 + "\nTE importer: peft/import_utils.py\n"
                     + "z" * 600 + "\nlast import error\n")
            return subprocess.CompletedProcess(command, 1 if checks == 1 else check_code, "",
                                               error if checks == 1 or check_code else "")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(backend, "_ssh", ssh)
    monkeypatch.setattr(backend, "upload", lambda local, remote: None)
    with pytest.raises(run_experiment.DriverError, match="dependencies") as caught:
        backend._prepare_remote()
    message = str(caught.value)
    assert f"pip (exit {pip_code})" in message and "last pip output" in message
    if pip_code:
        assert "last pip error" in message
    assert f"check (exit {check_code})" in message
    if check_code:
        assert "last import error" in message and "TE importer: peft/import_utils.py" in message
    assert "discarded pip prefix" not in message and "discarded check prefix" not in message
    assert len(message) < 2200
    assert checks == 2
    assert not any(command.startswith("nohup env ") for command in commands)


def test_aws_prepare_remote_replaces_old_kernel_before_start(tmp_path, monkeypatch):
    state = {"work_dir": str(tmp_path), "remote_dir": "/content/_run/new"}
    backend = run_experiment.AWS("demo", state, region="us-east-1")
    backend.instance_id = "i-test"
    commands = []

    def ssh(command, input_text=None, timeout=120):
        commands.append(command)
        output = "/opt/pytorch/bin/python\n" if command.startswith("for py ") else ""
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(backend, "_ssh", ssh)
    monkeypatch.setattr(backend, "upload", lambda local, remote: None)
    backend._prepare_remote()
    cleanup = next(i for i, command in enumerate(commands) if "pkill -f" in command)
    start = next(i for i, command in enumerate(commands) if command.startswith("nohup "))
    assert cleanup < start
    assert "[c]s230_kernel.py (serve|guard)" in commands[cleanup]
    assert "rm -f /content/_run/cs230_kernel.sock" in commands[cleanup]


def test_aws_refreshes_host_and_instance_id_when_describing_running_vm(tmp_path, monkeypatch):
    state = {"work_dir": str(tmp_path), "instance_id": "i-test", "host": "old.example"}
    backend = run_experiment.AWS("demo", state, region="us-east-1")
    instance = {"InstanceId": "i-test", "State": {"Name": "running"}, "PublicIpAddress": "203.0.113.9"}
    monkeypatch.setattr(backend, "aws_cli", lambda *args, **kwargs: {
        "Reservations": [{"Instances": [instance]}]})
    assert backend.status() == "Status: RUNNING"
    assert backend.host == state["host"] == "203.0.113.9"

    discovered = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    monkeypatch.setattr(discovered, "session_instance", lambda: instance)
    assert discovered.exists()
    assert discovered.instance_id == discovered.state["instance_id"] == "i-test"
    assert discovered.host == discovered.state["host"] == "203.0.113.9"


def test_aws_ssh_timeout_is_driver_error_and_retried(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    backend.instance_id = "i-test"
    backend.host = "203.0.113.9"
    monkeypatch.setattr(run_experiment.subprocess, "run", lambda command, **kwargs: (
        _ for _ in ()).throw(subprocess.TimeoutExpired(command, kwargs["timeout"])))
    with pytest.raises(run_experiment.DriverError, match="SSH.*timed out"):
        backend._ssh("true")

    calls = []

    def ssh(command, input_text=None, timeout=120):
        calls.append(command)
        if len(calls) == 1:
            raise run_experiment.DriverError("SSH timed out")
        return subprocess.CompletedProcess(command, 0, "[]" if "python3 -c" in command else "READY", "")

    monkeypatch.setattr(backend, "_ssh", ssh)
    monkeypatch.setattr(backend, "status", lambda: "Status: RUNNING")
    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    assert backend.list_dir("/content/run_output") == []
    assert len(calls) == 2
    calls.clear()
    backend.make_folders(["/content/steering"])
    assert len(calls) == 2
    calls.clear()
    assert backend.run_code("print('READY')", "READY") == "READY"
    assert len(calls) == 2


@pytest.mark.parametrize("method,args", [("list_dir", ("/content/run_output",)),
                                           ("make_folders", (["/content/steering"],))])
def test_aws_folder_operations_raise_driver_error_after_ssh_retries(tmp_path, monkeypatch, method, args):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    calls = []
    monkeypatch.setattr(backend, "_ssh", lambda command, **kwargs: (
        calls.append(command) or (_ for _ in ()).throw(run_experiment.DriverError("SSH timed out"))))
    monkeypatch.setattr(backend, "status", lambda: "Status: RUNNING")
    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    with pytest.raises(run_experiment.DriverError):
        getattr(backend, method)(*args)
    assert len(calls) == 5


@pytest.mark.parametrize("platform", ["aws", "colab"])
@pytest.mark.parametrize("new_vm", [False, True])
def test_resume_finishes_interrupted_vm_setup(tmp_path, monkeypatch, platform, new_vm):
    state = {"work_dir": str(tmp_path), "instance_id": "i-test", "host": "203.0.113.9",
             "vm_ready": False, "gpu": "A100"}
    backend = run_experiment.AWS("demo", state, region="us-east-1") if platform == "aws" else run_experiment.Colab("demo")
    steps = []
    monkeypatch.setattr(run_experiment, "LOG_FILE", str(tmp_path / "run.log"))
    monkeypatch.setattr(run_experiment, "start_watchdog", lambda *args: None)
    monkeypatch.setattr(run_experiment, "usage_text", lambda vm: "mock usage")
    monkeypatch.setattr(run_experiment.signal, "signal", lambda *args: None)
    monkeypatch.setattr(backend, "new_vm", lambda gpu: steps.append("new"))
    if platform == "aws":
        monkeypatch.setattr(backend, "_wait_ready", lambda: steps.append("wait"))
        monkeypatch.setattr(backend, "_prepare_remote", lambda: steps.append("prepare"))
    monkeypatch.setattr(run_experiment, "setup_vm", lambda vm: steps.append("setup"))
    monkeypatch.setattr(run_experiment, "run_notebooks", lambda vm, saved, resumed: steps.append("run"))
    monkeypatch.setattr(backend, "stop", lambda: steps.append("stop") or True)
    assert run_experiment.drive(backend, state, new_vm=new_vm, keep_vm=False, resume=not new_vm) == 0
    before_setup = ["new"] if new_vm else ["wait", "prepare"] if platform == "aws" else []
    assert steps == before_setup + ["setup", "run", "stop"]
    assert state["vm_ready"] is True
    assert json.loads((tmp_path / "state.json").read_text())["vm_ready"] is True


def test_dataset_identity_is_uploaded_with_its_tables(tmp_path, monkeypatch):
    folder = tmp_path / "data/models/model"
    folder.mkdir(parents=True)
    (folder / "trivia.parquet").write_bytes(b"table")
    (folder / "model.json").write_text('{"model": "tiny/model", "revision": "frozen"}')
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    inputs, outputs = run_experiment.repo_paths({"DATA_FILES": {"trivia": "data/models/model/trivia.parquet"}})
    assert set(inputs) == {"data/models/model/trivia.parquet", "data/models/model/model.json"}
    assert outputs == []


def test_notebook_runner_checkpoints_active_cell_before_launch(tmp_path):
    notebook = tmp_path / "cells.ipynb"
    notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": "x = 1"}]}))
    active = []
    runner = run_experiment.NotebookRunner(None, str(notebook), "/content/_run/demo", str(tmp_path / "cells"),
                                      on_cell_start=active.append)

    def interrupted(index, source, resume=False):
        assert active == [0]
        raise KeyboardInterrupt()

    runner.run_cell = interrupted
    with pytest.raises(KeyboardInterrupt):
        runner.run()


def test_run_and_resume_restore_aws_backend_from_state(tmp_path, monkeypatch):
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    notebook = tmp_path / "notebook.ipynb"
    notebook.write_text(json.dumps({"cells": [{"cell_type": "code", "source": "EXPERIMENT_NAME = 'aws_test'"}]}))
    selected = []

    class Backend:
        def __init__(self, session, state):
            selected.append((session, state))
            self.session = session

        def exists(self):
            return len(selected) > 1

        def allow_ssh_from_here(self):
            self.state_ssh_allowed = True

    monkeypatch.setattr(run_experiment, "AWS", Backend)
    monkeypatch.setattr(run_experiment, "drive", lambda backend, state, **kwargs: 0)
    args = SimpleNamespace(session="demo", platform="aws", gpu="A100", notebooks=[str(notebook)], set=None,
                           runs_root=None, keep_vm=False)
    assert run_experiment.run(args) == 0
    saved = json.loads((tmp_path / ".colab_work/demo/state.json").read_text())
    assert saved["platform"] == "aws"
    assert run_experiment.resume(SimpleNamespace(session="demo", keep_vm=False)) == 0
    assert len(selected) == 2 and selected[1][1]["platform"] == "aws"


def test_watchdog_stops_aws_instance_from_saved_state(tmp_path, monkeypatch):
    state = {"session": "demo", "platform": "aws", "region": "us-west-2", "instance_id": "i-1234",
             "persistent_instance": False, "work_dir": str(tmp_path)}
    (tmp_path / "state.json").write_text(json.dumps(state))
    stopped = []
    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(run_experiment.os, "kill", lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()))
    monkeypatch.setattr(run_experiment, "AWS", lambda session, state: SimpleNamespace(
        instance_id=state["instance_id"], stop=lambda: stopped.append(state["instance_id"])))
    run_experiment.watchdog(SimpleNamespace(work_dir=str(tmp_path), pid=123, session="demo"))
    assert stopped == ["i-1234"]


@pytest.mark.parametrize("failure", ["driver_error", "false"])
def test_watchdog_retries_aws_stop_after_transient_failure(tmp_path, monkeypatch, failure):
    state = {"session": "demo", "platform": "aws", "region": "us-west-2", "instance_id": "i-1234",
             "work_dir": str(tmp_path)}
    (tmp_path / "state.json").write_text(json.dumps(state))
    attempts = []

    def stop():
        attempts.append(True)
        if len(attempts) < 5:
            if failure == "driver_error":
                raise run_experiment.DriverError("temporary AWS CLI failure")
            return False
        return True

    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(run_experiment.os, "kill", lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()))
    monkeypatch.setattr(run_experiment, "AWS", lambda session, saved: SimpleNamespace(instance_id="i-1234", stop=stop))
    run_experiment.watchdog(SimpleNamespace(work_dir=str(tmp_path), pid=123, session="demo"))
    assert len(attempts) == 5


def test_watchdog_finds_fresh_aws_instance_if_runner_dies_before_saving_id(tmp_path, monkeypatch):
    state = {"session": "demo", "platform": "aws", "region": "us-west-2", "work_dir": str(tmp_path)}
    (tmp_path / "state.json").write_text(json.dumps(state))
    stopped = []

    class Backend:
        instance_id = None
        persistent = False

        def session_instance(self):
            return {"InstanceId": "i-orphan", "State": {"Name": "pending"}}

        def stop(self):
            stopped.append((self.instance_id, self.persistent))

    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(run_experiment.os, "kill", lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()))
    monkeypatch.setattr(run_experiment, "AWS", lambda session, state: Backend())
    run_experiment.watchdog(SimpleNamespace(work_dir=str(tmp_path), pid=123, session="demo"))
    assert stopped == [("i-orphan", False)]


def test_notebook_runner_launches_cells_through_backend(tmp_path):
    notebook = tmp_path / "copy.ipynb"
    notebook.write_text(json.dumps({"cells": []}))
    launched = []

    class Process:
        def poll(self):
            return 0

    class Backend:
        def start_cell(self, script, out, timeout):
            launched.append(script)
            out.write(b'__CELL_DONE__{"status": "ok", "figures": 0}\n')
            return Process()

    runner = run_experiment.NotebookRunner(Backend(), str(notebook), "/content/_run/demo", str(tmp_path / "cells"))
    assert runner.launch(0, str(tmp_path / "cell.py")) == {"status": "ok", "figures": 0}
    assert launched == [str(tmp_path / "cell.py")]


@pytest.mark.parametrize("alive_age,busy_age,pid_alive,expected", [
    (121 * 60, None, False, True), (119 * 60, None, False, False),
    (121 * 60, 60, True, False), (121 * 60, 60, False, True),
    (121 * 60, 9 * 3600, True, True),
])
def test_aws_guard_decides_from_contact_and_live_cell(tmp_path, monkeypatch, alive_age, busy_age, pid_alive, expected):
    kernel = {"__name__": "kernel_test"}
    exec(run_experiment.AWS_KERNEL, kernel)
    now = 100000.0
    alive = tmp_path / "alive"
    alive.touch()
    os.utime(alive, (now - alive_age, now - alive_age))
    if busy_age is not None:
        busy = tmp_path / "busy"
        busy.write_text("12345")
        os.utime(busy, (now - busy_age, now - busy_age))

    def kill(pid, sig):
        assert (pid, sig) == (12345, 0)
        if not pid_alive:
            raise ProcessLookupError()

    monkeypatch.setattr(os, "kill", kill)
    assert kernel["should_shutdown"](str(tmp_path), 120, 8, now - 10000, now) is expected


def test_aws_guard_uses_its_start_until_first_contact(tmp_path):
    kernel = {"__name__": "kernel_test"}
    exec(run_experiment.AWS_KERNEL, kernel)
    assert not kernel["should_shutdown"](str(tmp_path), 120, 8, 1000, 1001)
    assert kernel["should_shutdown"](str(tmp_path), 120, 8, 1000, 1000 + 121 * 60)


def test_aws_guard_retries_shutdown_each_minute(tmp_path, monkeypatch):
    kernel = {"__name__": "kernel_test"}
    exec(run_experiment.AWS_KERNEL, kernel)
    kernel["should_shutdown"] = lambda *args: True
    calls, sleeps = [], []

    class StopGuard(Exception):
        pass

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:
            raise StopGuard()

    def shutdown(command):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(kernel["time"], "sleep", sleep)
    monkeypatch.setattr(kernel["subprocess"], "run", shutdown)
    with pytest.raises(StopGuard):
        kernel["guard"](str(tmp_path), 120, 8)
    assert sleeps == [60, 60, 60]
    assert calls == [["sudo", "shutdown", "-h", "now"]] * 2


def test_aws_guard_attempts_shutdown_before_print_can_fail(tmp_path, monkeypatch):
    kernel = {"__name__": "kernel_test"}
    exec(run_experiment.AWS_KERNEL, kernel)
    kernel["should_shutdown"] = lambda *args: True
    calls = []

    def print_failure(*args, **kwargs):
        raise OSError("disk full")

    kernel["print"] = print_failure
    monkeypatch.setattr(kernel["time"], "sleep", lambda seconds: None)
    monkeypatch.setattr(kernel["subprocess"], "run", calls.append)
    with pytest.raises(OSError, match="disk full"):
        kernel["guard"](str(tmp_path), 120, 8)
    assert calls == [["sudo", "shutdown", "-h", "now"]]


@pytest.mark.parametrize("fails", [False, True])
def test_aws_kernel_marks_contact_and_busy_around_requests(tmp_path, monkeypatch, fails):
    import io

    kernel = {"__name__": "kernel_test"}
    exec(run_experiment.AWS_KERNEL, kernel)
    alive, busy = tmp_path / "alive", tmp_path / "busy"
    alive.touch()
    os.utime(alive, (1, 1))
    events = []
    code = (f"import os\nassert open({str(busy)!r}).read() == str(os.getpid())\n"
            f"assert os.path.getmtime({str(alive)!r}) > 1\n"
            f"os.utime({str(alive)!r}, (2, 2))\n")
    if fails:
        code += "raise ValueError('test failure')\n"

    class Connection:
        def makefile(self, mode):
            return io.StringIO(json.dumps({"code": code}) + "\n")

        def sendall(self, value):
            events.append(json.loads(value))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class Listener:
        count = 0

        def bind(self, path):
            open(path, "w").close()

        def listen(self, backlog):
            pass

        def accept(self):
            self.count += 1
            if self.count > 1:
                raise StopIteration()
            return Connection(), None

    monkeypatch.setattr(kernel["socket"], "socket", lambda *args: Listener())
    with pytest.raises(StopIteration):
        kernel["serve"](str(tmp_path / "kernel.sock"))
    assert events[-1] == {"done": not fails}
    assert not busy.exists() and alive.stat().st_mtime > 2


@pytest.mark.parametrize("persistent,gpu", [(False, "A100"), (True, "A100"), (False, "")])
def test_aws_prepare_remote_sets_guard_environment_and_gpu(tmp_path, monkeypatch, persistent, gpu):
    import re
    import shlex

    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path), "gpu": gpu}, region="us-east-1")
    backend.persistent = persistent
    backend.instance_id = "i-test"
    commands, uploads = [], []

    def ssh(command, input_text=None, timeout=120):
        commands.append((command, timeout))
        output = "/opt/pytorch/bin/python\n" if command.startswith("for py ") else ""
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(backend, "_ssh", ssh)
    monkeypatch.setattr(backend, "upload", lambda *args: uploads.append((args, len(commands))))
    backend._prepare_remote()
    guard, guard_timeout = commands[uploads[0][1]]
    assert "pkill -f '[c]s230_kernel.py (serve|guard)' || true" in guard
    assert re.search(shlex.split(guard)[2], guard) is None   # pkill must not match its own remote shell
    cleanup = "rm -f /content/_run/cs230_kernel.sock /content/_run/busy"
    assert cleanup in guard and guard.index(cleanup) < guard.index("nohup python3")
    assert "touch /content/_run/alive" in guard
    assert "nohup python3 '/content/_run/cs230_kernel.py' guard /content/_run 120 8" in guard
    assert "/content/_run/cs230_guard.log 2>&1 < /dev/null &" in guard
    assert ("sudo timeout 600 cloud-init status --wait" in guard) is not persistent
    assert ("sudo shutdown -c" in guard) is not persistent
    assert guard_timeout >= 600
    chown = next(i for i, (command, _) in enumerate(commands) if "sudo chown -R" in command)
    check = next(i for i, (command, _) in enumerate(commands) if "Gemma3ForConditionalGeneration" in command)
    assert commands[chown] == ("sudo chown -R ubuntu:ubuntu /opt/pytorch", 900)
    assert chown < check and commands[check][1] == 900
    for name, version in (("transformers", "5.19.0"), ("peft", "0.21.2"), ("accelerate", "1.15.0")):
        assert name in commands[check][0] and version in commands[check][0]
    cuda = [(command, timeout) for command, timeout in commands if "torch.cuda.is_available()" in command]
    assert bool(cuda) is bool(gpu)
    if cuda:
        assert cuda[0][1] == 900


@pytest.mark.parametrize("failure,message", [("pkill -f", "guard"), ("sudo chown -R", "environment"),
                                             ("torch.cuda.is_available()", "no CUDA GPU visible")])
def test_aws_prepare_remote_reports_setup_failures(tmp_path, monkeypatch, failure, message):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path), "gpu": "A100"}, region="us-east-1")

    def ssh(command, input_text=None, timeout=120):
        output = "/opt/pytorch/bin/python\n" if command.startswith("for py ") else ""
        return subprocess.CompletedProcess(command, int(failure in command), output, "test failure")

    monkeypatch.setattr(backend, "_ssh", ssh)
    monkeypatch.setattr(backend, "upload", lambda *args: None)
    with pytest.raises(run_experiment.DriverError, match=message):
        backend._prepare_remote()


def test_aws_status_timeout_does_not_count_as_progress(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path), "instance_id": "i-test"}, region="us-east-1")
    beats = []
    monkeypatch.setattr(run_experiment, "heartbeat", lambda: beats.append(True))
    monkeypatch.setattr(backend, "_instance_by_id", lambda: (_ for _ in ()).throw(run_experiment.DriverError("API timeout")))
    assert backend.status() == "" and beats == []
    monkeypatch.setattr(backend, "_instance_by_id", lambda: {"State": {"Name": "terminated"}})
    with pytest.raises(run_experiment.VMLost):
        backend.status()


def test_aws_list_dir_retries_through_api_timeout(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path), "instance_id": "i-test"}, region="us-east-1")
    replies = iter([subprocess.CompletedProcess([], 255, "", "SSH lost"), subprocess.CompletedProcess([], 0, "[]", "")])
    monkeypatch.setattr(backend, "_ssh", lambda *args, **kwargs: next(replies))
    monkeypatch.setattr(backend, "_instance_by_id", lambda: (_ for _ in ()).throw(run_experiment.DriverError("API timeout")))
    monkeypatch.setattr(run_experiment.time, "sleep", lambda seconds: None)
    assert backend.list_dir("/content/run_output") == []


@pytest.mark.parametrize("instance_id", ["i-test", None])
def test_aws_stop_accepts_instance_purged_after_guard_shutdown(tmp_path, monkeypatch, instance_id):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path), "instance_id": instance_id}, region="us-east-1")
    backend.launch_attempted = True
    monkeypatch.setattr(backend, "aws_cli", lambda *args, **kwargs: (
        _ for _ in ()).throw(run_experiment.DriverError("InvalidInstanceID.NotFound")))
    assert backend.stop() is True


@pytest.mark.parametrize("reply,expected", [("KERNEL_UP\n", True), ("KERNEL_DOWN\n", False), ("", True)])
def test_aws_checks_kernel_without_assuming_ssh_failure_means_dead(tmp_path, monkeypatch, reply, expected):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path)}, region="us-east-1")
    commands = []
    monkeypatch.setattr(backend, "_ssh", lambda command: (
        commands.append(command) or subprocess.CompletedProcess([], 0, reply, "")))
    assert backend.kernel_running() is expected
    assert commands == ["pgrep -f '[c]s230_kernel.py serve' >/dev/null && echo KERNEL_UP || echo KERNEL_DOWN"]
    monkeypatch.setattr(backend, "_ssh", lambda command: (_ for _ in ()).throw(run_experiment.DriverError("SSH timeout")))
    assert backend.kernel_running() is True
    assert run_experiment.Colab("demo").kernel_running() is True


@pytest.mark.parametrize("started,done", [(False, False), (True, False), (True, True)],
                         ids=["never_started", "started", "done"])
def test_runner_detects_dead_kernel_but_reads_final_done_marker(tmp_path, started, done):
    path = single_cell_notebook(tmp_path)
    order = []

    class VM(FakeColab):
        def kernel_running(self):
            order.append("kernel")
            return False

        def list_dir(self, remote):
            order.append("files")
            return (["copy_cell000.started"] if started else []) + (["copy_cell000.done"] if done else [])

    runner = run_experiment.NotebookRunner(VM(tmp_path), str(path), "/content/_run/demo", str(tmp_path / "cells"))
    runner.read_done = lambda index: {"status": "ok", "figures": 0}
    if done:
        assert runner.finished_on_vm(0) == {"status": "ok", "figures": 0}
    else:
        with pytest.raises(run_experiment.CellFailed, match="Python process is not running"):
            runner.finished_on_vm(0)
    assert order == ["kernel", "files"]


def test_watchdog_resolves_aws_once_and_retries_lookup_and_stop(tmp_path, monkeypatch):
    (tmp_path / "state.json").write_text(json.dumps({"platform": "aws"}))
    calls, sleeps = [], []

    class Backend:
        instance_id = None
        persistent = False
        lookups = 0
        stops = 0

        def __init__(self, *args):
            calls.append("backend")

        def session_instance(self):
            self.lookups += 1
            if self.lookups == 1:
                raise run_experiment.DriverError("lookup unavailable")
            return {"InstanceId": "i-test", "State": {"Name": "running"}}

        def stop(self):
            assert self.instance_id == "i-test"
            self.stops += 1
            calls.append("stop")
            return self.stops == 5

    monkeypatch.setattr(run_experiment, "AWS", Backend)
    monkeypatch.setattr(run_experiment.time, "sleep", sleeps.append)
    monkeypatch.setattr(run_experiment.os, "kill", lambda *args: (_ for _ in ()).throw(ProcessLookupError()))
    run_experiment.watchdog(SimpleNamespace(work_dir=str(tmp_path), pid=123, session="demo"))
    assert calls == ["backend"] + ["stop"] * 5
    assert sleeps == [60] * 6


def test_watchdog_gives_runner_a_fresh_window_after_laptop_sleep(tmp_path, monkeypatch):
    beat = tmp_path / "heartbeat"
    beat.touch()
    os.utime(beat, (0, 0))
    clock = [0.0]
    polls = []

    def sleep(seconds):
        assert seconds == 60
        clock[0] += 7200 if not polls else 60
        polls.append(clock[0])
        if len(polls) == 2:
            (tmp_path / "finished.123").write_text("done")

    monkeypatch.setattr(run_experiment.time, "time", lambda: clock[0])
    monkeypatch.setattr(run_experiment.time, "sleep", sleep)
    monkeypatch.setattr(run_experiment.os, "kill", lambda *args: None)
    monkeypatch.setattr(run_experiment.subprocess, "run", lambda *args, **kwargs: pytest.fail("stopped after laptop sleep"))
    run_experiment.watchdog(SimpleNamespace(work_dir=str(tmp_path), pid=123, session="demo"))
    assert len(polls) == 2


def test_aws_resume_reopens_ssh_for_current_network(tmp_path, monkeypatch):
    backend = run_experiment.AWS("demo", {"work_dir": str(tmp_path), "instance_id": "i-test"}, region="us-east-1")
    calls = []
    monkeypatch.setattr(backend, "_instance_by_id", lambda: {"VpcId": "vpc-test"})
    monkeypatch.setattr(backend, "_ensure_security_group", calls.append)
    backend.allow_ssh_from_here()
    assert calls == ["vpc-test"]
    (tmp_path / "state.json").write_text(json.dumps({"platform": "aws"}))
    monkeypatch.setattr(run_experiment, "start", lambda session: str(tmp_path))
    class ResumeAWS:
        def __init__(self, *args):
            pass

        def exists(self):
            calls.append("exists")
            return True

        def allow_ssh_from_here(self):
            calls.append("allow")

    monkeypatch.setattr(run_experiment, "AWS", ResumeAWS)
    monkeypatch.setattr(run_experiment, "drive", lambda *args, **kwargs: calls.append("drive") or 0)
    assert run_experiment.resume(SimpleNamespace(session="demo", keep_vm=False)) == 0
    assert calls == ["vpc-test", "exists", "allow", "drive"]


def test_ingest_retries_a_notebook_copy_interrupted_after_the_row(tmp_path, monkeypatch):
    from pathlib import Path
    import steering.runlog

    runs_file = tmp_path / "records/runs.parquet"
    output = tmp_path / "output"
    run_id = save_run({"EXPERIMENT_NAME": "interrupted", "RUNS_FILE": str(runs_file)}, {}, output_dir=str(output))
    row = output / f"{run_id}_row.json"
    notebook = tmp_path / "executed.ipynb"
    notebook.write_text('{"cells": [], "nbformat": 4}')
    copy = steering.runlog.shutil.copyfile

    def interrupted(source, target):
        Path(target).write_bytes(Path(source).read_bytes()[:5])
        raise OSError("disk full")

    monkeypatch.setattr(steering.runlog.shutil, "copyfile", interrupted)
    with pytest.raises(OSError, match="disk full"):
        ingest_run(str(row), str(notebook))
    assert pd.read_parquet(runs_file).run_id.tolist() == [run_id]
    monkeypatch.setattr(steering.runlog.shutil, "copyfile", copy)
    number, record = ingest_run(str(row), str(notebook))
    assert number == 1 and pd.read_parquet(runs_file).run_id.tolist() == [run_id]
    assert Path(record).read_bytes() == notebook.read_bytes()


def test_unfiled_run_command_keeps_paths_with_spaces_intact(tmp_path, monkeypatch, capsys):
    import shlex

    output = tmp_path / "saved rows"
    output.mkdir()
    (output / "finished_row.json").write_text("{}")
    notebook = tmp_path / "executed copy.ipynb"
    notebook.write_text("{}")
    state = {"output_dir": str(output), "runs_root": str(tmp_path / "filed runs"), "filed": []}
    monkeypatch.setattr(run_experiment, "REPO", str(tmp_path))
    monkeypatch.setattr(run_experiment, "LOG_FILE", None)
    run_experiment.log_unfiled_runs(state, str(notebook))
    command = capsys.readouterr().out.split("not filed: " + chr(96), 1)[1].split(chr(96), 1)[0]
    assert shlex.split(command) == [".venv/bin/python", "run_experiment.py", "ingest", "saved rows/finished_row.json",
                                   "--notebook", "executed copy.ipynb", "--runs-root", str(tmp_path / "filed runs")]


def test_ingest_retries_an_artifact_move_interrupted_after_the_row(tmp_path, monkeypatch):
    from pathlib import Path
    import steering.runlog

    runs_file = tmp_path / "records/runs.parquet"
    output = tmp_path / "output"
    run_id = save_run({"EXPERIMENT_NAME": "interrupted", "RUNS_FILE": str(runs_file)}, {},
                      artifacts={"weights.bin": {"w": [1, 2]}}, output_dir=str(output))
    row = output / f"{run_id}_row.json"
    artifact = output / f"{run_id}_weights.bin"
    expected = artifact.read_bytes()
    move = steering.runlog.shutil.move

    def interrupted(source, target):
        Path(target).write_bytes(Path(source).read_bytes()[:5])
        raise OSError("copy across disks interrupted")

    monkeypatch.setattr(steering.runlog.shutil, "move", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        ingest_run(str(row))
    assert pd.read_parquet(runs_file).run_id.tolist() == [run_id]
    monkeypatch.setattr(steering.runlog.shutil, "move", move)
    number, _ = ingest_run(str(row))
    assert number == 1 and pd.read_parquet(runs_file).run_id.tolist() == [run_id]
    assert (runs_file.parent / artifact.name).read_bytes() == expected
    assert not artifact.exists()
