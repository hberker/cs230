"""The run record round trip (on a temporary copy of a real runs parquet) and a syntax / name check of the notebooks."""
import glob
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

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


class TransferColab(FakeColab):
    """Use the real download retries with a local transfer that can leave partial files."""

    download = colab_run.Colab.download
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
    monkeypatch.setattr(colab_run, "REPO", str(tmp_path))
    monkeypatch.setattr(colab_run.time, "sleep", lambda seconds: None)
    settings = {"EXPERIMENT_NAME": "transfer", "RUNS_FILE": "runs/lora/runs.parquet"}
    vm = tmp_path / "vm"
    run_id = save_run(settings, {}, artifacts={"weights.bin": {"weights": [1, 2]}}, output_dir=str(vm))
    artifact = f"{run_id}_weights.bin"
    state = {"output_dir": str(tmp_path / "downloaded"), "filed": [], "runs_root": str(tmp_path / "filed")}
    colab = TransferColab(vm, {artifact: failures})
    if not listed:
        monkeypatch.setattr(colab, "list_dir", lambda remote: [f"{run_id}_row.json"])
    if failures == 99:
        with pytest.raises(colab_run.DriverError, match=artifact):
            colab_run.collect_results(colab, state, settings)
        assert not (tmp_path / "downloaded" / artifact).exists()
        assert state["filed"] == [] and not (tmp_path / "filed").exists()
        colab.failures.clear()
    colab_run.collect_results(colab, state, settings)
    assert colab.attempts[artifact] >= 3
    assert (tmp_path / "downloaded" / artifact).read_bytes() == (vm / artifact).read_bytes()
    colab_run.file_runs(state, None)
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
    with pytest.raises(colab_run.DriverError, match="missing.bin"):
        colab_run.file_runs(state, None)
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
    monkeypatch.setattr(colab_run, "REPO", str(tmp_path))
    monkeypatch.setattr(colab_run, "LOG_FILE", str(tmp_path / "run.log"))
    monkeypatch.setattr(colab_run.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(colab_run, "start_watchdog", lambda *args: None)
    monkeypatch.setattr(colab_run, "usage_text", lambda colab: "mock usage")
    monkeypatch.setattr(colab_run.signal, "signal", lambda *args: None)
    settings = {"EXPERIMENT_NAME": "missing", "RUNS_FILE": "runs/lora/runs.parquet"}
    vm = tmp_path / "vm"
    run_id = save_run(settings, {}, artifacts={"weights.bin": {}}, output_dir=str(vm))
    artifact = f"{run_id}_weights.bin"
    colab = TransferColab(vm, {artifact: 99})
    state = {"work_dir": str(tmp_path), "output_dir": str(tmp_path / "downloaded"), "filed": [],
             "runs_root": str(tmp_path / "filed")}

    def collect_and_file(colab, state, resume):
        colab_run.collect_results(colab, state, settings)
        colab_run.file_runs(state, None)

    monkeypatch.setattr(colab_run, "run_notebooks", collect_and_file)
    assert colab_run.drive(colab, state, new_vm=False, keep_vm=keep_vm) == 1
    assert not colab.stopped and state["filed"] == []
    assert os.path.isfile(colab_run.finished_marker(str(tmp_path), os.getpid())) == keep_vm
    assert os.path.isfile(colab_run.resume_marker(str(tmp_path), os.getpid())) == (not keep_vm)
    printed = capsys.readouterr().out
    assert artifact in printed and "resume" in printed
    if not keep_vm:
        assert str(colab_run.STALL_MINUTES) in printed and "watchdog" in printed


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

    monkeypatch.setattr(colab_run.time, "sleep", sleep)
    monkeypatch.setattr(colab_run.time, "time", lambda: clock[0])
    monkeypatch.setattr(colab_run.os, "kill", runner_gone)
    monkeypatch.setattr(colab_run.subprocess, "run", lambda *args, **kwargs: stopped_at.append(clock[0]))
    colab_run.watchdog(SimpleNamespace(work_dir=str(tmp_path), pid=123, session="test"))
    assert stopped_at == [10000.0 + (colab_run.STALL_MINUTES + 1 + progress) * 60]


def test_resuming_retires_the_old_waiting_watchdog(tmp_path, monkeypatch):
    """A resumed runner takes over the idle limit, so an old watchdog cannot stop a later --keep-vm session."""
    (tmp_path / "resume.123").write_text("")
    monkeypatch.setattr(colab_run, "LOG_FILE", str(tmp_path / "run.log"))
    monkeypatch.setattr(colab_run.subprocess, "Popen", lambda *args, **kwargs: None)
    colab_run.start_watchdog("test", str(tmp_path))
    assert os.path.isfile(colab_run.finished_marker(str(tmp_path), 123))

    def unexpected_stop(*args, **kwargs):
        pytest.fail("the old watchdog must exit without stopping the resumed session")

    monkeypatch.setattr(colab_run.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(colab_run.os, "kill", unexpected_stop)
    monkeypatch.setattr(colab_run.subprocess, "run", unexpected_stop)
    colab_run.watchdog(SimpleNamespace(work_dir=str(tmp_path), pid=123, session="test"))


def test_failed_watchdog_start_keeps_the_old_idle_limit(tmp_path, monkeypatch):
    """A failed resume must not disable the watchdog that still bounds the VM's cost."""
    (tmp_path / "resume.123").write_text("")
    monkeypatch.setattr(colab_run, "LOG_FILE", str(tmp_path / "run.log"))

    def cannot_start(*args, **kwargs):
        raise OSError("watchdog could not start")

    monkeypatch.setattr(colab_run.subprocess, "Popen", cannot_start)
    with pytest.raises(OSError, match="could not start"):
        colab_run.start_watchdog("test", str(tmp_path))
    assert not os.path.exists(colab_run.finished_marker(str(tmp_path), 123))


@pytest.mark.parametrize("missing_rows", [False, True])
def test_lost_vm_files_all_complete_local_rows(tmp_path, monkeypatch, capsys, missing_rows):
    """VM loss during collection salvages every complete local row and reports incomplete rows without filing them."""
    monkeypatch.setattr(colab_run, "REPO", str(tmp_path))
    monkeypatch.setattr(colab_run, "LOG_FILE", str(tmp_path / "run.log"))
    monkeypatch.setattr(colab_run, "start_watchdog", lambda *args: None)
    monkeypatch.setattr(colab_run, "usage_text", lambda colab: "mock usage")
    monkeypatch.setattr(colab_run.signal, "signal", lambda *args: None)
    settings = {"EXPERIMENT_NAME": "lost_vm", "RUNS_FILE": "runs/lora/runs.parquet"}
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
             "index": 0, "cell": 1, "notebooks": [["source.ipynb", str(copy_path)]], "remote_dir": "/content/mock",
             "skip_cells": [], "end_cell": None}

    class FinishedNotebook:
        def __init__(self, *args, **kwargs):
            self.notebook = notebook
            self.current = 1

        def run(self, *args, **kwargs):
            pass

    def vm_lost(remote):
        raise colab_run.VMLost("session gone during collection")

    monkeypatch.setattr(colab_run, "NotebookRunner", FinishedNotebook)
    colab = TransferColab(tmp_path, {})
    monkeypatch.setattr(colab, "list_dir", vm_lost)
    assert colab_run.drive(colab, state, new_vm=False, keep_vm=False, resume=True) == 1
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


@pytest.fixture
def offline_runner(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("runner collection tests must not start external processes")

    monkeypatch.setattr(colab_run.subprocess, "run", forbidden)
    monkeypatch.setattr(colab_run.subprocess, "Popen", forbidden)
    monkeypatch.setattr(colab_run, "LOG_FILE", None)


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
    colab_run.NotebookRunner(vm, str(path), "/saved", str(tmp_path / "cells")).run(resume=True)
    cell = colab_run.load_notebook(path)["cells"][0]
    assert cell["execution_count"] == 1
    assert cell["outputs"][0]["text"] == ["(output not downloaded)\n"]

    path = single_cell_notebook(tmp_path)
    vm = SavedCellColab(tmp_path / "vm2", missing="copy_cell000_1.png")
    colab_run.NotebookRunner(vm, str(path), "/saved", str(tmp_path / "cells2")).run(resume=True)
    cell = colab_run.load_notebook(path)["cells"][0]
    assert cell["execution_count"] == 1
    assert cell["outputs"][0]["text"] == ["saved output\n"]
    assert len(cell["outputs"]) == 1


def test_failed_cell_is_saved_before_collection_can_fail(tmp_path, monkeypatch, offline_runner):
    """Collection resume must revisit a failed cell's markers rather than restart the notebook."""
    monkeypatch.setattr(colab_run, "REPO", str(tmp_path))
    path = single_cell_notebook(tmp_path)
    vm = SavedCellColab(tmp_path / "vm", status="ValueError: failed cell")
    state = {"work_dir": str(tmp_path), "output_dir": str(tmp_path / "output"), "filed": [],
             "runs_root": str(tmp_path / "filed"), "index": 0, "cell": None,
             "notebooks": [["copy.ipynb", str(path)]], "remote_dir": "/saved", "overrides": {},
             "skip_cells": [], "start_cell": 0, "end_cell": None}
    monkeypatch.setattr(colab_run, "prepare_copy", lambda *args: None)
    monkeypatch.setattr(colab_run, "upload_inputs", lambda *args: None)
    monkeypatch.setattr(colab_run.NotebookRunner, "launch",
                        lambda *args: {"status": "ValueError: failed cell", "figures": 1})

    def unavailable(*args):
        raise colab_run.CollectionFailed("row transfer unavailable")

    monkeypatch.setattr(colab_run, "collect_results", unavailable)
    colab_run.save_state(state)
    with pytest.raises(colab_run.CollectionFailed):
        colab_run.run_notebooks(vm, state)
    saved = json.loads((tmp_path / "state.json").read_text())
    assert saved["cell"] == 0

    def must_not_restart(*args, **kwargs):
        pytest.fail("resume restarted a cell that already failed on the VM")

    monkeypatch.setattr(colab_run.NotebookRunner, "launch", must_not_restart)
    monkeypatch.setattr(colab_run, "prepare_copy", must_not_restart)
    monkeypatch.setattr(colab_run, "collect_results", lambda *args: None)
    with pytest.raises(colab_run.CellFailed, match="ValueError: failed cell"):
        colab_run.run_notebooks(vm, saved, resume=True)


def test_judge_cache_download_failure_requires_collection_resume(tmp_path, monkeypatch, offline_runner):
    """Paid verdicts on the VM must survive a failed cache transfer for collection resume."""
    monkeypatch.setattr(colab_run, "REPO", str(tmp_path))
    cache = tmp_path / "judge.jsonl"
    cache.write_text('{"key":"existing"}\n')
    output = tmp_path / "output"
    output.mkdir()
    vm = SavedCellColab(tmp_path / "vm", missing="judge.jsonl")

    with pytest.raises(colab_run.CollectionFailed, match="judge.jsonl"):
        colab_run.merge_cache_back(vm, "judge.jsonl", str(output))
    assert cache.read_text() == '{"key":"existing"}\n'

    cache.write_text('{"key":"existing"}\n{"key":"local"}\n')
    vm.missing = None
    (vm.folder / "judge.jsonl").write_bytes(b'{"key":"existing"}\n{"key":"remote"}\n')
    colab_run.merge_cache_back(vm, "judge.jsonl", str(output))
    assert cache.read_text() == '{"key":"existing"}\n{"key":"local"}\n{"key":"remote"}\n'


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
