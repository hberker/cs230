#!/usr/bin/env python3
"""Run any notebook on a Colab GPU, cell by cell, and file each run (one row in its runs parquet + the executed notebook).

    .venv/bin/python colab_run.py run NOTEBOOK [NOTEBOOK ...] --session NAME [options]
    .venv/bin/python colab_run.py ingest --notebook SAVED.ipynb [--row ROW.json] [--runs-root DIR]

`run` (from the repo root):
  1. starts a watchdog, then a VM (A100 by default, retried while none is free; at most 2 sessions at once),
  2. uploads the HF token and OpenAI key (moved outside /content), the `steering/` package, and every file the
     notebook's Settings cell names that exists here (e.g. ICV_DIFFS_FILE, BASE_DEV_FILE, KL_FILE),
  3. runs a copy of each notebook (.colab_work/<session>/notebooks/) cell by cell; each cell's output goes into the
     copy as soon as it finishes (open it to watch). --set NAME=VALUE changes a setting in the copy only.
  4. after each notebook: downloads run_output/ (the row written by save_run + artifacts) and files the notebook
     created at Settings paths (e.g. a new base-answers cache), then `ingest_run` appends the row to the runs parquet
     and copies the executed notebook to <runs dir>/<NN>_<EXPERIMENT_NAME>.ipynb,
  5. always stops the VM (also on errors and Ctrl-C; the watchdog stops it if this script dies or stalls 60 min).

Robustness (from the old ICV/colab/drive.py): every cell runs inside a wrapper that tees its output to a file on the VM
and writes a done marker, so a dropped connection never reruns a finished cell; a `colab exec` that hangs while the
kernel is idle is retried; the driver re-attaches to the live VM after its own errors; a lost VM ends the run at once
(never waits on a VM that no longer exists).
"""
import argparse
import ast
import base64
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from steering.runlog import files_from_notebook, ingest_run   # noqa: E402

REMOTE_ROOT = "/content"
REMOTE_RUN_OUTPUT = "/content/run_output"   # what save_run writes (relative path run_output/ from /content)
SKIP_MARKERS = ["print_for_download(", "base64.b64encode"]   # the VS Code download cell: not needed here
SECRETS = [(os.path.expanduser("~/.cache/huggingface/token"), "/root/.cache/huggingface/token"),
           (os.path.join(REPO, "api_keys/openai_api_key.txt"), "/root/openai_api_key.txt")]
LOG_FILE = None   # set in main: every log line also goes here (and its time is the watchdog's progress signal)


class VMLost(Exception):
    """The Colab session no longer exists: nothing to wait for."""


class CellFailed(Exception):
    """A notebook cell raised an error (a real error in the notebook: don't retry)."""


class DriverError(Exception):
    """Something in this script's own loop failed (a download, a cell that never started): re-attach may help."""


def log(message):
    """Print with a time stamp, and append to the run log."""
    line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")


def heartbeat(work_dir):
    """Touch the heartbeat file: the watchdog stops the VM if this goes 60 minutes without an update."""
    path = os.path.join(work_dir, "heartbeat")
    with open(path, "w") as f:
        f.write(str(time.time()))


# ---------------------------------------------------------------------------
# The colab CLI
# ---------------------------------------------------------------------------

class Colab:
    """Thin wrapper around the `colab` CLI for one session."""

    def __init__(self, session, work_dir):
        self.session = session
        self.work_dir = work_dir

    def cli(self, args, timeout=None, input_text=None):
        """Run `colab <args>`; returns the CompletedProcess, or None if it timed out."""
        try:
            return subprocess.run(["colab", *args], capture_output=True, text=True, timeout=timeout, input=input_text)
        except subprocess.TimeoutExpired:
            return None

    def status(self):
        """`colab status` text for this session ("" if the call timed out). Raises VMLost if the session is gone."""
        result = self.cli(["status", "-s", self.session], timeout=120)
        if result is None:
            return ""
        text = result.stdout + result.stderr
        if "not found" in text or "No active sessions" in text:
            raise VMLost(f"session {self.session} not found")
        heartbeat(self.work_dir)
        return text

    def exists(self):
        try:
            return "Status:" in self.status()
        except VMLost:
            return False

    def is_idle(self):
        return "Status: IDLE" in self.status()

    def wait_idle(self, max_seconds):
        """Wait until the kernel runs nothing (raises VMLost at once if the VM is gone)."""
        started = time.time()
        while not self.is_idle():
            if time.time() - started > max_seconds:
                raise DriverError(f"kernel still busy after {max_seconds / 3600:.1f} h")
            time.sleep(30)

    def exec_code(self, code, timeout=120):
        """Run a short piece of code on the VM; returns its stdout ("" if the call failed or hung)."""
        result = self.cli(["exec", "-s", self.session, "--timeout", str(timeout)], timeout=timeout + 60, input_text=code)
        if result is None:
            return ""
        return result.stdout

    def exec_until(self, code, marker, tries=5, timeout=120):
        """exec_code until its output contains `marker` (each try has its own time limit)."""
        for attempt in range(tries):
            output = self.exec_code(code, timeout)
            if marker in output:
                return output
            self.status()   # raises VMLost if the VM is gone
            log(f"  retry {attempt + 1}: no {marker}")
            time.sleep(15)
        raise DriverError(f"code never printed {marker}")

    def upload(self, local, remote, tries=5):
        for attempt in range(tries):
            result = self.cli(["upload", "-s", self.session, local, remote], timeout=900)
            if result is not None and result.returncode == 0:
                return
            self.status()
            log(f"  upload retry {attempt + 1}: {local}")
            time.sleep(15)
        raise DriverError(f"upload failed: {local}")

    def download(self, remote, local, tries=5):
        """True if the file arrived."""
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        for attempt in range(tries):
            result = self.cli(["download", "-s", self.session, remote, local], timeout=900)
            if result is not None and result.returncode == 0 and os.path.exists(local):
                return True
            if attempt < tries - 1:
                time.sleep(10)
        return False

    def remote_files(self, paths):
        """Which of these remote paths exist on the VM (one exec)."""
        code = ("import os, json\n"
                f"paths = {json.dumps(paths)}\n"
                "found = []\n"
                "for path in paths:\n"
                "    if os.path.isfile(path):\n"
                "        found.append(path)\n"
                "print('FOUND' + json.dumps(found))\n")
        output = self.exec_until(code, "FOUND")
        for line in output.splitlines():
            if line.startswith("FOUND"):
                return json.loads(line[len("FOUND"):])
        return []

    def list_dir(self, remote_dir):
        code = ("import os, json\n"
                f"d = {remote_dir!r}\n"
                "names = sorted(os.listdir(d)) if os.path.isdir(d) else []\n"
                "print('LISTING' + json.dumps(names))\n")
        output = self.exec_until(code, "LISTING")
        for line in output.splitlines():
            if line.startswith("LISTING"):
                return json.loads(line[len("LISTING"):])
        return []

    def new_vm(self, gpu, tries=20, max_sessions=2):
        """Start the VM, retrying every minute while no GPU is free. Refuses if `max_sessions` sessions already run."""
        result = self.cli(["status"], timeout=120)
        text = "" if result is None else result.stdout
        running = text.count("Status:")
        assert running < max_sessions, f"{running} Colab sessions already running (at most {max_sessions} at once)"
        for attempt in range(tries):
            args = ["new", "-s", self.session]
            if gpu:
                args += ["--gpu", gpu]
            result = self.cli(args, timeout=900)
            if result is not None and result.returncode == 0:
                log(f"VM {self.session} started ({gpu or 'CPU'})")
                return
            log(f"no {gpu} free (try {attempt + 1}); retrying in 60 s")
            time.sleep(60)
        raise DriverError(f"no {gpu} after {tries} tries")

    def stop(self):
        result = self.cli(["stop", "-s", self.session], timeout=300)
        log(f"stopped {self.session}: {'' if result is None else (result.stdout + result.stderr).strip()[:200]}")


# ---------------------------------------------------------------------------
# Notebooks
# ---------------------------------------------------------------------------

WRAPPER = r'''
import os as _os, sys as _sys, json as _json, traceback as _tb
_d = "__DIR__"
_os.makedirs(_d, exist_ok=True)
_out = open(_d + "/__TAG__.txt", "w")
class _Tee:
    def __init__(self, stream):
        self.stream = stream
    def write(self, text):
        self.stream.write(text)
        _out.write(text)
        _out.flush()
    def flush(self):
        self.stream.flush()
    def __getattr__(self, name):
        return getattr(self.stream, name)
_figures = [0]
try:
    import matplotlib.pyplot as _plt
    _orig_show = _plt.show
    def _show(*args, **kwargs):
        _figures[0] += 1
        _plt.savefig(_d + "/__TAG___" + str(_figures[0]) + ".png", dpi=100, bbox_inches="tight")
        _plt.close("all")
    _plt.show = _show
except Exception:
    _plt = None
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    _src = __SRC__
    try:
        _src = get_ipython().transform_cell(_src)   # !pip and other IPython syntax
    except NameError:
        pass
    exec(compile(_src, "__TAG__", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    if _plt is not None:
        _plt.show = _orig_show
    _out.close()
    _done = _json.dumps({"status": _status, "figures": _figures[0]})
    with open(_d + "/__TAG__.done", "w") as _f:
        _f.write(_done)
    print("__CELL_DONE__" + _done)
'''


def cell_source(cell):
    source = cell["source"]
    if isinstance(source, list):
        return "".join(source)
    return source


def save_notebook(notebook, path):
    """Write atomically (a crash never leaves half a notebook)."""
    temporary = path + ".tmp"
    with open(temporary, "w") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(temporary, path)


def settings_cell_index(notebook):
    """The Settings cell: the first code cell that assigns EXPERIMENT_NAME."""
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code" and "EXPERIMENT_NAME =" in cell_source(cell):
            return index
    return None


def parse_value(text):
    """--set values: Python literals (1, 0.3, [16, 17], None, "x"), anything else as text."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def assigned_names(source):
    """The names a settings source assigns at its top level."""
    names = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            names.append(node.targets[0].id)
    return names


def apply_overrides(source, overrides):
    """Replace the value of each top-level `NAME = ...` in the settings source; names not found are appended."""
    lines = source.split("\n")
    tree = ast.parse(source)
    edits = []   # (line, col, end line, end col, new text)
    missing = dict(overrides)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in overrides:
                value = node.value
                edits.append((value.lineno - 1, value.col_offset, value.end_lineno - 1, value.end_col_offset,
                              repr(overrides[name])))
                missing.pop(name, None)
    for line, col, end_line, end_col, text in sorted(edits, reverse=True):   # from the end, so positions stay valid
        before = lines[line][:col]
        after = lines[end_line][end_col:]
        lines[line:end_line + 1] = [before + text + after + "   # set by colab_run.py"]
    for name, value in missing.items():
        lines.append(f"{name} = {value!r}   # added by colab_run.py")
    return "\n".join(lines)


def notebook_settings(notebook):
    """Run the Settings cell here (it must be plain assignments) and return its ALL-CAPS values ({} if it can't run)."""
    index = settings_cell_index(notebook)
    if index is None:
        return {}
    namespace = {}
    try:
        exec(compile(cell_source(notebook["cells"][index]), "settings", "exec"), namespace)
    except Exception as error:
        log(f"  could not read the Settings cell here ({type(error).__name__}: {error}); no inputs found")
        return {}
    settings = {}
    for name, value in namespace.items():
        if name.isupper():
            settings[name] = value
    return settings


def path_strings(value):
    """Every string inside a setting value (lists, tuples and dicts searched too)."""
    found = []
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(path_strings(item))
    elif isinstance(value, dict):
        for item in value.values():
            found.extend(path_strings(item))
    return found


def looks_like_repo_path(text):
    """A relative path with a folder and a file extension, e.g. ICV/runs/base_dev_answers_128tok.json."""
    if "/" not in text or text.startswith("/") or "\n" in text or " " in text:
        return False
    return "." in os.path.basename(text)


def input_and_output_paths(settings):
    """(paths to upload: exist here, paths to fetch back if the notebook creates them: don't exist here)."""
    inputs, outputs = [], []
    for name, value in settings.items():
        if name == "RUNS_FILE":   # the run log is never uploaded: rows are added here, on the laptop
            continue
        for text in path_strings(value):
            if not looks_like_repo_path(text):
                continue
            if os.path.isfile(os.path.join(REPO, text)):
                if text not in inputs:
                    inputs.append(text)
            elif text not in outputs:
                outputs.append(text)
    return inputs, outputs


class NotebookDriver:
    """Runs one notebook copy cell by cell on the VM; each cell's outputs go into the copy as soon as it finishes."""

    def __init__(self, colab, notebook_path, tag, remote_dir, skip_cells=(), start_cell=0, end_cell=None,
                 cell_hours=6.0):
        self.colab = colab
        self.path = notebook_path
        self.tag = tag                  # unique per notebook in this run, e.g. "nb1"
        self.remote_dir = remote_dir    # per-run folder on the VM for cell outputs and done markers
        self.skip_cells = set(skip_cells)
        self.start_cell = start_cell
        self.end_cell = end_cell
        self.cell_seconds = cell_hours * 3600
        self.cells_dir = os.path.join(colab.work_dir, "cells")
        os.makedirs(self.cells_dir, exist_ok=True)
        with open(notebook_path) as f:
            self.notebook = json.load(f)
        self.current = None             # index of the cell being run

    def cell_tag(self, index):
        return f"{self.tag}_cell{index:03d}"

    def remote(self, index, suffix):
        return f"{self.remote_dir}/{self.cell_tag(index)}{suffix}"

    def done_on_vm(self, index):
        """True / False if the cell's done marker exists on the VM; None if the check itself got no answer."""
        code = f'import os; print("DONE_YES" if os.path.exists({self.remote(index, ".done")!r}) else "DONE_NO")'
        output = self.colab.exec_code(code, timeout=60)
        if "DONE_YES" in output:
            return True
        if "DONE_NO" in output:
            return False
        return None

    def checked_done(self, index):
        """done_on_vm, asked up to 5 times (an unanswered check is not a 'no')."""
        for _ in range(5):
            answer = self.done_on_vm(index)
            if answer is not None:
                return answer
            self.colab.status()   # VMLost if the VM is gone
            time.sleep(15)
        raise DriverError("done marker check never answered")

    def launch(self, index, script, capture_path):
        """Run the cell's script; returns its done info (dict) if the fast path saw it finish, else None."""
        with open(capture_path, "w") as capture:
            process = subprocess.Popen(["colab", "exec", "-s", self.colab.session, "-f", script, "--timeout", "21600"],
                                       stdout=capture, stderr=subprocess.STDOUT)
        try:
            started = time.time()
            shown = 0
            last_status = started
            idle_since = None
            while process.poll() is None:
                time.sleep(2)
                shown = self.show_progress(capture_path, shown)
                now = time.time()
                if now - started > self.cell_seconds:
                    raise DriverError(f"cell {index} ran longer than {self.cell_seconds / 3600:.1f} h")
                if now - started < 180 or now - last_status < 30:
                    continue
                last_status = now
                if self.colab.is_idle():   # kernel runs nothing: the cell finished, or never started
                    if idle_since is None:
                        idle_since = now
                    elif now - idle_since > 20:
                        break              # the exec call hangs: check the done marker instead
                else:
                    idle_since = None
        finally:
            if process.poll() is None:
                process.kill()
        self.show_progress(capture_path, shown)
        with open(capture_path) as f:
            for line in f:
                if line.startswith("__CELL_DONE__"):
                    return json.loads(line[len("__CELL_DONE__"):])
        return None

    def show_progress(self, capture_path, shown):
        """Log the cell's new output lines (so long cells show their progress); returns how many lines are shown."""
        with open(capture_path) as f:
            lines = f.read().split("\n")
        complete = lines[:-1]   # the last piece may be a half-written line
        for line in complete[shown:]:
            if not line.startswith("__CELL_DONE__") and line.strip():
                log(f"    | {line[:300]}")
        return max(shown, len(complete))

    def run_cell(self, index, resume=False):
        """Run one cell (or, with resume, first check whether it already finished on the VM). Returns its done info."""
        source = cell_source(self.notebook["cells"][index])
        script = os.path.join(self.cells_dir, f"{self.cell_tag(index)}.py")
        wrapped = WRAPPER.replace("__DIR__", self.remote_dir).replace("__TAG__", self.cell_tag(index))
        wrapped = wrapped.replace("__SRC__", repr(source))
        with open(script, "w") as f:
            f.write(wrapped)
        capture = os.path.join(self.cells_dir, f"{self.cell_tag(index)}.out")

        if resume:   # re-attaching: the cell may still be running, or already done
            self.colab.wait_idle(self.cell_seconds)
            if self.checked_done(index):
                log(f"  resume: cell {index} already finished on the VM")
                return self.read_done(index)
            log(f"  resume: cell {index} not finished, running it")

        for attempt in range(4):
            info = self.launch(index, script, capture)
            if info is not None:
                return info
            # Slow path: the exec call ended or hung without the done line. Wait for the kernel, then look for the marker.
            time.sleep(5)
            self.colab.wait_idle(self.cell_seconds)
            if self.checked_done(index):
                return self.read_done(index)
            log(f"  attempt {attempt + 1}: cell {index} did not run (no done marker), retrying")
        raise DriverError(f"cell {index} never ran after 4 attempts")

    def read_done(self, index):
        local = os.path.join(self.cells_dir, f"{self.cell_tag(index)}.done")
        if not self.colab.download(self.remote(index, ".done"), local):
            raise DriverError(f"no done marker for cell {index}")
        with open(local) as f:
            return json.loads(f.read())

    def cell_outputs(self, index, info):
        """The cell's notebook outputs: its printed text (the copy kept on the VM) and its figures."""
        outputs = []
        text_file = os.path.join(self.cells_dir, f"{self.cell_tag(index)}.txt")
        if self.colab.download(self.remote(index, ".txt"), text_file, tries=3):
            with open(text_file) as f:
                text = f.read()
        else:
            text = "(output not downloaded)\n"
        if text.strip():
            outputs.append({"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)})
        for figure in range(1, info.get("figures", 0) + 1):
            png = os.path.join(self.cells_dir, f"{self.cell_tag(index)}_{figure}.png")
            if self.colab.download(self.remote(index, f"_{figure}.png"), png, tries=2):
                with open(png, "rb") as f:
                    data = base64.b64encode(f.read()).decode()
                outputs.append({"output_type": "display_data", "metadata": {},
                                "data": {"image/png": data, "text/plain": ["<Figure>"]}})
        return outputs, text

    def run(self, resume_at=None):
        """Run every code cell from start_cell (or resume_at) to end_cell. Raises CellFailed on a notebook error."""
        first = self.start_cell if resume_at is None else resume_at
        count = 0
        for index, cell in enumerate(self.notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            if self.end_cell is not None and index > self.end_cell:
                break
            if index < first:
                count = max(count, cell.get("execution_count") or 0)
                continue
            cell["outputs"] = []
            cell["execution_count"] = None
            source = cell_source(cell)
            skip = index in self.skip_cells or not source.strip()
            for marker in SKIP_MARKERS:
                if marker in source:
                    skip = True
            if skip:
                save_notebook(self.notebook, self.path)
                continue
            count += 1
            self.current = index
            started = time.time()
            first_line = source.strip().splitlines()[0][:70]
            log(f"cell {index}: {first_line}")
            info = self.run_cell(index, resume=(resume_at is not None and index == resume_at))
            outputs, text = self.cell_outputs(index, info)
            cell["outputs"] = outputs
            cell["execution_count"] = count
            save_notebook(self.notebook, self.path)
            heartbeat(self.colab.work_dir)
            ok = info["status"] == "ok"
            log(f"  done in {time.time() - started:.0f} s: {'ok' if ok else 'FAILED'}")
            if not ok:
                raise CellFailed(f"cell {index} failed:\n{info['status'][-3000:]}")
        self.current = None


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def setup_vm(colab):
    """Folders, secrets (moved outside /content, so they are never downloaded back) and the steering package."""
    folders = ["/content/steering", REMOTE_RUN_OUTPUT, "/root/.cache/huggingface"]
    code = ("import os\n"
            f"for d in {folders!r}:\n"
            "    os.makedirs(d, exist_ok=True)\n"
            "print('MKDIR_OK')\n")
    colab.exec_until(code, "MKDIR_OK", timeout=120)

    for local, final in SECRETS:
        if not os.path.exists(local):
            log(f"  missing {local} (the notebook will ask for it)")
            continue
        staging = "/content/" + os.path.basename(final) + ".upload"
        colab.upload(local, staging)
        code = ("import os, shutil\n"
                f"shutil.move({staging!r}, {final!r})\n"
                f"print('MOVED' if os.path.exists({final!r}) else 'MISSING')\n")
        colab.exec_until(code, "MOVED", timeout=120)

    package = os.path.join(REPO, "steering")
    for name in sorted(os.listdir(package)):
        if name.endswith(".py"):
            colab.upload(os.path.join(package, name), f"/content/steering/{name}")
    log("VM set up: secrets, steering/")


def make_remote_dirs(colab, paths):
    folders = []
    for path in paths:
        folder = os.path.dirname(f"{REMOTE_ROOT}/{path}")
        if folder not in folders:
            folders.append(folder)
    if not folders:
        return
    code = ("import os\n"
            f"for d in {folders!r}:\n"
            "    os.makedirs(d, exist_ok=True)\n"
            "print('MKDIR_OK')\n")
    colab.exec_until(code, "MKDIR_OK", timeout=120)


def fetch_run_output(colab, local_dir):
    """Download every file in /content/run_output not downloaded yet. Returns the new local paths."""
    os.makedirs(local_dir, exist_ok=True)
    new_paths = []
    for name in colab.list_dir(REMOTE_RUN_OUTPUT):
        local = os.path.join(local_dir, name)
        if os.path.exists(local) and not name.startswith("partial_"):
            continue
        if colab.download(f"{REMOTE_RUN_OUTPUT}/{name}", local):
            new_paths.append(local)
        else:
            log(f"  could not download run_output/{name}")
    return new_paths


def ingest_outputs(local_dir, notebook_copy, ingested, runs_root):
    """ingest_run every downloaded row not ingested yet. Returns the EXPERIMENT_NAMEs filed."""
    names = []
    for file_name in sorted(os.listdir(local_dir)):
        if not file_name.endswith("_row.json") or file_name in ingested:
            continue
        row_file = os.path.join(local_dir, file_name)
        with open(row_file) as f:
            row = json.load(f)
        runs_file = os.path.join(REPO, row["runs_file"])
        if runs_root is not None:
            runs_file = os.path.join(runs_root, os.path.basename(row["runs_file"]))
        run_number, record = ingest_run(row_file, notebook_copy, runs_file=runs_file, artifacts_dir=local_dir)
        log(f"filed run {run_number:02d} {row['EXPERIMENT_NAME']} -> {os.path.relpath(runs_file, REPO)}"
            + (f", {os.path.relpath(record, REPO)}" if record else ""))
        ingested.add(file_name)
        names.append(row["EXPERIMENT_NAME"])
    return names


def start_watchdog(session, work_dir, stall_minutes):
    """A separate process that stops the VM if this script dies or makes no progress for `stall_minutes`."""
    heartbeat(work_dir)
    command = [sys.executable, os.path.abspath(__file__), "_watchdog", "--session", session, "--work-dir", work_dir,
               "--pid", str(os.getpid()), "--stall-minutes", str(stall_minutes)]
    watchdog_log = open(os.path.join(work_dir, "watchdog.log"), "a")
    subprocess.Popen(command, stdout=watchdog_log, stderr=subprocess.STDOUT, start_new_session=True)


def watchdog(args):
    """Loop: VM stopped by the runner -> exit; runner gone -> stop the VM; no heartbeat for stall minutes -> stop it."""
    finished = os.path.join(args.work_dir, "finished")
    beat = os.path.join(args.work_dir, "heartbeat")
    while True:
        time.sleep(60)
        if os.path.exists(finished):
            return
        alive = True
        try:
            os.kill(args.pid, 0)
        except OSError:
            alive = False
        stale_minutes = (time.time() - os.path.getmtime(beat)) / 60 if os.path.exists(beat) else 0
        if not alive or stale_minutes > args.stall_minutes:
            reason = "runner gone" if not alive else f"no progress for {stale_minutes:.0f} min"
            print(f"[watchdog] {datetime.datetime.now():%H:%M:%S} {reason}: stopping {args.session}", flush=True)
            for _ in range(3):
                try:
                    subprocess.run(["colab", "stop", "-s", args.session], capture_output=True, timeout=300)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if alive:
                os.kill(args.pid, signal.SIGTERM)
            return


def prepare_copy(notebook_path, copies_dir, overrides):
    """Copy the notebook (outputs cleared) into the work dir, with --set overrides applied to its Settings cell."""
    with open(notebook_path) as f:
        notebook = json.load(f)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    if overrides:   # only the settings this notebook has (check_overrides made sure each exists somewhere)
        index = settings_cell_index(notebook)
        assert index is not None, f"{notebook_path}: no Settings cell (EXPERIMENT_NAME = ...) for --set"
        source = cell_source(notebook["cells"][index])
        own = {}
        for name, value in overrides.items():
            if name in assigned_names(source):
                own[name] = value
        notebook["cells"][index]["source"] = apply_overrides(source, own).splitlines(keepends=True)
    os.makedirs(copies_dir, exist_ok=True)
    copy_path = os.path.join(copies_dir, os.path.basename(notebook_path))
    save_notebook(notebook, copy_path)
    return copy_path, notebook


def check_overrides(notebook_paths, overrides):
    """Every --set name must be a setting of at least one of the notebooks (catches typos before a VM starts)."""
    known = set()
    for path in notebook_paths:
        with open(path) as f:
            notebook = json.load(f)
        index = settings_cell_index(notebook)
        if index is not None:
            known.update(assigned_names(cell_source(notebook["cells"][index])))
    for name in overrides:
        assert name in known, f"--set {name}: no notebook has this setting"


def drive_with_reattach(colab, driver, attempts=3):
    """Run the notebook; after an error in this script's own loop, re-attach to the live VM at the current cell."""
    resume_at = None
    for attempt in range(attempts):
        try:
            driver.run(resume_at=resume_at)
            return
        except DriverError as error:
            if driver.current is None or not colab.exists():
                raise
            resume_at = driver.current
            log(f"driver error ({error}); re-attaching at cell {resume_at} (try {attempt + 1})")
    raise DriverError("gave up re-attaching")


def run(args):
    global LOG_FILE
    work_dir = os.path.join(REPO, ".colab_work", args.session)
    os.makedirs(work_dir, exist_ok=True)
    LOG_FILE = os.path.join(work_dir, "run.log")
    for stale in ["finished", "heartbeat"]:
        if os.path.exists(os.path.join(work_dir, stale)):
            os.remove(os.path.join(work_dir, stale))
    colab = Colab(args.session, work_dir)
    overrides = {}
    for item in args.set or []:
        name, _, value = item.partition("=")
        overrides[name.strip()] = parse_value(value.strip())
    check_overrides(args.notebooks, overrides)
    runs_root = os.path.abspath(args.runs_root) if args.runs_root else None
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    remote_dir = f"/content/_run/{stamp}"                       # cell outputs and done markers of this run
    output_dir = os.path.join(work_dir, "run_output", stamp)    # this run's downloaded run_output/
    partials_dir = os.path.join(REPO, ".colab_work", "partials")
    os.makedirs(partials_dir, exist_ok=True)

    usage = subprocess.run(["colab", "usage"], capture_output=True, text=True).stdout.strip().splitlines()
    log(f"start: {' | '.join(usage[:2])}")
    log(f"log: {os.path.relpath(LOG_FILE, REPO)}")

    if args.attach:
        assert colab.exists(), f"--attach: session {args.session} is not running"
    else:
        assert not colab.exists(), f"session {args.session} already exists (use --attach, or another --session)"
    start_watchdog(args.session, work_dir, args.stall_minutes)   # before `colab new`

    def on_signal(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, on_signal)

    failed = False
    try:
        if not args.attach:
            colab.new_vm(args.gpu)
            colab.wait_idle(600)
            setup_vm(colab)
        uploaded = set()
        ingested = set()
        for number, notebook_path in enumerate(args.notebooks, start=1):
            log(f"===== notebook {notebook_path}")
            copy_path, notebook = prepare_copy(notebook_path, os.path.join(work_dir, "notebooks"), overrides)
            settings = notebook_settings(notebook)
            inputs, outputs = input_and_output_paths(settings)
            for path in args.upload or []:
                if path not in inputs:
                    inputs.append(path)
            make_remote_dirs(colab, inputs + outputs)
            for path in inputs:
                if path not in uploaded:
                    colab.upload(os.path.join(REPO, path), f"{REMOTE_ROOT}/{path}")
                    uploaded.add(path)
            log(f"  inputs: {inputs or 'none'}")
            name = settings.get("EXPERIMENT_NAME", "")
            partial = os.path.join(partials_dir, f"partial_{name}.json")
            if name and os.path.exists(partial):   # scores saved by an earlier, interrupted run of this experiment
                colab.upload(partial, f"{REMOTE_RUN_OUTPUT}/partial_{name}.json")
                log(f"  uploaded {os.path.relpath(partial, REPO)} (resume)")

            driver = NotebookDriver(colab, copy_path, f"nb{number}", remote_dir, skip_cells=args.skip_cells,
                                    start_cell=args.start_cell, end_cell=args.end_cell, cell_hours=args.cell_hours)
            notebook_ok = False
            try:
                drive_with_reattach(colab, driver)
                notebook_ok = True
            except CellFailed as error:
                log(str(error))
            finally:
                if colab.exists():
                    for path in fetch_run_output(colab, output_dir):
                        log(f"  downloaded {os.path.relpath(path, REPO)}")
                        if os.path.basename(path).startswith("partial_"):
                            shutil.copyfile(path, os.path.join(partials_dir, os.path.basename(path)))
                    for path in colab.remote_files([f"{REMOTE_ROOT}/{p}" for p in outputs]):
                        local = os.path.join(REPO, path[len(REMOTE_ROOT) + 1:])
                        if not os.path.exists(local) and colab.download(path, local):
                            log(f"  new file from the notebook: {os.path.relpath(local, REPO)}")
            filed = ingest_outputs(output_dir, copy_path, ingested, runs_root)
            for filed_name in filed:
                done_partial = os.path.join(partials_dir, f"partial_{filed_name}.json")
                if os.path.exists(done_partial):
                    os.remove(done_partial)
            if not filed:
                log(f"  no run was saved; the executed copy is {os.path.relpath(copy_path, REPO)}")
            if not notebook_ok:
                failed = True
                break
    except VMLost as error:
        log(f"VM lost: {error}")
        failed = True
    except (DriverError, AssertionError, KeyboardInterrupt) as error:
        log(f"stopped: {error}")
        failed = True
    finally:
        if not args.keep_vm:
            colab.stop()
        with open(os.path.join(work_dir, "finished"), "w") as f:
            f.write("done")
        usage = subprocess.run(["colab", "usage"], capture_output=True, text=True).stdout.strip().splitlines()
        log(f"end: {' | '.join(usage[:2])}")
    return 1 if failed else 0


def ingest(args):
    """File a run made outside this script (e.g. VS Code + Colab): the row comes from --row or the notebook's printout."""
    runs_file = None
    if args.row:
        row_files = [args.row]
        artifacts_dir = os.path.dirname(os.path.abspath(args.row))
    else:
        artifacts_dir = os.path.join(REPO, ".colab_work", "ingest")
        row_files = []
        for path in files_from_notebook(args.notebook, artifacts_dir):
            if path.endswith("_row.json"):
                row_files.append(path)
        assert row_files, "no FILE ..._row.json printout in the notebook (run its print_for_download cell, save, retry)"
    for row_file in row_files:
        if args.runs_root:
            with open(row_file) as f:
                runs_file = os.path.join(os.path.abspath(args.runs_root), os.path.basename(json.load(f)["runs_file"]))
        ingest_run(row_file, args.notebook, runs_file=runs_file, artifacts_dir=artifacts_dir)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="run notebooks on one Colab VM and file each run")
    run_parser.add_argument("notebooks", nargs="+", help="notebooks to run, one after the other (Gemma loads once)")
    run_parser.add_argument("--session", "-s", required=True, help="Colab session name, e.g. cs230-lora")
    run_parser.add_argument("--gpu", default="A100", help="GPU type (A100); '' for a CPU VM")
    run_parser.add_argument("--set", action="append", metavar="NAME=VALUE",
                            help="change a setting in the run copies (of the notebooks that have it)")
    run_parser.add_argument("--upload", action="append", metavar="PATH", help="extra repo file to upload")
    run_parser.add_argument("--runs-root", help="file the runs in this folder instead (e.g. a scratch folder for a test)")
    run_parser.add_argument("--skip-cells", type=int, nargs="*", default=[], help="cell indices to leave out")
    run_parser.add_argument("--start-cell", type=int, default=0, help="first cell index to run")
    run_parser.add_argument("--end-cell", type=int, default=None, help="last cell index to run")
    run_parser.add_argument("--cell-hours", type=float, default=6.0, help="give up on a cell after this long")
    run_parser.add_argument("--stall-minutes", type=float, default=60, help="watchdog: stop the VM after this long without progress")
    run_parser.add_argument("--attach", action="store_true", help="use a running session (no new VM, no setup)")
    run_parser.add_argument("--keep-vm", action="store_true", help="don't stop the VM at the end")

    ingest_parser = commands.add_parser("ingest", help="file a run made elsewhere (VS Code + Colab)")
    ingest_parser.add_argument("--notebook", required=True, help="the saved, executed notebook")
    ingest_parser.add_argument("--row", help="the run's _row.json (default: decoded from the notebook's printout)")
    ingest_parser.add_argument("--runs-root", help="file the run in this folder instead")

    watchdog_parser = commands.add_parser("_watchdog")
    watchdog_parser.add_argument("--session", required=True)
    watchdog_parser.add_argument("--work-dir", required=True)
    watchdog_parser.add_argument("--pid", type=int, required=True)
    watchdog_parser.add_argument("--stall-minutes", type=float, default=60)

    args = parser.parse_args()
    os.chdir(REPO)
    if args.command == "run":
        sys.exit(run(args))
    if args.command == "ingest":
        sys.exit(ingest(args))
    watchdog(args)


if __name__ == "__main__":
    main()
