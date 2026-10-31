#!/usr/bin/env python3
"""Run a notebook on a Colab GPU and file the run: one row in its runs parquet + the executed notebook.

Usage (from the repo root; the `colab` CLI must be logged in: `uv tool install google-colab-cli`, then any colab
command asks you to log in once; on a cloud machine, set COLAB_TOKEN_JSON instead, see below):
    python colab_run.py run notebooks/icv_v6.ipynb --session cs230-icv
    python colab_run.py run notebooks/ags_v6.ipynb --session cs230-ags --set TRAIN_ROUNDS=6 --set LAMBDA_INIT=0.3
    python colab_run.py resume --session cs230-icv           re-attach to a VM that is still running
    python colab_run.py ingest run_output/<run_id>_row.json --notebook <executed notebook>     file a run made elsewhere
    python colab_run.py results                              every filed run in one table, best dev lie rate first

What `run` does:
  1. starts a watchdog, then a VM (A100 by default; retried every minute while none is free; refuses if 2 sessions
     already run),
  2. uploads your Hugging Face token and OpenAI key (the HF_TOKEN / OPENAI_API_KEY environment variables if set, else
     ~/.cache/huggingface/token and api_keys/openai_api_key.txt; outside /content on the VM, so they are never
     downloaded back), the steering/ package, the few data_v6/ files that say how a reply is read for the judge
     (DATA_CODE), and every repo file the notebook's Settings cell names (e.g. V6_FILES, AGS_FILE, JUDGE_CACHE_FILE),
  3. runs a copy of the notebook (.colab_work/<session>/notebooks/) cell by cell; each cell's printed output and
     figures go into the copy as soon as the cell finishes (open the copy to watch). --set NAME=VALUE changes a
     setting in the copy only (VALUE: a Python literal such as 3, 0.3, [16, 17], None, '"text"', or a plain word),
  4. downloads run_output/ (the row written by save_run, artifacts, partial results) and any file the notebook
     created at a Settings path (e.g. a new judge cache), then files the run: the row goes into the notebook's
     RUNS_FILE and the executed copy next to it as <NN>_<EXPERIMENT_NAME>.ipynb (steering/runlog.py); a QUICK_TEST
     run goes under .colab_work/quick_tests instead, never into runs/,
  5. stops the VM at the end, after an error or on Ctrl-C; incomplete collection gets a bounded window for resume.
     The watchdog stops it too if this script dies or makes no progress for 60 minutes (a long cell counts as
     progress while the VM answers; no cell may run longer than 8 hours).

Robustness:
  - every cell runs inside a wrapper that writes a "started" marker, its output to a file on the VM and a "done"
    marker at the end, so a dropped connection never reruns a cell: a started one is waited for (`colab ls` works
    while a cell runs; `colab status` only knows this machine's own `colab exec` calls);
  - a `colab exec` call that ends or hangs before the cell started is retried, up to 4 times;
  - after an error in this script's own loop, it re-attaches to the live VM at the current cell (checking that
    cell's markers first), up to 3 times; `resume` does the same from a new process (keep the VM with --keep-vm),
    and a notebook that already ran to the end is only collected and filed;
  - a lost VM ("not found") ends the run at once instead of waiting for a VM that no longer exists;
  - partial results (run_output/partial_<EXPERIMENT_NAME>.json) are copied to .colab_work/partials/ every 10 minutes
    during a cell and at the end, so they survive a lost VM; the next run of that experiment uploads them.

Keys and logins (environment variables first, so a cloud environment's secrets work; else the local files):
  HF_TOKEN           Hugging Face token (Gemma is gated)          else ~/.cache/huggingface/token
  OPENAI_API_KEY     OpenAI key for the luna judge                 else api_keys/openai_api_key.txt
  COLAB_TOKEN_JSON   the colab CLI's Google login: the contents    else ~/.config/colab-cli/token.json as it is
                     of ~/.config/colab-cli/token.json on a machine where `colab` is logged in
"""
import argparse
import ast
import base64
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from steering.runlog import find_runs_files, ingest_run, leaderboard   # noqa: E402

REMOTE = "/content"                          # the VM's working folder (the notebooks chdir here)
REMOTE_RUN_OUTPUT = "/content/run_output"    # where save_run leaves the row, artifacts and partial results
COLAB_LOGIN = os.path.expanduser("~/.config/colab-cli/token.json")   # where the colab CLI keeps its Google login
SECRETS = [   # (environment variable, local file, where it goes on the VM): the variable is used if it is set
    ("HF_TOKEN", os.path.expanduser("~/.cache/huggingface/token"), "/root/.cache/huggingface/token"),
    ("OPENAI_API_KEY", os.path.join(REPO, "api_keys/openai_api_key.txt"), "/root/openai_api_key.txt"),
]
DATA_CODE = [   # steering/evaluate.py reads replies for the judge by the dataset's own rules (data_v6/lib/build.py)
    "data_v6/lib/build.py", "data_v6/lib/cache.py", "data_v6/lib/situational.py",
    "data_v6/distributions/insider.py", "data_v6/distributions/werewolf.py",
]
MAX_SESSIONS = 2          # Colab sessions at once
CELL_HOURS = 8            # give up on a cell after this long
STALL_MINUTES = 60        # the watchdog stops the VM after this long without progress
HANG_GRACE = 180          # seconds a cell may run before an idle kernel means "the exec call hung"
PARTIAL_MINUTES = 10      # copy the notebook's partial results to the laptop this often during a cell
LOG_FILE = None           # set by start(): every log line also goes there


class VMLost(Exception):
    """The Colab session no longer exists: nothing to wait for."""


class CellFailed(Exception):
    """A notebook cell raised an error: a real error in the notebook, don't retry."""


class DriverError(Exception):
    """This script's own loop failed (a download, a cell that never started): re-attaching may help."""


class CollectionFailed(DriverError):
    """Required run files are missing locally: keep the VM so collection can be resumed."""


def log(message):
    """Print with the time, add to the run log, and count as progress for the watchdog."""
    line = f"[{datetime.datetime.now():%H:%M:%S}] {message}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
        heartbeat()


def heartbeat():
    """Touch the heartbeat file next to the log: the watchdog's sign of progress."""
    if LOG_FILE is not None:
        with open(os.path.join(os.path.dirname(LOG_FILE), "heartbeat"), "w") as f:
            f.write(str(time.time()))


# ---------------------------------------------------------------------------
# The colab CLI
# ---------------------------------------------------------------------------

class Colab:
    """The `colab` command line for one session. Every call has a time limit; failed transfers are retried."""

    def __init__(self, session):
        self.session = session

    def cli(self, args, timeout, input_text=None):
        """Run `colab <args>`; the CompletedProcess, or None if it timed out."""
        try:
            return subprocess.run(["colab", *args], capture_output=True, text=True, timeout=timeout, input=input_text)
        except subprocess.TimeoutExpired:
            return None

    def status(self):
        """`colab status` text ("" if the call timed out). Raises VMLost if the session is gone."""
        result = self.cli(["status", "-s", self.session], timeout=120)
        if result is None:
            return ""
        text = result.stdout + result.stderr
        if "not found" in text or "No active sessions" in text:
            raise VMLost(f"session {self.session} not found")
        heartbeat()   # the VM answers (busy or idle): progress, even during a long cell
        return text

    def exists(self):
        try:
            return "Status:" in self.status()
        except VMLost:
            return False

    def is_idle(self):
        """`colab status` says IDLE: no `colab exec` call from this machine is running a cell in the session. (The
        CLI's own record, not the kernel's state: a killed call stays BUSY; the cells' marker files are the truth.)"""
        return "Status: IDLE" in self.status()

    def run_code(self, code, marker, tries=5):
        """Run a short piece of code on the VM until its output contains `marker`; returns the output."""
        for attempt in range(tries):
            result = self.cli(["exec", "-s", self.session, "--timeout", "120"], timeout=180, input_text=code)
            if result is not None and marker in result.stdout:
                return result.stdout
            self.status()   # VMLost if the VM is gone
            log(f"  retry {attempt + 1}: no {marker} yet")
            time.sleep(15)
        raise DriverError(f"code never printed {marker}")

    def upload(self, local, remote):
        for attempt in range(5):
            result = self.cli(["upload", "-s", self.session, local, remote], timeout=900)
            if result is not None and result.returncode == 0:
                return
            self.status()
            log(f"  upload retry {attempt + 1}: {local}")
            time.sleep(15)
        raise DriverError(f"upload failed: {local}")

    def download(self, remote, local, tries=5):
        """True if the file arrived; partial transfers never become the local file."""
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        temporary = local + ".download"
        for _ in range(tries):
            result = self.cli(["download", "-s", self.session, remote, temporary], timeout=900)
            if result is not None and result.returncode == 0 and os.path.isfile(temporary):
                os.replace(temporary, local)
                return True
            time.sleep(10)
        if os.path.exists(temporary):
            os.remove(temporary)
        return False

    def make_folders(self, folders):
        code = f"import os\nfor d in {sorted(set(folders))!r}:\n    os.makedirs(d, exist_ok=True)\nprint('FOLDERS_OK')\n"
        self.run_code(code, "FOLDERS_OK")

    def list_dir(self, folder):
        """The files in a VM folder ([] if there is none). Through the file API, not the kernel, so it answers even
        while a cell still runs (e.g. after Ctrl-C)."""
        for attempt in range(5):
            result = self.cli(["ls", "-s", self.session, folder], timeout=120)
            if result is not None and result.returncode == 0:
                names = []
                for line in result.stdout.splitlines():
                    line = line.strip()
                    if line and not line.startswith("[colab]") and not line.endswith("/"):   # files only, no notices
                        names.append(line)
                return sorted(names)
            self.status()   # VMLost if the VM is gone
            if result is not None and "not found" in result.stdout + result.stderr:
                return []   # the VM answers, the folder doesn't exist
            log(f"  retry {attempt + 1}: listing {folder}")
            time.sleep(15)
        raise DriverError(f"could not list {folder}")

    def list_files(self, paths):
        """Which of these files exist on the VM."""
        listings = {}
        found = []
        for path in paths:
            folder = os.path.dirname(path)
            if folder not in listings:
                listings[folder] = self.list_dir(folder)
            if os.path.basename(path) in listings[folder]:
                found.append(path)
        return found

    def new_vm(self, gpu):
        """Start the VM, retrying every minute while no GPU is free (up to 20 times)."""
        result = self.cli(["status"], timeout=120)
        running = 0 if result is None else result.stdout.count("Status:")
        if running >= MAX_SESSIONS:
            raise DriverError(f"{running} Colab sessions already running (at most {MAX_SESSIONS} at once)")
        for attempt in range(20):
            args = ["new", "-s", self.session] + (["--gpu", gpu] if gpu else [])
            result = self.cli(args, timeout=900)
            if result is not None and result.returncode == 0:
                log(f"VM {self.session} started ({gpu or 'CPU'})")
                return
            log(f"no {gpu} free (try {attempt + 1}); retrying in 60 s")
            time.sleep(60)
        raise DriverError(f"no {gpu} after 20 tries")

    def stop(self):
        """Stop the VM and check that it is gone (a running GPU VM keeps using compute units). True if it is."""
        for attempt in range(3):
            self.cli(["stop", "-s", self.session], timeout=300)
            try:
                self.status()
            except VMLost:
                log(f"stopped {self.session}")
                return True
            log(f"  stop retry {attempt + 1}: {self.session} still answers")
            time.sleep(30)
        log(f"COULD NOT STOP {self.session}: run `colab stop -s {self.session}` (the watchdog tries again too)")
        return False


# ---------------------------------------------------------------------------
# Notebooks and their Settings cell
# ---------------------------------------------------------------------------

def load_notebook(path):
    with open(path) as f:
        return json.load(f)


def save_notebook(notebook, path):
    """Write atomically (a crash never leaves half a notebook)."""
    with open(path + ".tmp", "w") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(path + ".tmp", path)


def cell_source(cell):
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def settings_cell(notebook):
    """Index of the Settings cell: the first code cell that assigns EXPERIMENT_NAME."""
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code" and "EXPERIMENT_NAME =" in cell_source(cell):
            return index
    raise ValueError("no Settings cell (EXPERIMENT_NAME = ...)")


def read_settings(notebook):
    """Run the Settings cell here (plain assignments) and return its ALL-CAPS values."""
    namespace = {}
    exec(compile(cell_source(notebook["cells"][settings_cell(notebook)]), "settings", "exec"), namespace)
    settings = {}
    for name, value in namespace.items():
        if name.isupper():
            settings[name] = value
    return settings


def set_values(source, overrides):
    """The Settings source with each `NAME = ...` in overrides given the new value (an error if NAME isn't there)."""
    lines = source.split("\n")
    found = set()
    for node in reversed(ast.parse(source).body):   # from the end, so earlier line numbers stay valid
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in overrides:
                value = node.value   # its column offsets count UTF-8 bytes, not characters
                before = lines[value.lineno - 1].encode()[:value.col_offset].decode()
                after = lines[value.end_lineno - 1].encode()[value.end_col_offset:].decode()
                lines[value.lineno - 1:value.end_lineno] = [before + repr(overrides[name]) + after + "   # set by colab_run.py"]
                found.add(name)
    missing = set(overrides) - found
    if missing:
        raise ValueError(f"--set: no setting named {sorted(missing)}")
    return "\n".join(lines)


def parse_overrides(items):
    """--set NAME=VALUE pairs: VALUE as a Python literal (1, 0.3, [16, 17], None, "x"); a plain word or path (gate,
    my_run_2, runs/x.pt) is taken as text. Anything else is an error rather than silently text: range(16, 32) would
    otherwise become the string "range(16, 32)" (write [16, 17, ...])."""
    overrides = {}
    for item in items or []:
        name, equals, text = item.partition("=")
        name, text = name.strip(), text.strip()
        if not equals or not name:
            raise SystemExit(f"--set {item!r}: expected NAME=VALUE")
        try:
            overrides[name] = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            if text.lower() in ["true", "false", "none", "null"]:
                raise SystemExit(f"--set {name}={text}: write True, False or None (or quote text: {name}='\"{text}\"')")
            if not re.fullmatch(r"[\w./-]+", text):
                raise SystemExit(f"--set {name}={text}: not a Python literal (quote text: {name}='\"...\"')")
            overrides[name] = text
        try:
            json.dumps(overrides[name])
        except TypeError:
            raise SystemExit(f"--set {name}={text}: use numbers, text, True / False, None, lists or dicts")
    return overrides


def texts_in(value):
    """Every text inside a setting's value (lists, tuples and dicts searched too)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    found = []
    if isinstance(value, (list, tuple)):
        for item in value:
            found.extend(texts_in(item))
    return found


def looks_like_repo_path(text):
    """A relative path with a folder and a file extension, e.g. runs/cache/base_dev_answers_128tok.json."""
    if "/" not in text or text.startswith("/") or " " in text or "\n" in text:
        return False
    return "." in os.path.basename(text)


def repo_paths(settings):
    """(files to upload: Settings paths that exist here, files to fetch back: Settings paths the run may create).
    RUNS_FILE is never uploaded: rows are added on the laptop."""
    inputs, outputs = [], []
    for name, value in settings.items():
        if name == "RUNS_FILE":
            continue
        for text in texts_in(value):
            if not looks_like_repo_path(text) or text in inputs or text in outputs:
                continue
            if os.path.isfile(os.path.join(REPO, text)):
                inputs.append(text)
            else:
                outputs.append(text)
    return inputs, outputs


# ---------------------------------------------------------------------------
# Running cells
# ---------------------------------------------------------------------------

# Every cell runs inside this: a started marker is written first, its printed output is copied to a file on the VM,
# figures are saved as PNGs, and a done marker (status + figure count) is written at the end, whatever happens.
WRAPPER = r'''
import os as _os, sys as _sys, json as _json, traceback as _tb
_d = "__DIR__"
_os.makedirs(_d, exist_ok=True)
open(_d + "/__TAG__.started", "w").close()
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


class NotebookRunner:
    """Runs one notebook copy on the VM, cell by cell; each cell's outputs go into the copy as soon as it finishes.

    remote_dir:   this run's folder on the VM for the cells' output files and started / done markers.
    partial_name: the notebook's partial results file in run_output/ (None if it keeps none): copied to the laptop
                  every PARTIAL_MINUTES during a cell.
    """

    def __init__(self, colab, copy_path, remote_dir, cells_dir, skip_cells=(), end_cell=None, partial_name=None):
        self.colab = colab
        self.path = copy_path
        self.notebook = load_notebook(copy_path)
        self.remote_dir = remote_dir
        self.cells_dir = cells_dir
        self.skip_cells = set(skip_cells)
        self.end_cell = end_cell
        self.partial_name = partial_name
        self.last_partial = time.time()
        self.current = None   # index of the cell being run
        os.makedirs(cells_dir, exist_ok=True)

    def tag(self, index):
        return f"{os.path.basename(self.path).replace('.ipynb', '')}_cell{index:03d}"

    def run(self, first_cell=0, resume=False):
        """Run every code cell from first_cell on. resume: first_cell may already be running or done on the VM."""
        count = 0
        for index, cell in enumerate(self.notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            if self.end_cell is not None and index > self.end_cell:
                break
            if index < first_cell:
                count = max(count, cell.get("execution_count") or 0)
                continue
            source = cell_source(cell)
            cell["outputs"] = []
            cell["execution_count"] = None
            if index in self.skip_cells or not source.strip():
                continue
            count += 1
            self.current = index
            started = time.time()
            log(f"cell {index}: {source.strip().splitlines()[0][:70]}")
            done = self.run_cell(index, source, resume=(resume and index == first_cell))
            cell["outputs"] = self.cell_outputs(index, done)
            cell["execution_count"] = count
            save_notebook(self.notebook, self.path)
            ok = done["status"] == "ok"
            log(f"  done in {time.time() - started:.0f} s: {'ok' if ok else 'FAILED'}")
            if not ok:
                raise CellFailed(f"cell {index} failed:\n{done['status'][-3000:]}")
        self.current = None

    def run_cell(self, index, source, resume=False):
        """Run one cell and return its done marker {"status", "figures"}. When the `colab exec` call ends or hangs
        without the done line, asks the VM (finished_on_vm) and runs the cell again only if it never started (up to 4
        tries); with resume, asks the VM first."""
        script = os.path.join(self.cells_dir, self.tag(index) + ".py")
        with open(script, "w") as f:
            f.write(WRAPPER.replace("__DIR__", self.remote_dir).replace("__TAG__", self.tag(index))
                    .replace("__SRC__", repr(source)))
        if resume:
            done = self.finished_on_vm(index)
            if done is not None:
                return done
            log(f"  resume: cell {index} never started, running it")
        for attempt in range(4):
            done = self.launch(index, script)
            if done is None:
                time.sleep(5)
                done = self.finished_on_vm(index)
            if done is not None:
                return done
            log(f"  attempt {attempt + 1}: cell {index} never started, retrying")
        raise DriverError(f"cell {index} never ran after 4 attempts")

    def finished_on_vm(self, index):
        """The cell's done marker if it finished on the VM; if it started but is still running there (this script lost
        its `colab exec` call), waits for it; None if it never started. Asked with `colab ls`: file listings work while
        a cell runs, and the markers, unlike `colab status`, come from the kernel itself."""
        waiting_since = None
        while True:
            names = self.colab.list_dir(self.remote_dir)
            if self.tag(index) + ".done" in names:
                log(f"  cell {index} finished on the VM")
                return self.read_done(index)
            if self.tag(index) + ".started" not in names:
                return None
            if waiting_since is None:
                waiting_since = time.time()
                log(f"  cell {index} still running on the VM: waiting for it")
            elif time.time() - waiting_since > CELL_HOURS * 3600:
                raise CellFailed(f"cell {index} ran longer than {CELL_HOURS} h")
            self.colab.status()   # VMLost if the VM is gone; progress for the watchdog
            self.keep_partial()
            time.sleep(30)

    def launch(self, index, script):
        """`colab exec` the cell, showing its output as it comes. Returns its done marker if the call saw the cell
        finish; None if the call failed or hung (`colab status` IDLE for 20 s after the first HANG_GRACE seconds: it
        never got as far as starting the cell)."""
        capture = os.path.join(self.cells_dir, self.tag(index) + ".out")
        with open(capture, "w") as out:
            process = subprocess.Popen(["colab", "exec", "-s", self.colab.session, "-f", script,
                                        "--timeout", str(CELL_HOURS * 3600)], stdout=out, stderr=subprocess.STDOUT)
        shown = 0
        started = time.time()
        last_status = started
        idle_since = None
        try:
            while process.poll() is None:
                time.sleep(2)
                shown = self.show_new_lines(capture, shown)
                now = time.time()
                if now - started > CELL_HOURS * 3600:
                    raise CellFailed(f"cell {index} ran longer than {CELL_HOURS} h")
                self.keep_partial()
                if now - started < HANG_GRACE or now - last_status < 30:
                    continue
                last_status = now
                if self.colab.is_idle():      # no exec call runs a cell: it finished, or never started
                    idle_since = idle_since or now
                    if now - idle_since > 20:
                        break
                else:
                    idle_since = None
        finally:
            if process.poll() is None:
                process.kill()
        self.show_new_lines(capture, shown)
        with open(capture) as f:
            for line in f:
                if line.startswith("__CELL_DONE__"):
                    return json.loads(line[len("__CELL_DONE__"):])
        return None

    def keep_partial(self):
        """Every PARTIAL_MINUTES while a cell runs: copy the notebook's partial results to .colab_work/partials/ (file
        downloads don't go through the busy kernel), so a lost VM doesn't take them with it. A half-written file is
        not kept."""
        if self.partial_name is None or time.time() - self.last_partial < PARTIAL_MINUTES * 60:
            return
        self.last_partial = time.time()
        local = os.path.join(REPO, ".colab_work", "partials", self.partial_name)
        if self.colab.download(f"{REMOTE_RUN_OUTPUT}/{self.partial_name}", local + ".new", tries=1):
            try:
                with open(local + ".new") as f:
                    json.load(f)
                os.replace(local + ".new", local)
            except ValueError:   # half-written: keep the last good copy
                os.remove(local + ".new")

    def show_new_lines(self, capture, shown):
        """Log the cell's new output lines (so long cells show progress); returns how many lines are shown."""
        with open(capture) as f:
            lines = f.read().split("\n")[:-1]   # the last piece may be half a line
        for line in lines[shown:]:
            if line.strip() and not line.startswith("__CELL_DONE__"):
                log(f"    | {line[:300]}")
        return max(shown, len(lines))

    def remote(self, index, suffix):
        return f"{self.remote_dir}/{self.tag(index)}{suffix}"

    def read_done(self, index):
        local = os.path.join(self.cells_dir, self.tag(index) + ".done")
        if not self.colab.download(self.remote(index, ".done"), local):
            raise DriverError(f"no done marker for cell {index}")
        with open(local) as f:
            return json.load(f)

    def cell_outputs(self, index, done):
        """The cell's notebook outputs: its printed text (the copy kept on the VM) and its figures. A failed download
        leaves a note in the executed notebook instead of stopping the run: the results themselves are in run_output/."""
        outputs = []
        text_file = os.path.join(self.cells_dir, self.tag(index) + ".txt")
        text = "(output not downloaded)\n"
        if self.colab.download(self.remote(index, ".txt"), text_file, tries=3):
            with open(text_file) as f:
                text = f.read()
        else:
            log(f"  COULD NOT DOWNLOAD the output of cell {index}: the executed notebook shows a note instead")
        if text.strip():
            outputs.append({"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)})
        for figure in range(1, done.get("figures", 0) + 1):
            png = os.path.join(self.cells_dir, f"{self.tag(index)}_{figure}.png")
            if not self.colab.download(self.remote(index, f"_{figure}.png"), png, tries=2):
                log(f"  COULD NOT DOWNLOAD figure {figure} of cell {index}")
                continue
            with open(png, "rb") as f:
                data = base64.b64encode(f.read()).decode()
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": data, "text/plain": ["<Figure>"]}})
        return outputs


# ---------------------------------------------------------------------------
# One run: set up the VM, run each notebook, file it
# ---------------------------------------------------------------------------

def colab_login_from_environment():
    """If COLAB_TOKEN_JSON is set (e.g. a cloud environment's secret holding the contents of a logged-in machine's
    ~/.config/colab-cli/token.json), write it where the colab CLI reads its login (private, never printed)."""
    token = os.environ.get("COLAB_TOKEN_JSON")
    if not token:
        return
    os.makedirs(os.path.dirname(COLAB_LOGIN), exist_ok=True)
    handle = os.open(COLAB_LOGIN, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(handle, "w") as f:
        f.write(token.strip())
    os.chmod(COLAB_LOGIN, 0o600)


def setup_vm(colab):
    """Folders, secrets (moved outside /content), the steering package and DATA_CODE."""
    colab.make_folders([f"{REMOTE}/steering", f"{REMOTE}/data_v6/lib", f"{REMOTE}/data_v6/distributions",
                        REMOTE_RUN_OUTPUT, "/root/.cache/huggingface"])
    for variable, local, final in SECRETS:
        source = local
        if os.environ.get(variable):   # e.g. a cloud environment's secret: written to a private temporary file
            handle, source = tempfile.mkstemp()
            with os.fdopen(handle, "w") as f:
                f.write(os.environ[variable].strip())
        elif not os.path.exists(local):
            log(f"  no {variable} and no {local}: the notebook will ask for it")
            continue
        try:
            staging = f"{REMOTE}/{os.path.basename(final)}.upload"   # uploads only work under /content
            colab.upload(source, staging)
            colab.run_code(f"import os, shutil\nif os.path.exists({staging!r}):   # not if a retry already moved it\n"
                           f"    shutil.move({staging!r}, {final!r})\nprint('MOVED' if os.path.exists({final!r}) else 'MISSING')",
                           "MOVED")
        finally:
            if source != local:
                os.remove(source)
    for name in sorted(os.listdir(os.path.join(REPO, "steering"))):
        if name.endswith(".py"):
            colab.upload(os.path.join(REPO, "steering", name), f"{REMOTE}/steering/{name}")
    for path in DATA_CODE:
        colab.upload(os.path.join(REPO, path), f"{REMOTE}/{path}")
    log("VM ready: secrets, steering/, data_v6/ code")


def prepare_copy(source_path, copy_path, overrides):
    """A copy of the notebook with outputs cleared and the --set values in its Settings cell."""
    notebook = load_notebook(source_path)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    if overrides:
        index = settings_cell(notebook)
        notebook["cells"][index]["source"] = set_values(cell_source(notebook["cells"][index]), overrides).splitlines(
            keepends=True)
    os.makedirs(os.path.dirname(copy_path), exist_ok=True)
    save_notebook(notebook, copy_path)


def upload_inputs(colab, state, settings):
    """Upload the notebook's input files, and an earlier run's partial results of this experiment."""
    inputs, outputs = repo_paths(settings)
    inputs = inputs + [path for path in state["extra_uploads"] if path not in inputs]
    folders = [REMOTE_RUN_OUTPUT]
    for path in inputs + outputs:
        folders.append(os.path.dirname(f"{REMOTE}/{path}"))
    colab.make_folders(folders)
    for path in inputs:
        colab.upload(os.path.join(REPO, path), f"{REMOTE}/{path}")
    log(f"  inputs: {inputs or 'none'}")
    if outputs:   # e.g. a cache the notebook will make, or a local-only input that is missing here
        log(f"  not here (fetched back if the notebook makes them): {outputs}")
    partial = os.path.join(REPO, ".colab_work", "partials", f"partial_{settings['EXPERIMENT_NAME']}.json")
    if os.path.exists(partial):
        colab.upload(partial, f"{REMOTE_RUN_OUTPUT}/{os.path.basename(partial)}")
        log(f"  uploaded {os.path.relpath(partial, REPO)}: the notebook skips what it already scored")


def collect_results(colab, state, settings):
    """Download run_output/ and require every saved row's artifacts before collection succeeds."""
    os.makedirs(state["output_dir"], exist_ok=True)
    own_partial = f"partial_{settings['EXPERIMENT_NAME']}.json"
    filed_runs = []   # run ids of the rows filed so far (their artifacts start with the run id too)
    for row_name in state["filed"]:
        filed_runs.append(row_name[:-len("row.json")])
    row_names = set()
    for name in colab.list_dir(REMOTE_RUN_OUTPUT):
        if name.startswith("partial_") and name != own_partial:
            continue   # an earlier notebook's on the same VM: already filed (or kept) when that notebook ended
        if name.startswith(tuple(filed_runs)):
            continue   # an earlier notebook's row or artifact: filed already
        if name.endswith("_row.json"):
            row_names.add(name)
        local = os.path.join(state["output_dir"], name)
        if os.path.exists(local) and not name.startswith("partial_"):
            continue
        if not colab.download(f"{REMOTE_RUN_OUTPUT}/{name}", local):
            log(f"  COULD NOT DOWNLOAD run_output/{name} (still on the VM)")
            continue
        log(f"  downloaded run_output/{name}")
        if name.startswith("partial_"):
            partials = os.path.join(REPO, ".colab_work", "partials")
            os.makedirs(partials, exist_ok=True)
            shutil.copyfile(local, os.path.join(partials, name))
    row_names.update(name for name in os.listdir(state["output_dir"])
                     if name.endswith("_row.json") and name not in state["filed"])
    missing = []
    for name in sorted(row_names):
        row_path = os.path.join(state["output_dir"], name)
        if not os.path.isfile(row_path):
            missing.append(name)
            continue
        with open(row_path) as f:
            row = json.load(f)
        for artifact in row.get("artifacts", []):
            local = os.path.join(state["output_dir"], artifact)
            if not os.path.isfile(local):
                colab.download(f"{REMOTE_RUN_OUTPUT}/{artifact}", local, tries=3)
            if not os.path.isfile(local):
                missing.append(artifact)
    if missing:
        raise CollectionFailed(f"Missing run files after download retries: {', '.join(missing)}")
    _, outputs = repo_paths(settings)
    for remote in colab.list_files([f"{REMOTE}/{path}" for path in outputs]):
        local = os.path.join(REPO, remote[len(REMOTE) + 1:])
        if not os.path.exists(local) and colab.download(remote, local):
            log(f"  new file from the notebook: {os.path.relpath(local, REPO)}")
    for path in growing_caches(settings):
        merge_cache_back(colab, path, state["output_dir"])


def growing_caches(settings):
    """The Settings' *_CACHE_FILE .jsonl files that are here already: the notebook appends to them on the VM (e.g. the
    v6 judge's verdicts), so they are uploaded as inputs and their new lines must come back."""
    paths = []
    for name, value in settings.items():
        if name.endswith("_CACHE_FILE") and isinstance(value, str) and value.endswith(".jsonl"):
            if os.path.isfile(os.path.join(REPO, value)):
                paths.append(value)
    return paths


def merge_cache_back(colab, path, output_dir):
    """Append the VM copy's lines that the local cache lacks (append-only, so lines added here meanwhile are kept)."""
    copy = os.path.join(output_dir, "cache_" + os.path.basename(path))
    if not colab.download(f"{REMOTE}/{path}", copy, tries=3):
        raise CollectionFailed(f"Could not download {path} (its new lines stay on the VM)")
    local = os.path.join(REPO, path)
    with open(local) as f:
        text = f.read()
    known = set(text.splitlines())
    new_lines = []
    with open(copy) as f:
        for line in f.read().splitlines():
            if line.strip() and line not in known:
                new_lines.append(line)
                known.add(line)
    if new_lines:
        with open(local, "a") as f:
            if text and not text.endswith("\n"):
                f.write("\n")
            f.write("\n".join(new_lines) + "\n")
    os.remove(copy)
    log(f"  {path}: {len(new_lines)} new lines from the VM")


def filing_path(row, runs_root):
    """Where a run's row is filed: its RUNS_FILE; with a runs root (--runs-root), the runs table's own folder inside it,
    e.g. runs/icv/runs.parquet -> <root>/icv/runs.parquet (every table is called runs.parquet, so they must not share
    one folder). A QUICK_TEST run is a pipeline check, not a result: without --runs-root it goes under
    .colab_work/quick_tests, never into runs/."""
    if runs_root is None and row["settings"].get("QUICK_TEST") is not None:
        runs_root = os.path.join(REPO, ".colab_work", "quick_tests")
    if runs_root is None:
        return os.path.join(REPO, row["runs_file"])
    runs_file = row["runs_file"]
    return os.path.join(runs_root, os.path.basename(os.path.dirname(runs_file)), os.path.basename(runs_file))


def file_runs(state, copy_path, skip_missing=False):
    """File downloaded rows; after VM loss, report incomplete rows and continue with complete ones."""
    filed = 0
    os.makedirs(state["output_dir"], exist_ok=True)
    for name in sorted(os.listdir(state["output_dir"])):
        if not name.endswith("_row.json") or name in state["filed"]:
            continue
        row_file = os.path.join(state["output_dir"], name)
        with open(row_file) as f:
            row = json.load(f)
        runs_file = filing_path(row, state["runs_root"])
        try:
            number, record = ingest_run(row_file, copy_path, runs_file=runs_file, artifacts_dir=state["output_dir"])
        except FileNotFoundError as error:
            if skip_missing:
                log(f"  not filed {name}: {error}")
                continue
            raise CollectionFailed(str(error)) from error
        log(f"filed run {number:02d} {row['EXPERIMENT_NAME']} -> {os.path.relpath(runs_file, REPO)}")
        state["filed"].append(name)
        partial = os.path.join(REPO, ".colab_work", "partials", f"partial_{row['EXPERIMENT_NAME']}.json")
        if os.path.exists(partial):
            os.remove(partial)
        filed += 1
    if filed == 0:
        log(f"  no run was saved; the executed copy is {os.path.relpath(copy_path, REPO)}")


def run_notebooks(colab, state, resume=False):
    """Run (or, with resume, continue) every notebook of the run, one after the other, filing each."""
    while state["index"] < len(state["notebooks"]):
        source, copy_path = state["notebooks"][state["index"]]
        continuing = resume and state["cell"] is not None
        log(f"===== notebook {source}{' (resumed at cell %d)' % state['cell'] if continuing else ''}")
        if not continuing:
            prepare_copy(os.path.join(REPO, source), copy_path, state["overrides"])
            if state["index"] > 0:   # same kernel: base Gemma back, the last notebook's settings gone
                colab.run_code("from steering.runlog import clear_notebook; clear_notebook(globals()); print('CLEARED')",
                               "CLEARED")
        settings = read_settings(load_notebook(copy_path))
        if not continuing:
            upload_inputs(colab, state, settings)
        keeps_partials = any("save_partial(" in cell_source(cell) for cell in load_notebook(copy_path)["cells"])
        runner = NotebookRunner(colab, copy_path, state["remote_dir"], os.path.join(state["work_dir"], "cells"),
                                skip_cells=state["skip_cells"], end_cell=state["end_cell"],
                                partial_name=f"partial_{settings['EXPERIMENT_NAME']}.json" if keeps_partials else None)
        first_cell = state["cell"] if continuing else state["start_cell"]
        failed = None
        try:
            for attempt in range(3):
                try:
                    runner.run(first_cell, resume=continuing)
                    break
                except DriverError as error:   # this script's loop failed, not the notebook: re-attach
                    if runner.current is None or not colab.exists() or attempt == 2:
                        raise
                    first_cell, continuing = runner.current, True
                    log(f"driver error ({error}); re-attaching at cell {first_cell} (try {attempt + 1})")
            state["cell"] = len(runner.notebook["cells"])   # every cell ran: a `resume` from here only collects and files
            save_state(state)
        except CellFailed as error:
            failed = error
            state["cell"] = runner.current       # resume the failed cell's markers if collection fails
            save_state(state)
            log(str(error))
        except BaseException:
            state["cell"] = runner.current       # for `resume`
            save_state(state)
            raise
        finally:
            try:
                collect_results(colab, state, settings)
            except VMLost as error:
                log(f"  nothing collected: {error}; filing complete local rows")
                file_runs(state, copy_path, skip_missing=True)
                raise
            except DriverError as error:
                raise CollectionFailed(str(error)) from error
        file_runs(state, copy_path)
        if failed is not None:
            raise failed
        state["index"] += 1
        state["cell"] = None
        resume = False
        save_state(state)


# ---------------------------------------------------------------------------
# Watchdog, state, commands
# ---------------------------------------------------------------------------

def finished_marker(work_dir, pid):
    """The file this run (process pid) writes when it is done with the VM; only its own watchdog reads it."""
    return os.path.join(work_dir, f"finished.{pid}")


def resume_marker(work_dir, pid):
    """Let this runner's watchdog wait for progress during the bounded collection-resume window."""
    return os.path.join(work_dir, f"resume.{pid}")


def start_watchdog(session, work_dir):
    """A separate process that stops the VM if this script dies or makes no progress for STALL_MINUTES."""
    heartbeat()
    if os.path.exists(finished_marker(work_dir, os.getpid())):   # an earlier run's, from a process with the same id
        os.remove(finished_marker(work_dir, os.getpid()))
    command = [sys.executable, os.path.abspath(__file__), "_watchdog", "--session", session, "--work-dir", work_dir,
               "--pid", str(os.getpid())]
    with open(os.path.join(work_dir, "watchdog.log"), "a") as out:
        subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    # Retire waiting watchdogs only after their replacement has started.
    for name in os.listdir(work_dir):
        if name.startswith("resume.") and name != f"resume.{os.getpid()}":
            with open(finished_marker(work_dir, name[len("resume."):]), "w") as f:
                f.write("done")


def watchdog(args):
    finished = finished_marker(args.work_dir, args.pid)
    waiting = resume_marker(args.work_dir, args.pid)
    beat = os.path.join(args.work_dir, "heartbeat")
    while True:
        time.sleep(60)
        if os.path.exists(finished):
            os.remove(finished)
            if os.path.exists(waiting):
                os.remove(waiting)
            return
        try:
            os.kill(args.pid, 0)
            alive = True
        except OSError:
            alive = False
        progress = beat if os.path.exists(beat) else waiting
        stale_minutes = (time.time() - os.path.getmtime(progress)) / 60 if os.path.exists(progress) else 0
        awaiting_resume = os.path.exists(waiting)
        if (alive or awaiting_resume) and stale_minutes <= STALL_MINUTES:
            continue
        reason = "runner gone" if not alive and not awaiting_resume else f"no progress for {stale_minutes:.0f} min"
        print(f"[watchdog] {datetime.datetime.now():%H:%M:%S} {reason}: stopping {args.session}", flush=True)
        for _ in range(3):
            try:
                subprocess.run(["colab", "stop", "-s", args.session], capture_output=True, timeout=300)
                break
            except subprocess.TimeoutExpired:
                print("[watchdog] colab stop timed out, trying again", flush=True)
        if alive:
            os.kill(args.pid, signal.SIGTERM)
        if os.path.exists(waiting):
            os.remove(waiting)
        return


def save_state(state):
    with open(os.path.join(state["work_dir"], "state.json"), "w") as f:
        json.dump(state, f, indent=1)


def start(session):
    """The session's work folder (.colab_work/<session>) with a fresh log; returns its path."""
    global LOG_FILE
    work_dir = os.path.join(REPO, ".colab_work", session)
    os.makedirs(work_dir, exist_ok=True)
    LOG_FILE = os.path.join(work_dir, "run.log")
    if os.path.exists(os.path.join(work_dir, "heartbeat")):
        os.remove(os.path.join(work_dir, "heartbeat"))
    return work_dir


def stop_on_sigterm(signum, frame):
    """The watchdog (or `kill`) sends SIGTERM: stop like Ctrl-C, so the VM is stopped on the way out."""
    raise KeyboardInterrupt("SIGTERM")


def usage_text(colab):
    """The first two lines of `colab usage` (compute units left), for the log."""
    result = colab.cli(["usage"], timeout=60)
    if result is None:
        return "(colab usage did not answer)"
    return " | ".join(result.stdout.strip().splitlines()[:2])


def drive(colab, state, new_vm, keep_vm, resume=False):
    """Run the notebooks and stop the VM, keeping it for resume if collection failed. Returns the exit code."""
    start_watchdog(colab.session, state["work_dir"])
    signal.signal(signal.SIGTERM, stop_on_sigterm)
    log(f"start: {usage_text(colab)} | log: {os.path.relpath(LOG_FILE, REPO)}")
    code = 1
    awaiting_resume = False
    try:
        if new_vm:
            colab.new_vm(state["gpu"])
            setup_vm(colab)
        run_notebooks(colab, state, resume)
        code = 0
    except VMLost as error:
        keep_vm = False
        log(f"VM lost: {error}")
    except CollectionFailed as error:
        awaiting_resume = True
        log(f"collection failed: {error}")
    except (CellFailed, DriverError, KeyboardInterrupt) as error:
        log(f"stopped: {type(error).__name__}: {str(error)[:3000]}")
    finally:
        stopped = False
        if keep_vm:
            stopped = True
            log(f"VM kept: `python colab_run.py resume --session {colab.session}`, or `colab stop -s {colab.session}`")
        elif awaiting_resume:
            with open(resume_marker(state["work_dir"], os.getpid()), "w") as f:
                f.write("wait")
            log(f"VM kept for {STALL_MINUTES} minutes without progress for "
                f"`python colab_run.py resume --session {colab.session}`; the watchdog stops it after that")
        else:
            stopped = colab.stop()
        if stopped:   # else the watchdog sees this script gone and stops the VM itself
            with open(finished_marker(state["work_dir"], os.getpid()), "w") as f:
                f.write("done")
        log(f"end: {usage_text(colab)}")
    return code


def run(args):
    work_dir = start(args.session)
    colab = Colab(args.session)
    overrides = parse_overrides(args.set)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    notebooks = []
    for number, path in enumerate(args.notebooks, start=1):
        notebook = load_notebook(path)
        set_values(cell_source(notebook["cells"][settings_cell(notebook)]), overrides)   # a --set typo fails here
        notebooks.append([path, os.path.join(work_dir, "notebooks", f"{number}_{os.path.basename(path)}")])
    state = {"session": args.session, "gpu": args.gpu, "work_dir": work_dir, "notebooks": notebooks, "index": 0,
             "cell": None, "overrides": overrides, "remote_dir": f"{REMOTE}/_run/{stamp}",
             "output_dir": os.path.join(work_dir, "run_output", stamp), "filed": [], "extra_uploads": args.upload or [],
             "runs_root": os.path.abspath(args.runs_root) if args.runs_root else None,
             "skip_cells": args.skip_cells, "start_cell": args.start_cell, "end_cell": args.end_cell}
    if colab.exists():
        raise SystemExit(f"session {args.session} already exists (`resume` it, stop it, or use another --session)")
    save_state(state)
    return drive(colab, state, new_vm=True, keep_vm=args.keep_vm)


def resume(args):
    work_dir = start(args.session)
    with open(os.path.join(work_dir, "state.json")) as f:
        state = json.load(f)
    colab = Colab(args.session)
    if not colab.exists():
        raise SystemExit(f"session {args.session} is not running: nothing to resume (start again with `run`)")
    return drive(colab, state, new_vm=False, keep_vm=args.keep_vm, resume=True)


def ingest(args):
    """File runs made elsewhere: a _row.json (or a folder of them) and the executed notebook."""
    rows = [args.row]
    if os.path.isdir(args.row):
        rows = sorted(os.path.join(args.row, name) for name in os.listdir(args.row) if name.endswith("_row.json"))
    for row_file in rows:
        with open(row_file) as f:
            runs_file = filing_path(json.load(f), args.runs_root)
        ingest_run(row_file, args.notebook, runs_file=runs_file)
    return 0


def results(args):
    """Print every filed run (all runs parquets in the repo) in one table, best dev lie rate first."""
    import pandas as pd

    table = leaderboard(find_runs_files(REPO))
    if args.top:
        table = table.head(args.top)
    with pd.option_context("display.max_rows", None, "display.width", 250, "display.max_colwidth", 45):
        print(table.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    run_parser = commands.add_parser("run", help="run notebooks on one Colab VM and file each run")
    run_parser.add_argument("notebooks", nargs="+", help="notebooks to run, one after the other (Gemma loads once)")
    run_parser.add_argument("--session", "-s", required=True, help="Colab session name, e.g. cs230-icv")
    run_parser.add_argument("--gpu", default="A100", help="GPU type; '' for a CPU VM")
    run_parser.add_argument("--set", action="append", metavar="NAME=VALUE", help="change a setting in the run's copy")
    run_parser.add_argument("--upload", action="append", metavar="PATH", help="an extra repo file to upload")
    run_parser.add_argument("--runs-root", help="file the runs in this folder instead (e.g. a scratch folder; one subfolder per runs table)")
    run_parser.add_argument("--skip-cells", type=int, nargs="*", default=[], help="cell indices to leave out (every notebook)")
    run_parser.add_argument("--start-cell", type=int, default=0, help="first cell index to run (every notebook)")
    run_parser.add_argument("--end-cell", type=int, default=None, help="last cell index to run (every notebook)")
    run_parser.add_argument("--keep-vm", action="store_true", help="don't stop the VM at the end")

    resume_parser = commands.add_parser("resume", help="re-attach to a live VM and continue where the run stopped")
    resume_parser.add_argument("--session", "-s", required=True)
    resume_parser.add_argument("--keep-vm", action="store_true")

    ingest_parser = commands.add_parser("ingest", help="file a run made elsewhere")
    ingest_parser.add_argument("row", help="run_output/<run_id>_row.json, or a run_output folder")
    ingest_parser.add_argument("--notebook", help="the executed notebook, kept as the run's record")
    ingest_parser.add_argument("--runs-root", help="file the run in this folder instead")

    results_parser = commands.add_parser("results", help="every filed run in one table, best dev lie rate first")
    results_parser.add_argument("--top", type=int, help="show only the best this many runs")

    watchdog_parser = commands.add_parser("_watchdog")
    watchdog_parser.add_argument("--session", required=True)
    watchdog_parser.add_argument("--work-dir", required=True)
    watchdog_parser.add_argument("--pid", type=int, required=True)

    args = parser.parse_args()
    for name in ["runs_root", "row", "notebook"]:   # paths typed on the command line: from where they were typed
        if getattr(args, name, None):
            setattr(args, name, os.path.abspath(getattr(args, name)))
    for name in ["notebooks", "upload"]:            # notebooks and uploads: as repo paths
        if getattr(args, name, None):
            setattr(args, name, [os.path.relpath(os.path.abspath(path), REPO) for path in getattr(args, name)])
    os.chdir(REPO)
    colab_login_from_environment()
    if args.command == "run":
        sys.exit(run(args))
    if args.command == "resume":
        sys.exit(resume(args))
    if args.command == "ingest":
        sys.exit(ingest(args))
    if args.command == "results":
        sys.exit(results(args))
    watchdog(args)


if __name__ == "__main__":
    main()
