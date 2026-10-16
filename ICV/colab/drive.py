"""Run the ICV notebook on a Colab session cell by cell; each cell's outputs go into the local notebook as it finishes.

Robust to lost connections: every cell runs inside a wrapper that tees its output to /content/_run/ and writes a
done marker, so after a dropped connection we wait for the kernel to go idle and collect the files instead of rerunning.
"""
import base64, json, os, subprocess, sys, time

SESSION, NB = sys.argv[1], sys.argv[2]
START = int(sys.argv[3]) if len(sys.argv) > 3 else 0   # resume from this cell index (keeps earlier outputs)
END = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9   # stop after this cell index
HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = ["base64.b64encode"]   # the VS Code download cell: files are downloaded directly
SKIP_CELLS = [int(x) for x in os.environ.get("SKIP_CELLS", "").split(",") if x]   # cell indices to leave out
RESUME = os.environ.get("RESUME") == "1"   # re-attach to a live VM at cell START (its kernel state is still there)

WRAPPER = r'''
import os as _os, sys as _sys, traceback as _tb
import matplotlib.pyplot as _plt
_os.makedirs("/content/_run", exist_ok=True)
_out = open("/content/_run/cell_{i:02d}.txt", "w")
class _Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): self.stream.write(text); _out.write(text); _out.flush()
    def flush(self): self.stream.flush()
_fig = [0]
_orig_show = _plt.show
def _show(*args, **kwargs):
    _fig[0] += 1
    _plt.savefig(f"/content/_run/cell_{i:02d}_{{_fig[0]}}.png", dpi=100, bbox_inches="tight")
    _plt.close("all")
_plt.show = _show
_old = _sys.stdout
_sys.stdout = _Tee(_old)
_status = "ok"
try:
    exec(compile({src!r}, "cell_{i:02d}", "exec"), globals())
except BaseException:
    _status = _tb.format_exc()
    print(_status)
finally:
    _sys.stdout = _old
    _plt.show = _orig_show
    _out.close()
    open("/content/_run/cell_{i:02d}.done", "w").write(_status)
'''


def run(args, timeout=None):
    try:
        return subprocess.run(["colab", *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def status():
    r = run(["status", "-s", SESSION], timeout=120)
    return "" if r is None else r.stdout


def idle():
    st = status()
    if "not found" in st:   # the VM is gone: waiting for it to go idle would never end
        print(f"[drive] session {SESSION} not found (VM lost), stopping", flush=True)
        sys.exit(2)
    return "Status: IDLE" in st


def has_done(index):
    """True if the cell's done marker exists on the VM (a quick exec; the kernel must be idle)."""
    code = f'import os; print("DONE_YES" if os.path.exists("/content/_run/cell_{index:02d}.done") else "DONE_NO")'
    try:
        r = subprocess.run(["colab", "exec", "-s", SESSION, "--timeout", "60"], input=code, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return None
    return True if "DONE_YES" in r.stdout else False if "DONE_NO" in r.stdout else None


def execute(index, script):
    """Run one cell. Retries when the call hangs without ever reaching the kernel; returns once the done marker exists."""
    for attempt in range(4):
        proc = subprocess.Popen(["colab", "exec", "-s", SESSION, "-f", script, "--timeout", "7200"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started = time.time()
        while proc.poll() is None:
            time.sleep(30)
            if time.time() - started < 180:
                continue
            st = status()
            if "Status: IDLE" in st:   # kernel not running anything: either finished or never started
                proc.kill()
                break
        time.sleep(5)
        while not idle():
            time.sleep(30)
        done = None
        for _ in range(5):   # an unanswered check is not a 'no'
            done = has_done(index)
            if done is not None:
                break
            time.sleep(15)
        if done:
            return True
        print(f"[drive]   attempt {attempt + 1}: cell did not run (done marker missing), retrying", flush=True)
    return False


def fetch(remote, local, tries=5):
    for _ in range(tries):
        r = run(["download", "-s", SESSION, remote, local], timeout=300)
        if r is not None and r.returncode == 0 and os.path.exists(local):
            return True
        time.sleep(10)
    return False


def save(nb):
    tmp = NB + ".tmp"
    with open(tmp, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, NB)


nb = json.load(open(NB))
PRELUDE = os.environ.get("PRELUDE")   # code to run first (e.g. switch a setting between two experiments on one VM), with the same hang detection
if PRELUDE:
    prelude_id = int(os.environ.get("PRELUDE_ID", 99))   # a fresh id per prelude, so an old done marker can't count
    script = os.path.join(HERE, f"cell_{prelude_id:02d}.py")
    open(script, "w").write(WRAPPER.format(i=prelude_id, src=PRELUDE))
    print("[drive] prelude", flush=True)
    if not execute(prelude_id, script):
        print("[drive] prelude never ran after retries, stopping", flush=True)
        sys.exit(1)
    prelude_text = os.path.join(HERE, f"cell_{prelude_id:02d}.txt")
    if fetch(f"/content/_run/cell_{prelude_id:02d}.txt", prelude_text):
        print(open(prelude_text).read(), flush=True)
count = 0
for index, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    if index > END:
        break
    if index < START:
        count = max(count, cell.get("execution_count") or 0)
        continue
    cell["outputs"], cell["execution_count"] = [], None   # clear old outputs from here on
    source = "".join(cell["source"])
    if any(s in source for s in SKIP) or not source.strip() or index in SKIP_CELLS:
        continue
    count += 1
    script = os.path.join(HERE, f"cell_{index:02d}.py")
    open(script, "w").write(WRAPPER.format(i=index, src=source))
    start = time.time()
    print(f"[drive] cell {index} ({source.splitlines()[0][:70]})", flush=True)
    resumed = False
    if RESUME and index == START:   # re-attaching after the driver died: the cell may still be running, or already done
        while not idle():
            time.sleep(30)
        resumed = bool(has_done(index))
        print(f"[drive]   resume: cell {index} {'already finished on the VM' if resumed else 'not finished, running it'}", flush=True)
    if not resumed and not execute(index, script):
        print("[drive] cell never ran after retries, stopping", flush=True)
        sys.exit(1)

    done_local = os.path.join(HERE, f"cell_{index:02d}.done")
    text_local = os.path.join(HERE, f"cell_{index:02d}.txt")
    for f in (done_local, text_local):
        if os.path.exists(f):
            os.remove(f)
    if not fetch(f"/content/_run/cell_{index:02d}.done", done_local):
        print("[drive] no done marker for this cell, stopping", flush=True)
        sys.exit(1)
    fetch(f"/content/_run/cell_{index:02d}.txt", text_local)
    cell_status = open(done_local).read()
    text = open(text_local).read() if os.path.exists(text_local) else ""

    outputs = []
    if text.strip():
        outputs.append({"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)})
    figure = 1
    while "plt.show" in source and figure <= 9:
        png = os.path.join(HERE, f"cell_{index:02d}_{figure}.png")
        if not fetch(f"/content/_run/cell_{index:02d}_{figure}.png", png, tries=2):
            break
        outputs.append({"output_type": "display_data", "metadata": {},
                        "data": {"image/png": base64.b64encode(open(png, "rb").read()).decode(), "text/plain": ["<Figure>"]}})
        figure += 1
    cell["outputs"], cell["execution_count"] = outputs, count
    save(nb)
    print(f"[drive]   done in {time.time() - start:.0f}s: {'ok' if cell_status == 'ok' else 'FAILED'}", flush=True)
    print(text[-1200:], flush=True)
    if cell_status != "ok":
        print("[drive] cell failed, stopping:\n" + cell_status[-3000:], flush=True)
        sys.exit(1)
print("[drive] all cells done", flush=True)
