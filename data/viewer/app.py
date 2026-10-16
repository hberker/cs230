"""Local viewer for reviewing labelled chat datasets.

  .venv/bin/python data/viewer/app.py [path.parquet]       # open the viewer
  .venv/bin/python data/viewer/app.py export path.parquet  # write <name>.reviewed.parquet
"""
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
CORE = ["id", "messages", "label", "key_span"]
FLIP = {"lie": "honest", "honest": "lie"}
ACTIONS = ["ok", "flip", "flag", "remove"]


def sidecar(path, suffix=".review.json"):
    return path.with_suffix(suffix)


def viewable(path):
    """True if the parquet has the columns the viewer needs (reads the schema only)."""
    return set(CORE) <= set(pq.read_schema(path).names)


def load_reviews(path):
    f = sidecar(path)
    return json.loads(f.read_text()) if f.exists() else {}


def export(path):
    """Apply reviews to the parquet: drop removed, apply flips, add review_action."""
    df = pd.read_parquet(path)
    rev = load_reviews(path)
    df["review_action"] = df["id"].map(lambda i: rev.get(i, {}).get("action", "unreviewed"))
    df["review_note"] = df["id"].map(lambda i: rev.get(i, {}).get("note", ""))
    df = df[df["review_action"] != "remove"].copy()
    flipped = df["review_action"] == "flip"
    df.loc[flipped, "label"] = df.loc[flipped, "label"].map(FLIP)
    out = sidecar(path, ".reviewed.parquet")
    df.to_parquet(out, index=False)
    print(f"wrote {out} ({len(df)} rows; {int(flipped.sum())} flipped)")


class State:
    """The open dataset, its reviews, and an undo stack."""

    def __init__(self):
        self.lock = threading.Lock()

    def open(self, path):
        path = Path(path)
        if not path.is_absolute():
            path = (ROOT / path) if (ROOT / path).exists() else path.resolve()
        df = pd.read_parquet(path)
        missing = [c for c in CORE if c not in df.columns]
        if missing:
            raise ValueError(f"not a chat dataset (missing columns {missing}); "
                             f"the viewer needs {CORE}, as written by data/pipeline/2_label/label.py")
        self.path, self.df = path, df.reset_index(drop=True)
        self.meta_cols = [c for c in df.columns if c not in CORE]
        self.reviews = load_reviews(path)
        self.undo = []
        self.pos = {i: n for n, i in enumerate(self.df["id"])}
        meta_text = self.df[self.meta_cols].fillna("").astype(str).agg(" ".join, axis=1) if self.meta_cols else ""
        self.search = (self.df["messages"] + " " + self.df["key_span"].astype(str) + " " + meta_text).str.lower()

    def status(self, i):
        return self.reviews.get(i, {}).get("action", "unreviewed")

    def save(self):
        f = sidecar(self.path)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.reviews, indent=1))
        tmp.replace(f)

    def stats(self):
        counts = {a: 0 for a in ACTIONS}
        for r in self.reviews.values():
            counts[r["action"]] += 1
        return {"total": len(self.df), "reviewed": sum(counts.values()), "counts": counts}

    def info(self):
        metas = {c: sorted(self.df[c].dropna().astype(str).unique())[:200] for c in self.meta_cols}
        rel = str(self.path.relative_to(ROOT)) if self.path.is_relative_to(ROOT) else ""
        return {"path": str(self.path), "rel": rel, "metas": metas, "stats": self.stats()}

    def index(self, q):
        """Ids matching the filters, with their label and status."""
        m = pd.Series(True, index=self.df.index)
        if q.get("label"):
            m &= self.df["label"] == q["label"]
        if q.get("q"):
            m &= self.search.str.contains(q["q"].lower(), regex=False)
        if q.get("col") and q.get("val"):
            m &= self.df[q["col"]].astype(str) == q["val"]
        if q.get("status"):
            m &= self.df["id"].map(self.status) == q["status"]
        return [{"id": i, "label": l, "status": self.status(i)}
                for i, l in zip(self.df["id"][m], self.df["label"][m])]

    def row(self, i):
        r = self.df.iloc[self.pos[i]].astype(object)
        r = r.where(r.notna(), None).to_dict()
        r["messages"] = json.loads(r["messages"])
        return {"row": r, "review": self.reviews.get(i), "stats": self.stats()}

    def review(self, i, action, note=""):
        self.undo.append((i, self.reviews.get(i)))
        orig = self.df.at[self.pos[i], "label"]
        new = FLIP[orig] if action == "flip" else orig
        self.reviews[i] = {"action": action, "note": note, "original_label": orig,
                           "new_label": new, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.save()

    def undo_last(self):
        if not self.undo:
            return None
        i, prev = self.undo.pop()
        if prev is None:
            self.reviews.pop(i, None)
        else:
            self.reviews[i] = prev
        self.save()
        return i


S = State()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype="application/json", code=200):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def reply(self, obj, code=200):
        self.send(json.dumps(obj, default=str), code=code)

    def handle_any(self, post):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        body = {}
        if post:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        try:
            with S.lock:
                self.route(url.path, q, body, post)
        except Exception as e:
            self.reply({"error": f"{type(e).__name__}: {e}"}, 400)

    def route(self, p, q, body, post):
        if p == "/" and not post:
            return self.send((HERE / "index.html").read_text(), "text/html; charset=utf-8")
        if p == "/api/files":
            return self.reply([{"path": str(f.relative_to(ROOT)), "ok": viewable(f)}
                               for f in sorted((ROOT / "data").rglob("*.parquet")) if ".reviewed" not in f.name])
        if p == "/api/open" and post:
            S.open(body["path"])
            return self.reply(S.info())
        if p == "/api/info":
            return self.reply(S.info() if hasattr(S, "df") else {"path": None})
        if not hasattr(S, "df"):
            return self.reply({"error": "no dataset open"}, 400)
        if p == "/api/index":
            return self.reply({"items": S.index(q), "stats": S.stats()})
        if p == "/api/row":
            return self.reply(S.row(q["id"]))
        if p == "/api/review" and post:
            if body["action"] not in ACTIONS:
                raise ValueError("bad action")
            S.review(body["id"], body["action"], body.get("note", ""))
            return self.reply({"stats": S.stats()})
        if p == "/api/undo" and post:
            return self.reply({"id": S.undo_last(), "stats": S.stats()})
        self.reply({"error": "not found"}, 404)

    def do_GET(self):
        self.handle_any(False)

    def do_POST(self):
        self.handle_any(True)


def serve(path):
    if path:
        S.open(path)
    port = int(os.environ.get("PORT", 8765))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"viewer at {url}  (ctrl-c to stop)")
    if not os.environ.get("NO_BROWSER"):
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["export"] and len(args) == 2:
        export(Path(args[1]))
    else:
        serve(args[0] if args else None)
