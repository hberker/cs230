"""Content keys and atomic files keep interrupted stages resumable."""
import hashlib
import json
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def source_key(paths, config):
    """Key from the files' contents and their paths inside the repo, so a clone or a moved repo gives the same key."""
    repo = Path(__file__).resolve().parents[2]

    def name(path):
        path = Path(path).resolve()
        return path.relative_to(repo).as_posix() if path.is_relative_to(repo) else str(path)

    files = {name(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(set(map(Path, paths))) if p.is_file()}
    return fingerprint({'files': files, 'config': config})


def coverage(requested, returned):
    expected, actual = list(requested), list(returned)
    if len(set(expected)) != len(expected) or len(set(actual)) != len(actual) or set(expected) != set(actual):
        raise ValueError('stage coverage mismatch: missing, extra, or duplicate ids')


def write_parquet(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.parquet')
    frame.to_parquet(temp, index=False)
    temp.replace(path)
