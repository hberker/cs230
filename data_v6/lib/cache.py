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
    return fingerprint({'files': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(set(map(Path, paths))) if p.is_file()}, 'config': config})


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
