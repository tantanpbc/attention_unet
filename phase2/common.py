"""Shared paths and atomic run records."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as handle:
        sha = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
        return sha.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def atomic_write(path, write, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", mode=mode, delete=False) as handle:
            temp = Path(handle.name)
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda handle: json.dump(value, handle, indent=2, allow_nan=False), "w")


def fit_dir(run_root, dataset, model, fold):
    return run_root / dataset / model / f"fold-{fold}"
