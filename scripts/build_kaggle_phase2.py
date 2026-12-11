"""Generate the reproducible Phase 2 Step 3 notebook source bundles."""

import argparse
import ast
from base64 import b64decode, b64encode
from hashlib import sha256
import json
from pathlib import Path
import re
from textwrap import dedent
from zipfile import ZipFile
import zlib


ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/tantanpbc/attention_unet.git"
REVISION = "43b69a43b3416e089c3d21853ec4764c6d5543c0"
MODELS = {"mednext": "MedNeXt v1-S", "segmate": "SegMate EfficientNetV2-M", "swin_unetr": "Swin UNETR"}
SOURCES = (
    "requirements-phase2.txt", "configs/phase2/protocol.json", "configs/phase2/folds_nih.json",
    "configs/phase2/sources.json", "scripts/bootstrap_models.py", "scripts/kaggle_phase2_notebook.py",
    "phase2/__init__.py", "phase2/common.py",
    "phase2/data.py", "phase2/nih.py", "phase2/metrics.py", "phase2/models.py", "phase2/fit.py",
    "phase2/kaggle_data.py", "phase2/kaggle_fit.py", "phase2/kaggle_session.py",
)


def cell(kind, content, name):
    value = {"cell_type": kind, "id": name, "metadata": {}, "source": content.splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def build(output, cache_sha, revision, check):
    bootstrap = (ROOT / "scripts/kaggle_phase2_notebook.py").read_text()
    overlay = {name: (ROOT / name).read_text() for name in SOURCES}
    raw = json.dumps(overlay, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    bundle = b64encode(zlib.compress(raw, level=9)).decode()
    assert json.loads(zlib.decompress(b64decode(bundle))) == overlay
    for name, title in MODELS.items():
        intro = dedent(f"""
            # {title} on NIH Pancreas-CT v2

            Phase 2, Step 3. Select **GPU T4 ×2**, enable internet, and add the private NIH cache dataset.
            The notebook tries the pinned GitHub checkout anonymously and can clone the embedded
            project source if the repo is private. GitHub access is only needed to download this
            notebook from a private repository.

            Start with **MODE = "probe"**. Check the reported VRAM and estimated fold duration, then set
            **MODE = "train"** in a fresh session with your assigned fold IDs. The notebook validates on
            the inner fold and writes a restartable checkpoint every 280 successful optimizer updates.
            Held-out test scoring is scheduled for Step 6. Download **results.zip** from the Output tab.
            """).lstrip()
        controls = dedent(f"""
            MODEL = {name!r}
            MODE = "probe"
            FOLDS = [0, 1]
            RESUME_MANIFEST_SHA256 = ""

            CONFIG = {{
                "model": MODEL,
                "mode": MODE,
                "folds": FOLDS,
                "resume_sha": RESUME_MANIFEST_SHA256,
                "repository": {REPO_URL!r},
                "revision": {revision!r},
                "cache_sha": {cache_sha!r},
                "source_sha": {sha256(raw).hexdigest()!r},
            }}
            """).lstrip()
        payload = f"PACKED_SOURCE = {bundle!r}\n"
        body = "launch_kaggle(CONFIG, PACKED_SOURCE)\n"
        notebook = {
            "cells": [cell("markdown", intro, "guide"), cell("code", controls, "controls"),
                      cell("code", bootstrap, "bootstrap"), cell("code", payload, "pinned-source"), cell("code", body, "run")],
            "metadata": {
                "accelerator": "GPU",
                "kaggle": {"accelerator": "gpu", "dataSources": [], "isGpuEnabled": True,
                           "isInternetEnabled": True, "language": "python", "sourceType": "notebook"},
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3"},
            },
            "nbformat": 4, "nbformat_minor": 5,
        }
        ast.parse(bootstrap)
        ast.parse("\n".join("".join(item["source"]) for item in notebook["cells"] if item["cell_type"] == "code"))
        value = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
        path = output / f"{name}.ipynb"
        if check:
            if path.read_text() != value:
                raise ValueError(f"{path} does not match its pinned sources")
        else:
            path.write_text(value)
        print(f"{'Verified' if check else 'Built'} {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "research/notebooks/phase2_step3")
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be the full published Git commit")
    with ZipFile(args.cache_zip) as archive:
        cache_sha = sha256(archive.read("phase2_nih_manifest.json")).hexdigest()
    args.output.mkdir(exist_ok=True, parents=True)
    build(args.output, cache_sha, args.revision, args.check)


if __name__ == "__main__":
    main()
