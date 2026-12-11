"""Export the frozen NIH cache and stage Kaggle inputs without reading volumes twice."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

from .common import ROOT, atomic_write, digest, read_json


DATA_MARKER = "phase2_nih_manifest.json"
DATA_ARCHIVE = "phase2-nih-cache.zip"
BASELINES = ("mednext", "segmate", "swin_unetr")
GIB = 1024**3


def copy_hash(source, destination):
    sha = hashlib.sha256()
    count = 0
    while block := source.read(4 * 1024**2):
        sha.update(block)
        count += len(block)
        destination.write(block)
    return {"sha256": sha.hexdigest(), "bytes": count}


def verify_manifest(manifest):
    frozen = read_json(ROOT / "configs/phase2/folds_nih.json")
    cases = manifest["cases"]
    if (
        manifest["dataset"] != "nih" or manifest["modality"] != "ct"
        or manifest["classes"] != ["background", "pancreas"]
        or manifest["spacing_mm"] != [2.0, 2.0, 2.0]
        or manifest["seed"] != frozen["seed"]
        or manifest["folds"] != frozen["folds"]
        or len(cases) != 80 or len(set(cases)) != 80
        or not all(re.fullmatch(r"PANCREAS_[0-9]{4}", case) for case in cases)
    ):
        raise ValueError("NIH manifest must match the 80-case frozen Phase 2 cache and splits")
    for row in manifest["folds"]:
        parts = [row[key] for key in ("train", "validation", "test")]
        if [len(part) for part in parts] != [56, 8, 16] or set(sum(parts, [])) != set(cases):
            raise ValueError(f"NIH fold {row['fold']} does not partition the 80 cases")
    for name in ("nih.py", "data.py"):
        if manifest["preprocessing_sha256"][name] != digest(ROOT / "phase2" / name):
            raise ValueError(f"NIH cache was created with a different {name}")


def volume_names(manifest):
    return [f"{case}.{kind}.npy" for case in manifest["cases"] for kind in ("image", "mask")]


def export(cache, output):
    manifest_path = cache / "manifest.json"
    manifest = read_json(manifest_path)
    verify_manifest(manifest)
    if output.name != DATA_ARCHIVE or output.exists():
        raise ValueError(f"Choose a new output path named {DATA_ARCHIVE}")
    if shutil.disk_usage(output.parent).free < 3 * GIB:
        raise OSError("At least 3 GiB free disk is needed for the NIH upload archive")

    def write(handle):
        with ZipFile(handle, "w", compression=ZIP_DEFLATED, compresslevel=1) as bundle:
            bundle.write(manifest_path, "manifest.json")
            files = {}
            for index, case in enumerate(manifest["cases"], 1):
                path = cache / f"{case}.npz"
                if digest(path) != manifest["case_provenance"][case]["cache_sha256"]:
                    raise ValueError(f"Source cache digest mismatch for {case}")
                with ZipFile(path) as original:
                    for kind in ("image", "mask"):
                        name = f"{case}.{kind}.npy"
                        with original.open(f"{kind}.npy") as source, bundle.open(name, "w") as target:
                            files[name] = copy_hash(source, target)
                if index % 10 == 0:
                    print(f"Packaged {index}/80 NIH cases", flush=True)
            bundle.writestr(DATA_MARKER, json.dumps({
                "version": 1,
                "dataset": "nih",
                "original_manifest_sha256": digest(manifest_path),
                "source": manifest["source"],
                "files": files,
            }, indent=2))

    atomic_write(output, write)
    with ZipFile(output) as bundle:
        marker_sha = hashlib.sha256(bundle.read(DATA_MARKER)).hexdigest()
    print(f"{output} ({output.stat().st_size:,} bytes), manifest SHA256 {marker_sha}")


@contextmanager
def open_member(container, name):
    if container.is_dir():
        with (container / name).open("rb") as handle:
            yield handle
    else:
        with ZipFile(container) as archive, archive.open(name) as handle:
            yield handle


def verified_index(root, marker, archive_prefix, expected_sha):
    """Find one matching unpacked input or ZIP within six levels of the mount."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError(f"An expected SHA256 is required for {marker}")
    matches = []
    for path, children, files in os.walk(root):
        directory = Path(path)
        if len(directory.relative_to(root).parts) >= 6:
            children.clear()
        containers = [directory] if marker in files else []
        containers.extend(directory / name for name in files
                          if name.startswith(archive_prefix) and name.endswith(".zip"))
        for container in containers:
            try:
                with open_member(container, marker) as handle:
                    raw = handle.read(2 * 1024**2)
            except (KeyError, FileNotFoundError):
                continue
            if hashlib.sha256(raw).hexdigest() == expected_sha:
                matches.append((container, json.loads(raw), raw))
    if len(matches) != 1:
        raise ValueError(f"Attach exactly one input with {marker} and SHA256 {expected_sha}. Found {len(matches)}.")
    return matches[0]


def stage_files(container, destination, files, stage, workers=2):
    start = monotonic()
    needed = sum(info["bytes"] for info in files.values())
    if shutil.disk_usage(destination).free < needed + GIB:
        raise OSError(f"Insufficient scratch disk for {stage}: {needed:,} bytes plus 1 GiB reserve")

    def stage_one(item):
        name, expected = item
        path = destination / name
        with open_member(container, name) as source:
            def write(target):
                if copy_hash(source, target) != expected:
                    raise ValueError(f"Checksum or size mismatch for {name}. Re-upload the input.")
            atomic_write(path, write)

    print(f"{stage}: staging {len(files)} files, {needed / GIB:.2f} GiB", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, _ in enumerate(pool.map(stage_one, files.items()), 1):
            if count % 8 == 0 or count == len(files):
                elapsed = monotonic() - start
                print(f"{stage}: {count}/{len(files)}, elapsed {elapsed:.0f}s, "
                      f"ETA {elapsed * (len(files) - count) / count:.0f}s", flush=True)


def stage_nih(input_root, cache, expected_sha, selected_folds):
    container, index, index_bytes = verified_index(input_root, DATA_MARKER, "phase2-nih-cache", expected_sha)
    cache.mkdir(parents=True, exist_ok=True)
    with open_member(container, "manifest.json") as source:
        original = source.read(1024**2)
    if (index["version"], index["dataset"], index["original_manifest_sha256"]) != (
        1, "nih", hashlib.sha256(original).hexdigest()
    ):
        raise ValueError("Upload uses a different NIH cache manifest")
    manifest = json.loads(original)
    verify_manifest(manifest)
    if set(index["files"]) != set(volume_names(manifest)):
        raise ValueError("Upload must contain all 80 NIH image/mask pairs")
    cases = {case for split in manifest["folds"] if split["fold"] in selected_folds
             for key in ("train", "validation") for case in split[key]}
    selected = {name: info for name, info in index["files"].items() if name.split(".")[0] in cases}
    stage_files(container, cache, selected, "NIH cache")
    (cache / "manifest.json").write_bytes(original)
    (cache / DATA_MARKER).write_bytes(index_bytes)
    return manifest


def load_local_case(cache, case, shape):
    import numpy as np

    image, mask = (np.load(cache / f"{case}.{kind}.npy", mmap_mode="r", allow_pickle=False)
                   for kind in ("image", "mask"))
    if image.shape != tuple(shape) or mask.shape != image.shape or image.dtype != np.float32 or mask.dtype != np.uint8:
        raise ValueError(f"Invalid NIH arrays for {case}")
    return image, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.cache, args.output)


if __name__ == "__main__":
    main()
