"""Export frozen caches and stage Kaggle inputs without reading volumes twice."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

from .common import ROOT, atomic_write, digest, read_json
from .data import CLASSES, SEED, SPACING_MM, _validate_folds, has_cached_normalization


DATA_MARKER = "phase2_nih_manifest.json"
DATA_ARCHIVE = "phase2-nih-cache.zip"
BASELINES = ("mednext", "segmate", "swin_unetr")
DATASET_MODELS = {"nih": BASELINES, "amos-mri": ("unet", "attention_unet", "segmate")}
GIB = 1024**3

# The frozen NIH export predates the MRI cache update. Both revisions use the
# same NIH preprocessing. Pin the producer and reader pair to keep the check strict.
NIH_DATA_PY_COMPATIBILITY = (
    "2f91000ae66547e0402080bd37f1660dd1d6fd14d0eee679bfed6c41a3bc7f3b",
    "6e3666f393e6f08cdaa0a49f19a163a07852fcd315a361c2c051c5cefe33456b",
)


def data_marker(dataset):
    return f"phase2_{dataset.replace('-', '_')}_manifest.json"


def data_archive(dataset):
    return f"phase2-{dataset}-cache.zip"


def window_tiles(shape, patch):
    return math.prod(max(1, 1 + math.ceil((length - size) / (size // 2)))
                     for length, size in zip(shape, patch))


def copy_hash(source, destination):
    sha = hashlib.sha256()
    count = 0
    while block := source.read(4 * 1024**2):
        sha.update(block)
        count += len(block)
        destination.write(block)
    return {"sha256": sha.hexdigest(), "bytes": count}


def verify_manifest(manifest, dataset="nih"):
    if dataset not in DATASET_MODELS:
        raise ValueError(f"Unsupported Kaggle training dataset {dataset!r}")
    cases = manifest["cases"]
    mri = dataset == "amos-mri"
    expected_count = 60 if mri else 80
    name_pattern = r"amos_0(?:50[1-9]|5[1-9][0-9]|600)" if mri else r"PANCREAS_[0-9]{4}"
    if (
        manifest["dataset"] != dataset or manifest["modality"] != ("mri" if mri else "ct")
        or tuple(manifest["classes"]) != CLASSES[dataset]
        or tuple(manifest["spacing_mm"]) != SPACING_MM or manifest["seed"] != SEED
        or len(cases) != expected_count or len(set(cases)) != expected_count
        or not all(re.fullmatch(name_pattern, case) for case in cases)
        or has_cached_normalization(manifest) != mri
    ):
        raise ValueError(f"{dataset} manifest does not match the frozen Phase 2 cache")
    if mri:
        groups = manifest["source"]["patient_groups"]
        if sorted(case for group in groups for case in group) != sorted(cases):
            raise ValueError("AMOS22-MRI patient groups must cover the 60 cases")
        _validate_folds(manifest["folds"], cases, groups)
    elif manifest["folds"] != read_json(ROOT / "configs/phase2/folds_nih.json")["folds"]:
        raise ValueError("NIH manifest differs from the frozen Phase 1 folds")
    expected_sizes = [42, 6, 12] if mri else [56, 8, 16]
    for row in manifest["folds"]:
        parts = [row[key] for key in ("train", "validation", "test")]
        if [len(part) for part in parts] != expected_sizes or set(sum(parts, [])) != set(cases):
            raise ValueError(f"{dataset} fold {row['fold']} does not partition the {expected_count} cases")
    for name in ("nih.py", "data.py"):
        producer_sha = manifest["preprocessing_sha256"][name]
        reader_sha = digest(ROOT / "phase2" / name)
        if producer_sha == reader_sha:
            continue
        if dataset == "nih" and name == "data.py" and (producer_sha, reader_sha) == NIH_DATA_PY_COMPATIBILITY:
            continue
        raise ValueError(f"{dataset} cache was created with a different {name}")


def volume_names(manifest):
    return [f"{case}.{kind}.npy" for case in manifest["cases"] for kind in ("image", "mask")]


def export(cache, output, dataset="nih"):
    manifest_path = cache / "manifest.json"
    manifest = read_json(manifest_path)
    verify_manifest(manifest, dataset)
    marker, archive_name = data_marker(dataset), data_archive(dataset)
    if output.name != archive_name or output.exists():
        raise ValueError(f"Choose a new output path named {archive_name}")
    if shutil.disk_usage(output.parent).free < 3 * GIB:
        raise OSError(f"At least 3 GiB free disk is needed for the {dataset} upload archive")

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
                        array = "image_zscore" if dataset == "amos-mri" and kind == "image" else kind
                        with original.open(f"{array}.npy") as source, bundle.open(name, "w") as target:
                            files[name] = copy_hash(source, target)
                if index % 10 == 0:
                    print(f"Packaged {index}/{len(manifest['cases'])} {dataset} cases", flush=True)
            bundle.writestr(marker, json.dumps({
                "version": 1,
                "dataset": dataset,
                "original_manifest_sha256": digest(manifest_path),
                "source": manifest["source"],
                "files": files,
            }, indent=2))

    atomic_write(output, write)
    with ZipFile(output) as bundle:
        marker_sha = hashlib.sha256(bundle.read(marker)).hexdigest()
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


def stage_dataset(input_root, cache, expected_sha, selected_folds, dataset):
    marker = data_marker(dataset)
    container, index, index_bytes = verified_index(input_root, marker, data_archive(dataset).removesuffix(".zip"), expected_sha)
    cache.mkdir(parents=True, exist_ok=True)
    with open_member(container, "manifest.json") as source:
        original = source.read(1024**2)
    if (index["version"], index["dataset"], index["original_manifest_sha256"]) != (
        1, dataset, hashlib.sha256(original).hexdigest()
    ):
        raise ValueError(f"Upload uses a different {dataset} cache manifest")
    manifest = json.loads(original)
    verify_manifest(manifest, dataset)
    if set(index["files"]) != set(volume_names(manifest)):
        raise ValueError(f"Upload must contain all {len(manifest['cases'])} {dataset} image/mask pairs")
    cases = {case for split in manifest["folds"] if split["fold"] in selected_folds
             for key in ("train", "validation") for case in split[key]}
    selected = {name: info for name, info in index["files"].items() if name.split(".")[0] in cases}
    stage_files(container, cache, selected, f"{dataset} cache")
    (cache / "manifest.json").write_bytes(original)
    (cache / marker).write_bytes(index_bytes)
    return manifest


def stage_nih(input_root, cache, expected_sha, selected_folds):
    return stage_dataset(input_root, cache, expected_sha, selected_folds, "nih")


def load_local_case(cache, case, shape):
    import numpy as np

    image, mask = (np.load(cache / f"{case}.{kind}.npy", mmap_mode="r", allow_pickle=False)
                   for kind in ("image", "mask"))
    if image.shape != tuple(shape) or mask.shape != image.shape or image.dtype != np.float32 or mask.dtype != np.uint8:
        raise ValueError(f"Invalid cached arrays for {case}")
    return image, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASET_MODELS, default="nih")
    args = parser.parse_args()
    export(args.cache, args.output, args.dataset)


if __name__ == "__main__":
    main()
