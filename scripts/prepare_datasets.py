#!/usr/bin/env python3
"""Verify the existing NIH cohort and stage the approved external releases."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile


REPO = Path(__file__).resolve().parents[1]
NIH_RECORD = "https://www.cancerimagingarchive.net/collection/pancreas-ct/"
NIH_SEG_RECORD = "https://zenodo.org/records/12130276"
AMOS_RECORD = "https://zenodo.org/records/7262581"
AMOS_ARCHIVE = "amos22.zip"
AMOS_METADATA = "labeled_data_meta_0000_0599.csv"
AMOS_FILES = {
    AMOS_ARCHIVE: (24_234_336_519, "67717b2a483ac0744c89c3016b7aaef7"),
    AMOS_METADATA: (35_206, "524fdc33d32ca06b37ae4b5ff4ddf5f4"),
}
WORD_RECORD = "https://github.com/HiLab-git/WORD#dataset"
WORD_ARCHIVE = "WORD-V0.1.0.zip"
WORD_IMAGE_URL = "https://drive.google.com/uc?id=19OWCXZGrimafREhXm8O8w2HBHZTfxEgU"
WORD_MASKS = "WORD_V0.1.0_labelsTs.zip"
WORD_MASK_REVISION = "9ee07c768941670862077a316183d7901edbbd70"
WORD_MASK_URL = f"https://raw.githubusercontent.com/HiLab-git/WORD/{WORD_MASK_REVISION}/{WORD_MASKS}"
WORD_MASK_SHA256 = "0552b1e208a8a5345a1c12003d4f1d010621c6ef65bdd62bff85a32b2976a46d"
WORD_MASK_BYTES = 4_148_364
WORD_METADATA = "WORD-V0.1.0/dataset.json"
# The archive password is published by the dataset authors.
WORD_PASSWORD = "word@uestc"


def digest(path, algorithm):
    checksum = hashlib.new(algorithm, usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def validate_file(path, size, algorithm, checksum):
    if path.stat().st_size != size or digest(path, algorithm) != checksum:
        raise ValueError(f"Release verification failed for {path}. Replace it with the original publisher file.")


def require_space(path, required):
    available = shutil.disk_usage(path).free
    if available < required:
        raise ValueError(f"{path} has {available:,} bytes free and needs {required:,} bytes for this stage")


def run(command, timeout, failure):
    if shutil.which(command[0]) is None:
        raise ValueError(f"Install {command[0]} for this step. {failure}")
    try:
        subprocess.run(command, check=True, timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"{failure} ({error})") from error


def fetch_verified(url, destination, size, algorithm, checksum):
    if not destination.exists():
        partial = destination.with_name(destination.name + ".partial")
        if not partial.is_file() or partial.stat().st_size != size:
            remaining = size - (partial.stat().st_size if partial.exists() else 0)
            require_space(destination.parent, max(remaining, 0))
            run(
                [
                    "curl", "--fail", "--location", "--show-error", "--retry", "2",
                    "--retry-max-time", "180", "--connect-timeout", "15",
                    "--speed-limit", "1024", "--speed-time", "90", "--continue-at", "-",
                    "--output", str(partial), url,
                ],
                timeout=6 * 60 * 60,
                failure=f"Download failed for {url}. Resume here or place the original file at {destination}",
            )
        validate_file(partial, size, algorithm, checksum)
        partial.replace(destination)
    else:
        validate_file(destination, size, algorithm, checksum)
    return destination


def files_in(folder, suffix):
    return {
        path.name: path for path in folder.glob("*")
        if path.is_file() and path.name.endswith(suffix) and path.stat().st_size > 0
    }


def paired_files(root, images, labels, count):
    image_files = files_in(root / images, ".nii.gz")
    label_files = files_in(root / labels, ".nii.gz")
    if image_files.keys() != label_files.keys() or len(image_files) != count:
        raise ValueError(
            f"{root} {images}/{labels} requires {count} paired cases. "
            f"Found {len(image_files)} images and {len(label_files)} labels."
        )
    return sorted(name.removesuffix(".nii.gz") for name in image_files)


def safe_member(info):
    path = PurePosixPath(info.filename)
    mode = info.external_attr >> 16
    if path.is_absolute() or ".." in path.parts or "\\" in info.filename or stat.S_ISLNK(mode):
        raise ValueError(f"Unsafe archive member {info.filename!r}")
    return path


def extract_member(archive, info, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(info) as source, destination.open("xb") as output:
        shutil.copyfileobj(source, output, length=8 * 1024 * 1024)


def write_manifest(root, details):
    (root / "source_manifest.json").write_text(json.dumps(details, indent=2) + "\n")


def verify_nih(root, _downloads, _verify_only):
    expected = {f"PANCREAS_{case:04d}" for case in range(1, 83) if case not in (25, 70)}
    images = root / "images"
    masks = root / "masks"
    for folder in (images, masks):
        actual = {path.name for path in folder.glob("PANCREAS_*") if path.is_dir()}
        if actual != expected:
            raise ValueError(
                f"{folder} has {len(actual & expected)}/80 expected cases. "
                f"Stage the matching v2 CT and IDC DICOM SEG files. {NIH_RECORD} {NIH_SEG_RECORD}"
            )
    for case in expected:
        if not files_in(images / case, ".dcm") or len(files_in(masks / case, ".dcm")) != 1:
            raise ValueError(f"{case} requires CT slices and one DICOM SEG mask")
    print(f"NIH Pancreas-CT v2: verified 80 case folders with nonempty DICOM CT and SEG files in {root}")


def verify_amos(root):
    dataset = root / "amos22"
    metadata = root / AMOS_METADATA
    size, checksum = AMOS_FILES[AMOS_METADATA]
    validate_file(metadata, size, "md5", checksum)
    descriptor = json.loads((dataset / "dataset.json").read_text())
    if not descriptor.get("labels"):
        raise ValueError(f"No label map in {dataset / 'dataset.json'}")
    for image_split, label_split, count in (("imagesTr", "labelsTr", 240), ("imagesVa", "labelsVa", 120)):
        paired_files(dataset, image_split, label_split, count)
    print(f"AMOS22: verified metadata and 360 paired labeled cases in {dataset}")


def stage_amos(root, downloads, verify_only):
    if root.exists() or verify_only:
        verify_amos(root)
        return

    paths = {}
    for name, (size, checksum) in AMOS_FILES.items():
        paths[name] = fetch_verified(f"{AMOS_RECORD}/files/{name}?download=1", downloads / name, size, "md5", checksum)

    with zipfile.ZipFile(paths[AMOS_ARCHIVE]) as archive:
        splits = {"imagesTr", "labelsTr", "imagesVa", "labelsVa"}
        selected = {}
        for info in archive.infolist():
            path = safe_member(info)
            if info.is_dir():
                continue
            if path.name == "dataset.json":
                key = Path(path.name)
            elif len(path.parts) >= 2 and path.parts[-2] in splits and path.name.endswith(".nii.gz"):
                key = Path(path.parts[-2]) / path.name
            else:
                continue
            if key in selected:
                raise ValueError(f"Duplicate AMOS22 member for {key}")
            selected[key] = info

        require_space(root.parent, sum(info.file_size for info in selected.values()))
        with tempfile.TemporaryDirectory(prefix=".amos22-", dir=root.parent) as directory:
            staging = Path(directory) / "AMOS22"
            for key, info in selected.items():
                extract_member(archive, info, staging / "amos22" / key)
            shutil.copy2(paths[AMOS_METADATA], staging / AMOS_METADATA)
            verify_amos(staging)
            write_manifest(staging, {"source": AMOS_RECORD, "files": AMOS_FILES})
            staging.rename(root)
    print(f"AMOS22 staged at {root}")


def word_test_members(archive, folder):
    selected = {}
    for info in archive.infolist():
        path = safe_member(info)
        if len(path.parts) < 2 or path.parts[-2] != folder or not path.name.endswith(".nii.gz"):
            continue
        if path.name in selected:
            raise ValueError(f"Duplicate WORD member {path.name}")
        selected[path.name] = info
    if len(selected) != 30:
        raise ValueError(f"Expected 30 members under {folder}, found {len(selected)}")
    return selected


def verify_word(root):
    cases = paired_files(root, "imagesTs", "labelsTs", 30)
    descriptor = json.loads((root / "dataset.json").read_text())
    if (descriptor.get("labels", {}).get("8", "").lower() != "pancreas"
            or descriptor.get("numTest") != len(cases)):
        raise ValueError(f"WORD v0.1.0 pancreas label or test count differs in {root / 'dataset.json'}")
    return cases


def extract_word_metadata(image_archive, destination):
    with zipfile.ZipFile(image_archive) as archive:
        safe_member(archive.getinfo(WORD_METADATA))
    result = subprocess.run(
        ["7z", "x", "-so", "-bso0", "-bsp0", f"-p{WORD_PASSWORD}", str(image_archive), WORD_METADATA],
        check=True, capture_output=True, timeout=60,
    )
    # Check the extracted document before making it available to callers.
    json.loads(result.stdout)
    destination.write_bytes(result.stdout)


def stage_word(root, downloads, verify_only):
    if root.exists() or verify_only:
        if not verify_only and not (root / "dataset.json").exists() and (downloads / WORD_ARCHIVE).exists():
            paired_files(root, "imagesTs", "labelsTs", 30)
            extract_word_metadata(downloads / WORD_ARCHIVE, root / "dataset.json")
        verify_word(root)
        print(f"WORD: verified 30 paired held-out cases and the publisher label map in {root}")
        return

    mask_zip = fetch_verified(WORD_MASK_URL, downloads / WORD_MASKS, WORD_MASK_BYTES, "sha256", WORD_MASK_SHA256)
    image_zip = downloads / WORD_ARCHIVE
    if not image_zip.exists():
        partial_size = sum(path.stat().st_size for path in downloads.glob(f"{WORD_ARCHIVE}*.part"))
        require_space(downloads, max(7_000_000_000 - partial_size, 0))
        run(
            ["gdown", "--no-cookies", "--continue", "-O", str(image_zip), WORD_IMAGE_URL],
            timeout=6 * 60 * 60,
            failure=f"WORD image download failed. Resume here or place the original archive at {image_zip}",
        )

    with zipfile.ZipFile(image_zip) as images, zipfile.ZipFile(mask_zip) as masks:
        image_members = word_test_members(images, "imagesTs")
        label_members = word_test_members(masks, "labelsTs")
        if image_members.keys() != label_members.keys():
            raise ValueError("WORD test CT and mask case IDs differ")

        require_space(root.parent, sum(info.file_size for info in (*image_members.values(), *label_members.values())))
        with tempfile.TemporaryDirectory(prefix=".word-", dir=root.parent) as directory:
            staging = Path(directory) / "WORD"
            image_folder = staging / "imagesTs"
            image_folder.mkdir(parents=True)
            # The author's image archive uses an encrypted ZIP. Extract the
            # validated image member names only, with paths flattened by 7z.
            run(
                [
                    "7z", "e", "-bd", "-bso0", "-bsp0", f"-p{WORD_PASSWORD}",
                    f"-o{image_folder}", str(image_zip), "-spd", "--",
                    *[info.filename for info in image_members.values()],
                ],
                timeout=30 * 60,
                failure=f"Could not extract the 30 official WORD test images from {image_zip}",
            )
            for name, info in label_members.items():
                extract_member(masks, info, staging / "labelsTs" / name)
            extract_word_metadata(image_zip, staging / "dataset.json")
            cases = verify_word(staging)
            write_manifest(
                staging,
                {
                    "source": WORD_RECORD,
                    "image_archive_url": WORD_IMAGE_URL,
                    "image_archive_sha256": digest(image_zip, "sha256"),
                    "mask_archive_url": WORD_MASK_URL,
                    "mask_archive_sha256": WORD_MASK_SHA256,
                    "test_cases": cases,
                },
            )
            staging.rename(root)
    print(f"WORD staged 30 paired held-out cases at {root}")


def main():
    datasets = {
        "nih": ("Pancreas-CT-v2", verify_nih),
        "amos22": ("AMOS22", stage_amos),
        "word": ("WORD", stage_word),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=datasets)
    parser.add_argument("--data-root", type=Path, default=REPO / "data")
    parser.add_argument("--verify-only", action="store_true", help="Check staged files without fetching anything")
    args = parser.parse_args()

    folder, stage = datasets[args.dataset]
    root = args.data_root.resolve()
    downloads = root / ".downloads"
    if args.dataset != "nih" and not args.verify_only:
        downloads.mkdir(parents=True, exist_ok=True)

    try:
        stage(root / folder, downloads, args.verify_only)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        print(f"{args.dataset}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
