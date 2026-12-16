"""Prepare verified Phase 2 volume caches and frozen patient manifests."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from . import nih


SEED = 20261205
PATCH_SIZE = (160, 160, 96)
SPACING_MM = (2.0, 2.0, 2.0)
DEFAULT_NIH_FOLDS = Path(__file__).resolve().parents[1] / "configs" / "phase2" / "folds_nih.json"
WORD_PANCREAS_LABEL = 8
AMOS_METADATA = "labeled_data_meta_0000_0599.csv"
MRI_IMAGE_NORMALIZATION = "mri_nonzero_zscore"
CLASSES = {
    "nih": ("background", "pancreas"),
    "amos-ct": ("background", "pancreas", "liver", "spleen"),
    "amos-mri": ("background", "pancreas", "liver", "spleen"),
    "word": ("background", "pancreas"),
}


@dataclass(frozen=True)
class Case:
    id: str
    image: Path
    mask: Path
    split: str
    scanner: str = ""


def normalize_volume(image, modality="ct"):
    """Standardize each image independently, retaining zero MRI padding."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or not np.isfinite(image).all():
        raise ValueError("Expected a finite three-dimensional image")
    if modality == "ct":
        deviation = image.std(dtype=np.float64)
        if deviation <= 0:
            raise ValueError("Expected a nonconstant CT volume")
        return (image - np.float32(image.mean(dtype=np.float64))) / np.float32(deviation)
    if modality != "mri":
        raise ValueError(f"Unsupported modality {modality!r}")
    foreground = image != 0
    voxels = image[foreground]
    if not voxels.size or (deviation := voxels.std(dtype=np.float64)) <= 0:
        raise ValueError("Expected nonconstant MRI intensities outside zero padding")
    normalized = np.zeros_like(image)
    normalized[foreground] = (voxels - np.float32(voxels.mean(dtype=np.float64))) / np.float32(deviation)
    return normalized


def has_cached_normalization(manifest):
    normalization = manifest.get("image_normalization")
    if normalization is None:
        return False
    if normalization != MRI_IMAGE_NORMALIZATION or manifest["modality"] != "mri":
        raise ValueError("Unsupported image normalization in the cache manifest")
    return True


def _axial_sample(volume, input_rows, input_cols, mode):
    import torch
    from torch.nn import functional as F

    height, width, _ = volume.shape
    # Phase 1 retained the legacy clamping rule for bilinear sampling.
    margin = 2 if mode == "bilinear" else 1
    row_grid = 2 * np.clip(input_rows, 0, height - margin) / (height - 1) - 1
    col_grid = 2 * np.clip(input_cols, 0, width - margin) / (width - 1) - 1
    grid = torch.from_numpy(np.stack((col_grid, row_grid), axis=-1)[None].astype(np.float32))
    tensor = torch.from_numpy(np.ascontiguousarray(np.moveaxis(volume, -1, 0)[None], dtype=np.float32))
    sampled = F.grid_sample(tensor, grid, mode=mode, padding_mode="border", align_corners=True)
    return np.moveaxis(sampled[0].numpy(), 0, -1)


def random_training_patch(image, mask, rng, modality="ct", patch_size=PATCH_SIZE, *, image_is_normalized=False):
    """Apply the Phase 1 axial transforms while preserving discrete organ IDs."""
    if image.shape != mask.shape or image.ndim != 3 or min(patch_size[:2]) < 2:
        raise ValueError("Expected matched H, W, D volumes and an in-plane patch of at least 2 by 2")
    extra = [max(size - length, 0) for length, size in zip(image.shape, patch_size)]
    padding = [((amount + 1) // 2, amount // 2) for amount in extra]
    if modality == "mri" and not image_is_normalized:
        image = normalize_volume(image, modality)
    if any(extra):
        image = np.pad(image, padding, mode="minimum" if modality == "ct" else "constant")
        mask = np.pad(mask, padding, mode="minimum" if modality == "ct" else "constant")
    for axis in (0, 1):
        if rng.random() < 0.5:
            image = np.flip(image, axis)
            mask = np.flip(mask, axis)

    height, width, _ = image.shape
    theta = np.deg2rad(rng.uniform(-15, 15))
    rotation = np.array(((np.cos(theta), -np.sin(theta)), (np.sin(theta), np.cos(theta))))
    shift = rng.uniform(-0.10, 0.10, size=2) * np.array((height, width))
    zoom = rng.uniform(0.7, 1.3, size=2)
    center = (np.array((height, width)) - 1) / 2
    rows, cols = np.ogrid[:height, :width]
    row = (rows - center[0]) * zoom[0] + shift[0]
    col = (cols - center[1]) * zoom[1] + shift[1]
    input_rows = rotation[0, 0] * row + rotation[0, 1] * col + center[0]
    input_cols = rotation[1, 0] * row + rotation[1, 1] * col + center[1]
    image = _axial_sample(image, input_rows, input_cols, "bilinear")
    if modality == "ct":
        image = normalize_volume(image)
    mask = _axial_sample(mask, input_rows, input_cols, "nearest")
    origins = [int(rng.integers(length - size + 1)) for length, size in zip(image.shape, patch_size)]
    region = tuple(slice(origin, origin + size) for origin, size in zip(origins, patch_size))
    return np.ascontiguousarray(image[region], dtype=np.float32), np.ascontiguousarray(mask[region], dtype=np.uint8)


def load_case(path, *, image_is_normalized=None):
    with np.load(path, allow_pickle=False) as case:
        cached_normalization = "image_zscore" in case.files
        if image_is_normalized is not None and image_is_normalized != cached_normalization:
            raise ValueError(f"{path}: image normalization differs from the cache manifest")
        image = case["image_zscore" if cached_normalization else "image"]
        mask = case["mask"]
        if tuple(case["spacing_mm"]) != SPACING_MM:
            raise ValueError(f"{path}: expected 2 mm isotropic spacing")
    if image.ndim != 3 or image.shape != mask.shape or image.dtype != np.float32 or mask.dtype != np.uint8:
        raise ValueError(f"{path}: invalid cache layout or data type")
    return image, mask


def _sha256(path):
    with path.open("rb") as handle:
        return _digest_stream(handle)


def _digest_stream(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _source_digest(path):
    if path.is_file():
        return _sha256(path)
    digest = hashlib.sha256()
    for file in sorted(path.glob("*.dcm")):
        digest.update(f"{file.name}\0{_sha256(file)}\n".encode())
    return digest.hexdigest()


def _atomic_write(path, writer, mode):
    with NamedTemporaryFile(dir=path.parent, mode=mode, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path, value):
    _atomic_write(path, lambda handle: json.dump(value, handle, indent=2, allow_nan=False), "w")


def _read_json(path):
    return json.loads(path.read_text())


def _input_files(folder):
    result = {}
    if not folder.is_dir():
        raise ValueError(f"Missing volume folder {folder}")
    for path in sorted(folder.iterdir()):
        if not path.is_file() or not path.name.endswith((".nii", ".nii.gz")):
            continue
        case_id = re.sub(r"\.nii(?:\.gz)?$", "", path.name)
        if folder.name.startswith("images"):
            case_id = re.sub(r"(?<=\d)_0000$", "", case_id)
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]+", case_id) or case_id in result:
            raise ValueError(f"{path}: invalid or repeated case ID")
        result[case_id] = path
    if not result:
        raise ValueError(f"No NIfTI volumes in {folder}")
    return result


def _paired_nifti(root, split):
    images = _input_files(root / f"images{split}")
    masks = _input_files(root / f"labels{split}")
    if images.keys() != masks.keys():
        raise ValueError(f"{root}: image–mask IDs differ in split {split}")
    return [Case(case_id, image, masks[case_id], split) for case_id, image in sorted(images.items())]


def _label_ids(path):
    labels = _read_json(path)["labels"]
    if all(str(key).isdigit() for key in labels):
        labels = {str(value).strip().lower(): int(key) for key, value in labels.items()}
    else:
        labels = {str(key).strip().lower(): int(value) for key, value in labels.items()}
    if labels.get("background") != 0 or len(set(labels.values())) != len(labels):
        raise ValueError(f"{path}: invalid label definitions")
    return labels


def _find_one(paths, description):
    found = sorted({path for path in paths if path.exists()})
    if len(found) != 1:
        raise ValueError(f"Expected one {description}, found {len(found)}")
    return found[0]


def _read_amos(root, key):
    catalog = _find_one((root / "dataset.json", root / "amos22" / "dataset.json"), "AMOS22 dataset.json")
    metadata = _find_one((root / AMOS_METADATA, catalog.parent / AMOS_METADATA), "official AMOS22 metadata CSV")
    labels = _label_ids(catalog)
    label_map = {name: labels[name] for name in CLASSES[key]}
    with metadata.open(newline="", encoding="utf-8-sig") as handle:
        metadata_rows = list(csv.DictReader(handle))
    metadata_ids = [int(row["amos_id"]) for row in metadata_rows]
    # The released CSV numbers CT rows 1–500 and MRI rows 500–599.
    # The archive instead numbers MRI images and masks 501–600.
    shifted_mri_ids = (
        sorted(metadata_ids[:500]) == list(range(1, 501))
        and sorted(metadata_ids[500:]) == list(range(500, 600))
    )
    rows = {}
    for index, (metadata_id, row) in enumerate(zip(metadata_ids, metadata_rows)):
        file_id = metadata_id + int(shifted_mri_ids and index >= 500)
        case_id = f"amos_{file_id:04d}"
        if case_id in rows:
            raise ValueError("Duplicate AMOS22 metadata case IDs")
        rows[case_id] = row
    tables = {
        split: _paired_nifti(catalog.parent, split)
        for split in ("Tr", "Va")
    }
    expected = {"amos-ct": {"Tr": 200, "Va": 100}, "amos-mri": {"Tr": 40, "Va": 20}}
    selected = []
    modality = "ct" if key == "amos-ct" else "mri"
    for split, cases in tables.items():
        for case in cases:
            match = re.fullmatch(r"amos_(\d{4})", case.id)
            if not match or not 1 <= int(match[1]) <= 600 or case.id not in rows:
                raise ValueError(f"{case.id}: not in the official AMOS22 case and metadata release")
        # In release 7262581, CT filenames use 0001–0500 and MRI uses 0501–0600.
        cohort = [case for case in cases if (int(case.id[-4:]) > 500) == (modality == "mri")]
        if len(cohort) != expected[key][split]:
            raise ValueError(f"{key}: expected {expected[key][split]} labeled {split} cases, found {len(cohort)}")
        selected.extend(
            Case(case.id, case.image, case.mask, case.split, rows[case.id].get("Manufacturer's Model Name", "").strip())
            for case in cohort
        )
    if len({case.id for case in selected}) != len(selected):
        raise ValueError("AMOS22 published training and validation case IDs overlap")

    groups = defaultdict(list)
    for case in selected:
        row = rows[case.id]
        patient = row.get("PatientID", row.get("patient_id", "")).strip()
        dob, sex = row.get("Patient's Birth Date", "").strip(), row.get("Patient's Sex", "").strip()
        if patient:
            key = ("patient", patient)
        elif re.fullmatch(r"(?:19|20)\d{6}", dob) and sex.upper() in ("M", "F"):
            # The public CSV has no patient ID. Co-locate possible same-patient scans.
            key = ("possible-repeat", dob, sex.upper())
        else:
            key = ("unlinked-case", case.id)
        groups[key].append(case.id)

    # Export only case-ID group membership. The raw metadata stays under data/.
    patient_groups = sorted(sorted(group) for group in groups.values())
    source = {
        "release": "https://zenodo.org/records/7262581",
        "label_schema_sha256": _sha256(catalog),
        "metadata_sha256": _sha256(metadata),
        "metadata_to_filename_id_offset": {"ct": 0, "mri": int(shifted_mri_ids)},
        "label_map": label_map,
        "patient_grouping": "Patient ID when available, otherwise same complete date of birth and sex conservatively grouped",
        "patient_groups": patient_groups,
    }
    return sorted(selected, key=lambda case: case.id), source, set(labels.values())


def _read_word(root):
    image_dir = _find_one((p for p in root.rglob("imagesTs") if p.is_dir()), "WORD imagesTs directory")
    mask_dir = _find_one((p for p in root.rglob("labelsTs") if p.is_dir()), "WORD labelsTs directory")
    images, masks = _input_files(image_dir), _input_files(mask_dir)
    if images.keys() != masks.keys() or len(images) != 30:
        raise ValueError("Expected the same 30 official WORD test IDs in imagesTs and labelsTs")
    source = {"release": "https://github.com/HiLab-git/WORD#dataset", "label_map": {"background": 0, "pancreas": WORD_PANCREAS_LABEL}}
    catalog = image_dir.parent / "dataset.json"
    if catalog.is_file():
        if _label_ids(catalog).get("pancreas") != WORD_PANCREAS_LABEL:
            raise ValueError("WORD dataset.json pancreas label disagrees with V0.1.0")
        source["label_schema_sha256"] = _sha256(catalog)
    cases = [Case(case_id, image, masks[case_id], "Ts") for case_id, image in sorted(images.items())]
    return cases, source, set(range(17))


def _amos_folds(cases, groups):
    scanner = {case.id: case.scanner or "unknown" for case in cases}
    counts = [Counter() for _ in range(5)]
    holds = [[] for _ in range(5)]
    totals = [0] * 5
    rng = np.random.default_rng(SEED)
    shuffled = [groups[index] for index in rng.permutation(len(groups))]
    for group in sorted(shuffled, key=len, reverse=True):
        representative = Counter(scanner[case_id] for case_id in group).most_common(1)[0][0]
        fold = min(range(5), key=lambda index: (totals[index], counts[index][representative], index))
        holds[fold].append(group)
        counts[fold].update(scanner[case_id] for case_id in group)
        totals[fold] += len(group)
    folds = []
    all_ids = set(scanner)
    for fold, hold in enumerate(holds):
        test = {case_id for group in hold for case_id in group}
        eligible = [group for group in groups if not test.intersection(group)]
        indices = np.random.default_rng(np.random.SeedSequence([SEED, fold, 1])).permutation(len(eligible))
        target_count = max(1, round((len(all_ids) - len(test)) / 8))
        validation = set()
        for index in indices:
            group = eligible[index]
            if validation and len(validation) + len(group) > target_count:
                continue
            validation.update(group)
            if len(validation) >= target_count:
                break
        folds.append({
            "fold": fold, "train": sorted(all_ids - test - validation), "validation": sorted(validation),
            "test": sorted(test),
        })
    return folds


def _validate_folds(folds, cases, groups):
    if [fold["fold"] for fold in folds] != list(range(5)):
        raise ValueError("Expected five ordered folds numbered 0–4")
    test_counts = Counter()
    for fold in folds:
        parts = []
        for name in ("train", "validation", "test"):
            values = set(fold[name])
            if not values or len(values) != len(fold[name]):
                raise ValueError(f"Fold {fold['fold']}: empty or duplicate {name} membership")
            parts.append(values)
        if set.union(*parts) != set(cases) or sum(map(len, parts)) != len(cases):
            raise ValueError(f"Fold {fold['fold']}: split overlap or case coverage mismatch")
        if any(sum(bool(part.intersection(group)) for part in parts) != 1 for group in groups):
            raise ValueError(f"Fold {fold['fold']}: a patient group crosses split boundaries")
        test_counts.update(fold["test"])
    if test_counts != Counter(cases):
        raise ValueError("Each case must appear in one outer test fold")


def _nifti_case(case, modality, label_map, allowed_labels):
    import nibabel as nib
    from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform

    image_file, mask_file = nib.load(case.image), nib.load(case.mask)
    if image_file.ndim != 3 or image_file.shape != mask_file.shape or min(image_file.shape) <= 1:
        raise ValueError(f"{case.id}: volume shape mismatch")
    for volume in (image_file, mask_file):
        if volume.header.get_xyzt_units()[0] not in ("mm", "unknown"):
            raise ValueError(f"{case.id}: expected millimeter NIfTI units")
    affine = image_file.affine
    if (not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8
            or not np.allclose(affine, mask_file.affine, atol=1e-4, rtol=0)):
        raise ValueError(f"{case.id}: invalid or mismatched image–mask NIfTI affine")

    # Match the Phase 1 array convention: posterior rows, leftward columns, superior slices.
    convention = ornt_transform(io_orientation(affine), axcodes2ornt(("P", "L", "S")))
    image_file, mask_file = image_file.as_reoriented(convention), mask_file.as_reoriented(convention)
    image, mask = image_file.get_fdata(dtype=np.float32), mask_file.get_fdata(dtype=np.float32)
    if not np.isfinite(image).all() or not np.isfinite(mask).all():
        raise ValueError(f"{case.id}: nonfinite image or seg values")
    if np.any(mask != np.rint(mask)) or not set(np.unique(mask)).issubset(allowed_labels):
        raise ValueError(f"{case.id}: label values disagree with the release")
    remapped = np.zeros(mask.shape, dtype=np.uint8)
    for index, source_label in enumerate(list(label_map.values())[1:], start=1):
        remapped[mask == source_label] = index

    linear = image_file.affine[:3, :3]
    spacing = np.linalg.norm(linear, axis=0)
    image, mask, offset = nih.resample(image, remapped, spacing, background=0.0 if modality == "mri" else -1024.0)
    affine = image_file.affine.copy()
    affine[:3, 3] += linear @ offset
    affine[:3, :3] = linear * (np.asarray(SPACING_MM) / spacing)
    return {"image": image, "mask": mask, "spacing_mm": np.asarray(SPACING_MM), "affine_ras_mm": affine}


def _prepare_case(case, dataset, modality, label_map, allowed_labels, output):
    cache = output / f"{case.id}.npz"
    receipt = output / ".cases" / f"{case.id}.json"
    provenance = {"image_sha256": _source_digest(case.image), "mask_sha256": _source_digest(case.mask)}
    if cache.is_file() and receipt.is_file():
        saved = _read_json(receipt)
        if any(saved.get(name) != expected for name, expected in provenance.items()):
            raise ValueError(f"{case.id}: source changed. Prepare into a new cache.")
        if _sha256(cache) != saved["cache_sha256"]:
            raise ValueError(f"{case.id}: prepared cache checksum mismatch")
        return saved

    if dataset == "nih":
        with TemporaryDirectory(dir=output) as directory:
            point = Path(directory)
            nih.prepare_case(case.image.parents[1], point, case.id)
            generated = point / cache.name
            image, mask = load_case(generated)
            os.replace(generated, cache)
    else:
        values = _nifti_case(case, modality, label_map, allowed_labels)
        image, mask = values["image"], values["mask"]
        if not np.any(mask):
            raise ValueError(f"{case.id}: target mask became empty on the prepared grid")
        save_arrays = np.savez_compressed
        if modality == "mri":
            values["image_zscore"] = normalize_volume(values.pop("image"), modality)
            save_arrays = np.savez
        _atomic_write(cache, lambda handle: save_arrays(handle, **values), "wb")
    provenance.update({
        "shape_hwd": list(image.shape),
        "class_voxels": np.bincount(mask.reshape(-1), minlength=len(label_map)).tolist(),
        "cache_sha256": _sha256(cache),
    })
    _write_json(receipt, provenance)
    return provenance


def prepare_dataset(dataset, data_root, output_dir, splits_path=None, workers=1):
    """Cache a verified dataset on a 2 mm grid and publish an immutable fold manifest."""
    if dataset not in CLASSES or workers < 1:
        raise ValueError("Use a supported dataset and at least one worker")
    root, output = Path(data_root).resolve(strict=True), Path(output_dir).resolve()
    if output.is_relative_to(root):
        raise ValueError("Keep generated caches outside the source data directory")
    modality = "mri" if dataset == "amos-mri" else "ct"
    folds = []
    if dataset == "nih":
        ids = nih.discover_cases(root)
        cases = [Case(case_id, root / "images" / case_id, root / "masks" / case_id, "v2") for case_id in ids]
        split_record = _read_json(Path(splits_path) if splits_path else DEFAULT_NIH_FOLDS)
        if split_record != nih.make_splits(ids, SEED):
            raise ValueError("NIH split manifest differs from the frozen Phase 1 patient folds")
        folds = split_record["folds"]
        source = {
            "ct_release": "https://www.cancerimagingarchive.net/collection/pancreas-ct/",
            "seg_release": "https://zenodo.org/records/12130276",
            "label_map": {"background": 0, "pancreas": 1},
        }
        allowed_labels = {0, 1}
    elif dataset == "word":
        if splits_path:
            raise ValueError("WORD uses the official held-out evaluation cases only")
        cases, source, allowed_labels = _read_word(root)
    else:
        cases, source, allowed_labels = _read_amos(root, dataset)
        groups = source["patient_groups"]
        if splits_path:
            split_record = _read_json(Path(splits_path))
            if split_record["seed"] != SEED:
                raise ValueError("AMOS manifest must use the Phase 2 seed")
            folds = split_record["folds"]
        else:
            folds = _amos_folds(cases, groups)
        _validate_folds(folds, [case.id for case in cases], groups)

    manifest = {
        "version": 1, "dataset": dataset, "modality": modality, "classes": list(CLASSES[dataset]),
        "spacing_mm": list(SPACING_MM), "seed": SEED, "cases": [case.id for case in cases],
        "folds": folds, "evaluation_cases": [case.id for case in cases] if dataset == "word" else [],
        "source": source,
        "preprocessing_sha256": {Path(file).name: _sha256(Path(file)) for file in (__file__, nih.__file__)},
    }
    if modality == "mri":
        manifest["image_normalization"] = MRI_IMAGE_NORMALIZATION
    if dataset.startswith("amos-"):
        scanner = {case.id: case.scanner or "unknown" for case in cases}
        manifest["scanner_counts_by_fold"] = [
            {name: dict(Counter(scanner[case_id] for case_id in fold[name])) for name in ("train", "validation", "test")}
            for fold in folds
        ]

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        intent = output / ".preparation.json"
        if intent.exists():
            if _read_json(intent) != manifest:
                raise ValueError("Prepared directory contains a different protocol. Choose a new output directory.")
        elif any(path != output / ".prepare.lock" for path in output.iterdir()):
            raise ValueError("Choose an empty directory for a new prepared cache.")
        else:
            _write_json(intent, manifest)
        (output / ".cases").mkdir(exist_ok=True)
        case_results = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for case, result in zip(cases, executor.map(
                lambda case: _prepare_case(case, dataset, modality, source["label_map"], allowed_labels, output),
                cases,
            )):
                case_results[case.id] = result
                print(f"prepared {dataset} {len(case_results)}/{len(cases)}: {case.id}", flush=True)
        manifest["case_provenance"] = case_results
        _write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Verify sources, cache volumes, and freeze splits")
    prepare.add_argument("--dataset", choices=CLASSES, required=True)
    prepare.add_argument("--data-root", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--splits", type=Path)
    prepare.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    manifest = prepare_dataset(args.dataset, args.data_root, args.output_dir, args.splits, args.workers)
    print(f"{len(manifest['cases'])} cases verified in {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
