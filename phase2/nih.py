"""Phase 1 NIH CT geometry, DICOM SEG pairing, and centered 2 mm resampling."""

import json
import math
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


CASE_PATTERN = re.compile(r"PANCREAS_[0-9]{4}")
TARGET_SPACING_MM = 2.0
ORIENTATION_TOLERANCE = 1e-4
POSITION_TOLERANCE_MM = 1e-3
CT_HEADER_TAGS = (
    "Modality",
    "PatientID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "FrameOfReferenceUID",
    "Rows",
    "Columns",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "PixelSpacing",
)


def discover_cases(data_root):
    """Check the two official-release directories before splitting by patient."""
    image_cases = sorted(path.name for path in (data_root / "images").iterdir() if path.is_dir())
    mask_cases = sorted(path.name for path in (data_root / "masks").iterdir() if path.is_dir())
    if image_cases != mask_cases or len(image_cases) != 80:
        raise ValueError("Expected the same 80 patient folders under images/ and masks/")
    if any(not CASE_PATTERN.fullmatch(case) for case in image_cases):
        raise ValueError("Unexpected patient directory name")
    if set(image_cases) & {"PANCREAS_0025", "PANCREAS_0070"}:
        raise ValueError("Duplicate cases removed from Pancreas-CT v2 were found")
    return image_cases


def make_splits(cases, seed):
    """Permute sorted IDs once for the test blocks, then seed validation per fold."""
    test_order = np.random.default_rng(seed).permutation(cases).tolist()
    folds = []
    for fold in range(5):
        test = sorted(test_order[fold * 16 : (fold + 1) * 16])
        remaining = sorted(set(cases).difference(test))
        validation_rng = np.random.default_rng(np.random.SeedSequence([seed, fold, 1]))
        validation = sorted(validation_rng.choice(remaining, size=8, replace=False).tolist())
        train = sorted(set(remaining).difference(validation))
        folds.append({"fold": fold, "train": train, "validation": validation, "test": test})
    return {"seed": seed, "folds": folds}


def require(condition, case, reason):
    if not condition:
        raise ValueError(f"{case}: {reason}")


def read_ct_geometry(case, image_dir):
    """Sort one CT series by displacement along its physical slice normal."""
    from pydicom import dcmread

    paths = sorted(image_dir.glob("*.dcm"))
    require(len(paths) > 1, case, "expected multiple CT slices")
    headers = [dcmread(path, stop_before_pixels=True, specific_tags=CT_HEADER_TAGS) for path in paths]
    first = headers[0]
    require(first.Modality == "CT" and first.PatientID == case, case, "CT modality or patient mismatch")

    rows, columns = int(first.Rows), int(first.Columns)
    orientation = np.asarray(first.ImageOrientationPatient, dtype=np.float64)
    row_spacing, column_spacing = map(float, first.PixelSpacing)
    along_columns, along_rows = orientation.reshape(2, 3)
    normal = np.cross(along_columns, along_rows)
    direction = np.column_stack((along_rows, along_columns, normal))
    require(
        np.allclose(direction.T @ direction, np.eye(3), atol=ORIENTATION_TOLERANCE, rtol=0),
        case,
        "non-orthonormal CT orientation",
    )

    if any(
        header.Modality != "CT"
        or header.PatientID != case
        or header.SeriesInstanceUID != first.SeriesInstanceUID
        or header.FrameOfReferenceUID != first.FrameOfReferenceUID
        or (int(header.Rows), int(header.Columns)) != (rows, columns)
        or not np.allclose(header.ImageOrientationPatient, orientation, atol=ORIENTATION_TOLERANCE, rtol=0)
        or not np.allclose(header.PixelSpacing, (row_spacing, column_spacing), atol=ORIENTATION_TOLERANCE, rtol=0)
        for header in headers
    ):
        raise ValueError(f"{case}: inconsistent CT series or in-plane geometry")

    positions = np.asarray([header.ImagePositionPatient for header in headers], dtype=np.float64)
    order = np.argsort(positions @ normal)
    positions = positions[order]
    steps = np.diff(positions @ normal)
    slice_spacing = float(np.median(steps))
    require(
        slice_spacing > 0
        and np.allclose(positions, positions[0] + np.arange(len(paths))[:, None] * slice_spacing * normal,
                        atol=POSITION_TOLERANCE_MM, rtol=0),
        case,
        "nonuniform spacing, duplicate slices, or in-plane drift",
    )
    spacing = np.array([row_spacing, column_spacing, slice_spacing])
    require(np.all(np.isfinite(spacing)) and np.all(spacing > 0), case, "invalid CT spacing")

    ordered_paths = [paths[index] for index in order]
    ordered_uids = [str(headers[index].SOPInstanceUID) for index in order]
    require(len(set(ordered_uids)) == len(paths), case, "duplicate CT SOP Instance UIDs")
    return first, ordered_paths, ordered_uids, positions, direction, spacing, (rows, columns, len(paths))


def read_mask(case, mask_dir, ct, ordered_uids, positions, shape):
    """Insert binary SEG frames into the CT grid by their source SOP references."""
    from pydicom import dcmread

    paths = list(mask_dir.glob("*.dcm"))
    require(len(paths) == 1, case, "expected exactly one DICOM SEG file")
    seg = dcmread(paths[0])
    require(
        seg.Modality == "SEG"
        and seg.PatientID == case
        and seg.FrameOfReferenceUID == ct.FrameOfReferenceUID
        and seg.SegmentationType == "BINARY"
        and len(seg.SegmentSequence) == 1
        and seg.SegmentSequence[0].SegmentLabel.strip().lower() == "pancreas"
        and (seg.Rows, seg.Columns) == shape[:2],
        case,
        "mask identity or grid mismatch",
    )
    require(
        {series.SeriesInstanceUID for series in seg.ReferencedSeriesSequence} == {ct.SeriesInstanceUID},
        case,
        "mask references a different CT series",
    )
    groups = seg.SharedFunctionalGroupsSequence[0]
    require(
        np.allclose(
            groups.PlaneOrientationSequence[0].ImageOrientationPatient,
            ct.ImageOrientationPatient,
            atol=ORIENTATION_TOLERANCE,
            rtol=0,
        )
        and np.allclose(
            groups.PixelMeasuresSequence[0].PixelSpacing,
            ct.PixelSpacing,
            atol=ORIENTATION_TOLERANCE,
            rtol=0,
        ),
        case,
        "mask spacing or orientation mismatch",
    )

    pixels = seg.pixel_array
    if pixels.ndim == 2:
        pixels = pixels[None, ...]
    frames = seg.PerFrameFunctionalGroupsSequence
    require(
        pixels.shape == (len(frames), *shape[:2])
        and len(frames) == int(seg.NumberOfFrames)
        and np.all((pixels == 0) | (pixels == 1)),
        case,
        "invalid binary mask frame array",
    )

    number = seg.SegmentSequence[0].SegmentNumber
    by_uid = {uid: index for index, uid in enumerate(ordered_uids)}
    used = set()
    mask = np.zeros(shape, dtype=np.uint8)
    for index, frame in enumerate(frames):
        sources = frame.DerivationImageSequence[0].SourceImageSequence
        require(len(sources) == 1, case, f"ambiguous source for mask frame {index}")
        uid = str(sources[0].ReferencedSOPInstanceUID)
        require(uid in by_uid and uid not in used, case, f"unresolved or repeated reference at mask frame {index}")
        used.add(uid)
        slice_index = by_uid[uid]
        require(
            frame.SegmentIdentificationSequence[0].ReferencedSegmentNumber == number
            and np.allclose(
                frame.PlanePositionSequence[0].ImagePositionPatient,
                positions[slice_index],
                atol=POSITION_TOLERANCE_MM,
                rtol=0,
            ),
            case,
            f"mask geometry or segment mismatch at frame {index}",
        )
        mask[..., slice_index] = pixels[index]
    require(np.any(mask), case, "empty native pancreas mask")
    return mask


def read_image(case, ordered_paths, shape):
    """Decode CT pixels and apply the DICOM modality transform before resampling."""
    from pydicom import dcmread
    from pydicom.pixels import apply_modality_lut

    image = np.empty(shape, dtype=np.float32)
    for index, path in enumerate(ordered_paths):
        slice_data = dcmread(path)
        pixels = apply_modality_lut(slice_data.pixel_array, slice_data)
        require(pixels.shape == shape[:2] and np.isfinite(pixels).all(), case, f"invalid CT slice {index}")
        image[..., index] = pixels
    return image


def resample(image, mask, spacing, *, background=-1024.0):
    """Cover the native voxel bounds on a 2 mm grid with the native center and axes.

    Array axes are row, column, slice. The physical extent used to choose the
    target size is native shape times native spacing, including the half voxel
    at each end. Target size uses ceil per axis, adding at most one target
    voxel of excess coverage symmetrically. Interpolate CT linearly with air
    outside the native grid and use nearest-neighbor interpolation and
    background outside for the mask.
    """
    from scipy.ndimage import affine_transform

    source_shape = np.asarray(image.shape, dtype=np.float64)
    target_shape = tuple(math.ceil(extent / TARGET_SPACING_MM) for extent in source_shape * spacing)
    scale = TARGET_SPACING_MM / spacing
    offset = (source_shape - 1) / 2 - (np.asarray(target_shape) - 1) / 2 * scale
    common = {
        "matrix": np.diag(scale),
        "offset": offset,
        "output_shape": target_shape,
        "mode": "grid-constant",
        "prefilter": False,
    }
    output_image = affine_transform(image, order=1, cval=background, **common)
    output_mask = affine_transform(mask, order=0, cval=0, **common)
    return output_image, output_mask, offset


def prepare_case(data_root, cache_dir, case):
    ct, paths, uids, positions, direction, spacing, shape = read_ct_geometry(case, data_root / "images" / case)
    mask = read_mask(case, data_root / "masks" / case, ct, uids, positions, shape)
    image = read_image(case, paths, shape)
    output_image, output_mask, offset = resample(image, mask, spacing)
    foreground = int(np.count_nonzero(output_mask))
    require(foreground > 0, case, "pancreas mask was empty after resampling")
    output_origin = positions[0] + direction @ (offset * spacing)

    destination = cache_dir / f"{case}.npz"
    # Publish atomically and refuse to replace existing cache files.
    with NamedTemporaryFile(prefix=f".{case}.", suffix=".npz", dir=cache_dir) as temporary:
        np.savez_compressed(
            temporary,
            image=output_image,
            mask=output_mask,
            spacing_mm=np.full(3, TARGET_SPACING_MM),
            origin_lps_mm=output_origin,
            direction_lps=direction,
        )
        temporary.flush()
        os.link(temporary.name, destination)
    print(json.dumps({"case": case, "shape_hwd": output_image.shape, "foreground_voxels": foreground}), flush=True)
