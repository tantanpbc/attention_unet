"""Phase 2 full-volume inference and per-organ metrics on the H, W, D grid."""

from itertools import product
from operator import index

import numpy as np
from scipy import ndimage
import torch


SPACING_MM = (2.0, 2.0, 2.0)
CONNECTIVITY = ndimage.generate_binary_structure(3, 1)


def _tile_starts(length, tile_size):
    final_start = length - tile_size
    starts = list(range(0, final_start + 1, max(tile_size // 2, 1)))
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


@torch.inference_mode()
def predict_volume(models, image, device, patch_size):
    """Average overlapping tile and equal-weight model logits, then return HWD labels.

    Inputs are normalized full volumes. Axes shorter than a tile are zero-padded
    symmetrically and cropped back after reconstruction. The last tile on each
    axis aligns with the far edge, matching Phase 1's spatial coverage.
    """
    ensemble = (models,) if isinstance(models, torch.nn.Module) else tuple(models)
    if not ensemble:
        raise ValueError("Full-volume inference requires at least one model")
    image = np.asarray(image)
    if image.ndim != 3 or min(image.shape) < 1:
        raise ValueError("Expected a nonempty image with shape H x W x D")
    if not np.isfinite(image).all():
        raise ValueError("Nonfinite intensities in the input volume")
    patch_size = tuple(index(size) for size in patch_size)
    if len(patch_size) != 3 or min(patch_size) < 1:
        raise ValueError("Expected three positive tile sizes")

    original_shape = image.shape
    deficit = tuple(max(size - length, 0) for length, size in zip(original_shape, patch_size))
    padding = tuple((extra // 2, extra - extra // 2) for extra in deficit)
    if any(deficit):
        image = np.pad(image, padding, mode="constant", constant_values=0)

    starts = [_tile_starts(length, size) for length, size in zip(image.shape, patch_size)]
    coverage = np.zeros(image.shape, dtype=np.uint16)
    sum_logits = None
    previous_modes = [model.training for model in ensemble]
    try:
        for model in ensemble:
            model.eval()
        for origin in product(*starts):
            region = tuple(slice(start, start + size) for start, size in zip(origin, patch_size))
            patch = np.array(image[region], dtype=np.float32, order="C", copy=True)
            tile = torch.from_numpy(patch)[None, None].to(device)
            for model in ensemble:
                output = model(tile)
                if (
                    not isinstance(output, torch.Tensor) or output.ndim != 5
                    or output.shape[0] != 1 or output.shape[1] < 2
                    or tuple(output.shape[2:]) != patch_size
                ):
                    raise ValueError("Model output must have shape 1 x classes x tile H x W x D")
                logits = output[0].float().cpu().numpy()
                if not np.isfinite(logits).all():
                    raise RuntimeError("Nonfinite logits during full-volume inference")
                if sum_logits is None:
                    sum_logits = np.zeros((logits.shape[0], *image.shape), dtype=np.float32)
                if sum_logits.shape[0] != logits.shape[0]:
                    raise ValueError("All models and tiles must produce the same number of classes")
                sum_logits[(slice(None), *region)] += logits
            coverage[region] += 1
    finally:
        for model, mode in zip(ensemble, previous_modes):
            model.train(mode)

    if sum_logits is None or not coverage.all():
        raise RuntimeError("Sliding-window inference left uncovered voxels")
    np.divide(sum_logits, coverage, out=sum_logits)
    if len(ensemble) > 1:
        sum_logits /= len(ensemble)
    if not np.isfinite(sum_logits).all():
        raise RuntimeError("Nonfinite averaged logits during full-volume inference")
    trim = tuple(slice(before, before + length) for (before, _), length in zip(padding, original_shape))
    return sum_logits[(slice(None), *trim)].argmax(axis=0).astype(np.min_scalar_type(sum_logits.shape[0] - 1))


def _surface_distance(prediction, target, spacing):
    prediction_surface = prediction & ~ndimage.binary_erosion(prediction, structure=CONNECTIVITY)
    target_surface = target & ~ndimage.binary_erosion(target, structure=CONNECTIVITY)
    to_target = ndimage.distance_transform_edt(~target_surface, sampling=spacing)[prediction_surface]
    to_prediction = ndimage.distance_transform_edt(~prediction_surface, sampling=spacing)[target_surface]
    return float((to_target.sum() + to_prediction.sum()) / (to_target.size + to_prediction.size))


def segmentation_metrics(pred, target, num_classes, spacing=SPACING_MM):
    """Return metrics per foreground class ID with spacing in H, W, D axis order.

    ASSD pools the distances between six-connected surface voxels in both
    directions. For a present reference and empty prediction, Phase 1 counts
    all three overlap metrics as zero. For an absent reference, recall is
    undefined and a nonempty prediction contributes zero Dice and precision.
    When both masks are empty, the overlap metrics are undefined. Undefined
    values are represented by None for JSON export.
    """
    pred = np.asarray(pred)
    target = np.asarray(target)
    num_classes = index(num_classes)
    spacing = tuple(spacing)
    if pred.shape != target.shape or target.ndim != 3 or min(target.shape) < 1:
        raise ValueError("Prediction and target must share nonempty H x W x D dimensions")
    if len(spacing) != 3 or not all(np.isfinite(step) and step > 0 for step in spacing):
        raise ValueError("Expected three positive, finite spacing values in millimeters")
    if num_classes < 2:
        raise ValueError("Expected at least background and one foreground class")
    for labels in (pred, target):
        if labels.dtype.kind not in "biu" or labels.min() < 0 or labels.max() >= num_classes:
            raise ValueError("Masks must contain integer class IDs within num_classes")

    scores = {}
    for class_id in range(1, num_classes):
        predicted = pred == class_id
        reference = target == class_id
        prediction_size = np.count_nonzero(predicted)
        reference_size = np.count_nonzero(reference)
        overlap = np.count_nonzero(predicted & reference)
        total = prediction_size + reference_size
        scores[class_id] = {
            "dice": 2.0 * overlap / total if total else None,
            "recall": overlap / reference_size if reference_size else None,
            "precision": overlap / prediction_size if prediction_size else (0.0 if reference_size else None),
            "assd_mm": _surface_distance(predicted, reference, spacing) if prediction_size and reference_size else None,
            "prediction_voxels": prediction_size,
            "reference_voxels": reference_size,
            "reference_present": bool(reference_size),
        }
    return scores
