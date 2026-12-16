"""Launch one frozen-protocol Phase 2 fit or score an explicitly released set of checkpoints."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import torch

from .common import ROOT, digest, fit_dir, read_json, write_json
from .data import CLASSES, has_cached_normalization, load_case, normalize_volume
from .fit import configure, make_model, train_fit
from .hybrid_attention import HYBRID_MODEL, hybrid_recipe
from .metrics import predict_volume, segmentation_metrics
from .models import DEFAULT_THIRD_PARTY_ROOT, MODEL_NAMES
from .reference import verify_reference


# Evaluation scope is separate from the protocol saved with each training fit.
RELEASE_DATASETS = ("nih", "amos-mri")
RELEASE_MODELS = ("unet", "attention_unet", "mednext", "swin_unetr", HYBRID_MODEL)


def cache_manifest(args, dataset):
    folder = args.cache_root / dataset
    path = folder / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Prepare this dataset with python -m phase2.data.")
    manifest = read_json(path)
    if manifest["dataset"] != dataset or tuple(manifest["classes"]) != CLASSES[dataset]:
        raise ValueError(f"Incorrect dataset or label mapping in {path}")
    has_cached_normalization(manifest)
    return folder, manifest


def collect_checkpoints(args, protocol, groups):
    """Verify all five selected checkpoints for each requested dataset and model."""
    if not set(RELEASE_DATASETS).issubset(protocol["training_datasets"]):
        raise ValueError("The training protocol must cover NIH and AMOS22-MRI")
    if not (set(RELEASE_MODELS) - {HYBRID_MODEL}).issubset(protocol["models"]):
        raise ValueError("The training protocol must cover the original active Phase 2 models")
    groups = set(groups)
    if not groups or not groups <= set(product(RELEASE_DATASETS, RELEASE_MODELS)):
        raise ValueError("Expected active Phase 2 scoring groups")
    refs = {(r["model"], r["fold"]): r for r in verify_reference(args.weights_root)}
    training_source = {
        "protocol": protocol,
        "model_manifest_sha256": digest(ROOT / "configs/phase2/sources.json"),
        "adapter_sha256": digest(ROOT / "phase2/models.py"),
    }
    entries, manifests = [], {}
    for dataset in RELEASE_DATASETS:
        models = [model for model in RELEASE_MODELS if (dataset, model) in groups]
        if not models:
            continue
        cache, manifest = cache_manifest(args, dataset)
        manifests[dataset] = digest(cache / "manifest.json")
        if sorted(f["fold"] for f in manifest["folds"]) != list(range(protocol["folds"])):
            raise ValueError(f"Unexpected fold coverage for {dataset}")
        for model, fold in product(models, range(protocol["folds"])):
            reference = refs.get((model, fold)) if dataset == "nih" else None
            if reference:
                root = "weights"
                path = Path(reference["archived_path"])
                sha = reference["sha256"]
            else:
                root = "runs"
                folder = fit_dir(args.run_root, dataset, model, fold)
                record = folder / "complete.json"
                if not record.is_file():
                    raise FileNotFoundError(f"Missing completed fit {record}")
                result = read_json(record)
                expected = {
                    **training_source, "dataset": dataset, "model": model, "fold": fold,
                    "updates": protocol["updates"], "classes": manifest["classes"],
                    "manifest_sha256": manifests[dataset],
                }
                if model == HYBRID_MODEL:
                    expected.update(hybrid_recipe(dataset), probe=False)
                mismatch = [key for key, value in expected.items() if result.get(key) != value]
                if mismatch:
                    raise ValueError(f"Training record differs in {', '.join(mismatch)} in {folder}")
                path = (folder / result["best"]["weights"]).relative_to(args.run_root)
                sha = result["best"]["sha256"]
                if digest(args.run_root / path) != sha:
                    raise ValueError(f"Checkpoint changed in {folder}")
            entries.append({"dataset": dataset, "model": model, "fold": fold, "root": root,
                            "path": str(path), "sha256": sha})
    return {
        "datasets": list(manifests), "protocol": protocol,
        "manifest_sha256": manifests, "checkpoints": entries,
    }


def freeze(args, protocol):
    release = collect_checkpoints(args, protocol, product(RELEASE_DATASETS, RELEASE_MODELS))
    out = args.run_root / "frozen_checkpoints.json"
    if out.exists() and read_json(out) != release:
        raise FileExistsError(f"Cannot replace existing release {out}")
    write_json(out, release)
    print(f"Frozen {len(release['checkpoints'])} selected checkpoints in {out}")


def load_score_models(args, protocol, name, num_classes, checkpoints):
    models = []
    for item in checkpoints:
        root = args.weights_root if item["root"] == "weights" else args.run_root
        path = root / item["path"]
        if digest(path) != item["sha256"]:
            raise ValueError(f"Checkpoint differs from release {path}")
        model = make_model(name, num_classes, protocol, args)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
        models.append(model)
    return models


def score_cases(args, protocol, cache, manifest, name, fold, models, cases):
    """Score cases with the same inference and metric implementation used by the final release."""
    if not cases:
        raise ValueError(f"No evaluation cases for {manifest['dataset']} fold {fold}")
    image_is_normalized = has_cached_normalization(manifest)
    patch = tuple(protocol["patch_hwd"])
    rows = []
    for index, case in enumerate(cases):
        image, target = load_case(cache / f"{case}.npz", image_is_normalized=image_is_normalized)
        if not image_is_normalized:
            image = normalize_volume(image, manifest["modality"])
        if index == 0:
            predict_volume(models, image, args.device, patch)
        if args.device.type == "cuda":
            torch.cuda.synchronize(args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
        start = perf_counter()
        predicted = predict_volume(models, image, args.device, patch)
        if args.device.type == "cuda":
            torch.cuda.synchronize(args.device)
        rows.append({"case": case, "model": name, "fold": fold, "seconds": perf_counter() - start,
                     "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device) if args.device.type == "cuda" else None,
                     "metrics": segmentation_metrics(predicted, target, len(manifest["classes"]))})
    return rows


def score(args, protocol):
    release_path = args.run_root / "frozen_checkpoints.json"
    release = read_json(release_path)
    datasets = tuple(release.get("datasets", RELEASE_DATASETS))
    if datasets != RELEASE_DATASETS:
        raise ValueError("The active checkpoint release must cover NIH and AMOS22-MRI")
    expected = set(product(datasets, RELEASE_MODELS, range(protocol["folds"])))
    inventory = {(item["dataset"], item["model"], item["fold"]): item for item in release["checkpoints"]}
    if (
        release["protocol"] != protocol or set(release["manifest_sha256"]) != set(datasets)
        or set(inventory) != expected or len(release["checkpoints"]) != len(expected)
    ):
        raise ValueError("The complete Phase 2 checkpoint release for the five active models is required")
    if args.dataset != "word" and args.dataset not in datasets:
        raise ValueError(f"{args.dataset} is outside this checkpoint release")
    cache, manifest = cache_manifest(args, args.dataset)
    if args.dataset != "word" and digest(cache / "manifest.json") != release["manifest_sha256"][args.dataset]:
        raise ValueError("Dataset manifest differs from the frozen training release")
    output = args.run_root / f"scores-{args.dataset}.json"
    if output.exists():
        raise FileExistsError(f"Scores already written to {output}")
    configure(protocol, args.device)
    rows = []
    for name in RELEASE_MODELS:
        parts = range(protocol["folds"])
        for fold in ([-1] if args.dataset == "word" else parts):
            keys = [("nih", name, i) for i in parts] if fold == -1 else [(args.dataset, name, fold)]
            models = load_score_models(args, protocol, name, len(manifest["classes"]), [inventory[key] for key in keys])
            cases = manifest["evaluation_cases"] if fold == -1 else manifest["folds"][fold]["test"]
            rows.extend(score_cases(args, protocol, cache, manifest, name, fold, models, cases))
            del models
            print(f"{args.dataset} {name} fold {fold}: scored {len(cases)} cases", flush=True)
    write_json(output, {"dataset_sha256": digest(cache / "manifest.json"),
                        "release_sha256": digest(release_path),
                        "classes": manifest["classes"], "cases": rows})


def parser():
    main = argparse.ArgumentParser(description=__doc__)
    main.add_argument("--cache-root", type=Path, default=ROOT / "data/.phase2-cache")
    main.add_argument("--run-root", type=Path, default=ROOT / "runs/phase2")
    main.add_argument("--weights-root", type=Path, default=ROOT / "weights/nih_reference")
    main.add_argument("--third-party-root", type=Path, default=DEFAULT_THIRD_PARTY_ROOT)
    main.add_argument("--device", type=torch.device, default=torch.device("cuda:0"))
    commands = main.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train one new model and fold")
    train.add_argument("--dataset", choices=("nih", "amos-ct", "amos-mri"), required=True)
    train.add_argument("--model", choices=(*MODEL_NAMES, HYBRID_MODEL, "retina_unet"), required=True)
    train.add_argument("--fold", type=int, choices=range(5), required=True)
    train.add_argument("--workers", type=int, default=2)
    train.add_argument("--probe", action="store_true", help="Run a separate validation-only hybrid probe")
    train.add_argument("--probe-updates", type=int, default=12)
    commands.add_parser("freeze", help="Freeze the complete NIH and AMOS22-MRI checkpoint release")
    test = commands.add_parser("score", help="Score the frozen checkpoints using the approved split")
    test.add_argument("--dataset", choices=CLASSES, required=True)
    return main


def main():
    cli = parser()
    args = cli.parse_args()
    protocol = read_json(ROOT / "configs/phase2/protocol.json")
    if args.command == "train":
        folder, manifest = cache_manifest(args, args.dataset)
        if args.model == HYBRID_MODEL:
            from .hybrid_fit import train_hybrid

            train_hybrid(args, folder)
        else:
            if args.probe:
                cli.error("--probe is for the hybrid model")
            train_fit(args, manifest, folder, protocol)
    elif args.command == "freeze":
        freeze(args, protocol)
    else:
        score(args, protocol)


if __name__ == "__main__":
    main()
