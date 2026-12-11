"""Launch one frozen-protocol Phase 2 fit or score an explicitly released set of checkpoints."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import torch

from .common import ROOT, digest, fit_dir, read_json, write_json
from .data import CLASSES, load_case, normalize_volume
from .fit import configure, make_model, train_fit
from .metrics import predict_volume, segmentation_metrics
from .models import DEFAULT_THIRD_PARTY_ROOT, MODEL_NAMES
from .reference import verify_reference


def cache_manifest(args, dataset):
    folder = args.cache_root / dataset
    path = folder / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Prepare this dataset with python -m phase2.data.")
    manifest = read_json(path)
    if manifest["dataset"] != dataset or tuple(manifest["classes"]) != CLASSES[dataset]:
        raise ValueError(f"Incorrect dataset or label mapping in {path}")
    return folder, manifest


def freeze(args, protocol):
    refs = {(r["model"], r["fold"]): r for r in verify_reference(args.weights_root)}
    entries, manifests = [], {}
    for dataset in protocol["training_datasets"]:
        cache, manifest = cache_manifest(args, dataset)
        manifests[dataset] = digest(cache / "manifest.json")
        if sorted(f["fold"] for f in manifest["folds"]) != list(range(protocol["folds"])):
            raise ValueError(f"Unexpected fold coverage for {dataset}")
        for model, fold in product(protocol["models"], range(protocol["folds"])):
            reference = refs.get((model, fold)) if dataset == "nih" else None
            if reference:
                root = "weights"
                path = Path(reference["archived_path"])
                sha = reference["sha256"]
            else:
                root = "runs"
                folder = fit_dir(args.run_root, dataset, model, fold)
                result = read_json(folder / "complete.json")
                if ((result["dataset"], result["model"], result["fold"], result["updates"])
                        != (dataset, model, fold, protocol["updates"])
                        or result["protocol"] != protocol or result["manifest_sha256"] != manifests[dataset]):
                    raise ValueError(f"Training record differs from protocol in {folder}")
                path = (folder / result["best"]["weights"]).relative_to(args.run_root)
                sha = result["best"]["sha256"]
                if digest(args.run_root / path) != sha:
                    raise ValueError(f"Checkpoint changed in {folder}")
            entries.append({"dataset": dataset, "model": model, "fold": fold, "root": root,
                            "path": str(path), "sha256": sha})
    release = {"protocol": protocol, "manifest_sha256": manifests, "checkpoints": entries}
    out = args.run_root / "frozen_checkpoints.json"
    if out.exists() and read_json(out) != release:
        raise FileExistsError(f"Cannot replace existing release {out}")
    write_json(out, release)
    print(f"Frozen {len(entries)} selected checkpoints in {out}")


def score(args, protocol):
    release = read_json(args.run_root / "frozen_checkpoints.json")
    expected = set(product(protocol["training_datasets"], protocol["models"], range(protocol["folds"])))
    inventory = {(item["dataset"], item["model"], item["fold"]): item for item in release["checkpoints"]}
    if release["protocol"] != protocol or set(inventory) != expected or len(release["checkpoints"]) != len(expected):
        raise ValueError("The complete Phase 2 checkpoint release is required")
    cache, manifest = cache_manifest(args, args.dataset)
    if args.dataset != "word" and digest(cache / "manifest.json") != release["manifest_sha256"][args.dataset]:
        raise ValueError("Dataset manifest differs from the frozen training release")
    output = args.run_root / f"scores-{args.dataset}.json"
    if output.exists():
        raise FileExistsError(f"Scores already written to {output}")
    configure(protocol, args.device)
    rows = []
    for name in protocol["models"]:
        parts = range(protocol["folds"])
        for fold in ([-1] if args.dataset == "word" else parts):
            keys = [("nih", name, i) for i in parts] if fold == -1 else [(args.dataset, name, fold)]
            models = []
            for key in keys:
                item = inventory[key]
                root = args.weights_root if item["root"] == "weights" else args.run_root
                path = root / item["path"]
                if digest(path) != item["sha256"]:
                    raise ValueError(f"Checkpoint differs from release {path}")
                model = make_model(name, len(manifest["classes"]), protocol, args)
                model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
                models.append(model)
            cases = manifest["evaluation_cases"] if fold == -1 else manifest["folds"][fold]["test"]
            first_image, _ = load_case(cache / f"{cases[0]}.npz")
            patch = tuple(protocol["patch_hwd"])
            predict_volume(models, normalize_volume(first_image, manifest["modality"]), args.device, patch)
            for case in cases:
                image, target = load_case(cache / f"{case}.npz")
                image = normalize_volume(image, manifest["modality"])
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
            del models, model
            print(f"{args.dataset} {name} fold {fold}: scored {len(cases)} cases", flush=True)
    write_json(output, {"dataset_sha256": digest(cache / "manifest.json"),
                        "release_sha256": digest(args.run_root / "frozen_checkpoints.json"),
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
    train.add_argument("--model", choices=MODEL_NAMES, required=True)
    train.add_argument("--fold", type=int, choices=range(5), required=True)
    train.add_argument("--workers", type=int, default=2)
    commands.add_parser("freeze", help="Freeze the complete checkpoint release before scoring")
    test = commands.add_parser("score", help="Score the frozen checkpoints using the approved split")
    test.add_argument("--dataset", choices=CLASSES, required=True)
    return main


def main():
    args = parser().parse_args()
    protocol = read_json(ROOT / "configs/phase2/protocol.json")
    if args.command == "train":
        folder, manifest = cache_manifest(args, args.dataset)
        train_fit(args, manifest, folder, protocol)
    elif args.command == "freeze":
        freeze(args, protocol)
    else:
        score(args, protocol)


if __name__ == "__main__":
    main()
