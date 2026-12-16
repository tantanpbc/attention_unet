"""Train one Phase 2 model and fold with validation-only checkpoint selection."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import lru_cache
import json
import math
import platform

import numpy as np
import torch

from .common import ROOT, atomic_write, digest, fit_dir, write_json
from .data import has_cached_normalization, load_case, normalize_volume, random_training_patch
from .metrics import predict_volume
from .models import build_model


def configure(protocol, device):
    torch.manual_seed(protocol["seed"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Verify the environment or select --device cpu.")
        torch.backends.cuda.matmul.allow_tf32 = protocol["allow_tf32"]
        torch.backends.cudnn.allow_tf32 = protocol["allow_tf32"]
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def make_model(name, num_classes, protocol, args):
    if name == "retina_unet":
        from models.networks import get_network

        return get_network(name, n_classes=num_classes, in_channels=1, tensor_dim="3D").to(args.device)
    if name == "hybrid_attention_unet":
        from .hybrid_attention import HybridAttentionUNet

        return HybridAttentionUNet(num_classes).to(args.device)
    return build_model(name, num_classes, third_party_root=args.third_party_root,
                       slice_batch_size=protocol["slice_batch_size"]).to(args.device)


def dice_loss(logits, labels, *, legacy_smoothing=False):
    """Use symmetric Dice smoothing unless reproducing the server recipe."""
    if logits.ndim != 5 or (logits.shape[0], *logits.shape[2:]) != labels.shape:
        raise ValueError(f"Logits and labels have incompatible shapes {logits.shape}, {labels.shape}")
    probability = logits.float().softmax(dim=1).flatten(2)
    class_index = torch.arange(logits.shape[1], device=labels.device).view(1, -1, 1)
    targets = labels.flatten(1).unsqueeze(1) == class_index
    intersection = (probability * targets).sum(dim=2)
    denominator = probability.sum(dim=2) + targets.sum(dim=2, dtype=torch.float32)
    smooth = 0.01
    numerator = 2 * (intersection + smooth) if legacy_smoothing else 2 * intersection + smooth
    return 1 - (numerator / (denominator + smooth)).mean()


def training_step(model, images, labels, optimizer, *, legacy_smoothing=True):
    optimizer.zero_grad(set_to_none=True)
    output = model.forward_center(images) if hasattr(model, "forward_center") else model(images)
    loss = dice_loss(output, labels, legacy_smoothing=legacy_smoothing)
    value = float(loss.detach())
    if not math.isfinite(value):
        raise RuntimeError("Nonfinite training loss")
    if not legacy_smoothing and not -1e-6 <= value <= 1.0 + 1e-6:
        raise RuntimeError(f"Invalid Dice loss {value:.6g}. Expected a value in [0, 1].")
    loss.backward()
    optimizer.step()
    return value


def sample_stream(cases, seed, fold, start):
    epoch, position = divmod(start, len(cases))
    while True:
        order = np.random.default_rng(np.random.SeedSequence([seed, fold, epoch + 1, 0])).permutation(cases)
        for index in range(position, len(order)):
            yield str(order[index]), np.random.SeedSequence([seed, fold, epoch + 1, index, 1])
        epoch, position = epoch + 1, 0


def patch_sampler(cache, manifest, spec):
    image_is_normalized = has_cached_normalization(manifest)

    @lru_cache(maxsize=16)
    def load_training(case):
        return load_case(cache / f"{case}.npz", image_is_normalized=image_is_normalized)

    def sample(task):
        case, seed = task
        rng = np.random.default_rng(seed)
        image, label = random_training_patch(
            *load_training(case), rng, modality=manifest["modality"],
            patch_size=tuple(spec["protocol"]["patch_hwd"]), image_is_normalized=image_is_normalized,
        )
        if spec["model"] == "segmate":
            center = int(rng.integers(1, image.shape[-1] - 1))
            image = image[..., center-1:center+2]
            label = label[..., center:center+1]
        return image, label

    return sample


def validate(model, cache, cases, modality, patch_size, device, *, image_is_normalized=False):
    scores = {}
    for case in cases:
        image, label = load_case(cache / f"{case}.npz", image_is_normalized=image_is_normalized)
        target = label == 1
        if not target.any():
            continue
        if not image_is_normalized:
            image = normalize_volume(image, modality)
        prediction = predict_volume([model], image, device, patch_size) == 1
        scores[case] = 2 * np.count_nonzero(prediction & target) / (int(prediction.sum()) + int(target.sum()))
    if not scores:
        raise ValueError("No pancreas reference voxels in the validation fold")
    return scores


def save_state(path, model, optimizer, scheduler, step, best, spec):
    payload = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "step": step, "best": best, "spec": spec, "torch_rng": torch.get_rng_state(),
    }
    if next(model.parameters()).is_cuda:
        payload["cuda_rng"] = torch.cuda.get_rng_state(next(model.parameters()).device)
    atomic_write(path, lambda handle: torch.save(payload, handle))


def _fit(args, manifest, cache, split, protocol, destination):
    configure(protocol, args.device)
    model = make_model(args.model, len(manifest["classes"]), protocol, args)
    optimizer = torch.optim.Adam(model.parameters(), **protocol["optimizer"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, protocol["lr_step"], protocol["lr_decay"])
    resume = destination / "resume.pt"
    identity = {
        "dataset": args.dataset, "model": args.model, "fold": args.fold, "protocol": protocol,
        "classes": manifest["classes"], "manifest_sha256": digest(cache / "manifest.json"),
        "model_manifest_sha256": digest(ROOT / "configs/phase2/sources.json"),
        "adapter_sha256": digest(ROOT / "phase2/models.py"), "device_type": args.device.type,
    }
    if args.model == "retina_unet":
        identity["retina_encoder_sha256"] = digest(ROOT / "models/networks/retina_unet.py")
    # Preserve the established NIH resume identity. Record the corrected loss for new MRI fits.
    legacy_smoothing = args.dataset != "amos-mri"
    if not legacy_smoothing:
        identity["loss"] = "soft_dice_symmetric_smoothing"
    best, step = None, 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["spec"] != identity:
            raise ValueError("Resume checkpoint uses a different run configuration")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if args.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], args.device)
        best, step = state["best"], state["step"]
        if best is not None and digest(destination / best["weights"]) != best["sha256"]:
            raise ValueError("Previously selected checkpoint changed")
        del state

    sample = patch_sampler(cache, manifest, identity)
    image_is_normalized = has_cached_normalization(manifest)
    batch_size = protocol["batch_size"]
    stream = sample_stream(split["train"], protocol["seed"], args.fold, step * batch_size)
    def tasks():
        return [next(stream) for _ in range(batch_size)]
    write_json(destination / "fit.json", {**identity, "torch": str(torch.__version__),
                                        "python": platform.python_version(), "device": str(args.device)})
    with ThreadPoolExecutor(max_workers=args.workers) as pool, (destination / "train.jsonl").open("a") as log:
        batch = list(pool.map(sample, tasks())) if step < protocol["updates"] else None
        for update in range(step + 1, protocol["updates"] + 1):
            model.train()
            pending = [pool.submit(sample, x) for x in tasks()] if update < protocol["updates"] else []
            images, labels = zip(*batch)
            image = torch.from_numpy(np.stack(images)[:, None]).to(args.device)
            label = torch.from_numpy(np.stack(labels)).to(args.device)
            loss = training_step(model, image, label, optimizer, legacy_smoothing=legacy_smoothing)
            scheduler.step()
            if update % protocol["validation_every"] == 0:
                scores = validate(
                    model, cache, split["validation"], manifest["modality"],
                    tuple(protocol["patch_hwd"]), args.device, image_is_normalized=image_is_normalized,
                )
                mean = float(np.mean(list(scores.values())))
                previous = best
                if best is None or mean > best["dice"]:
                    weights = destination / f"best-{update:05}.pt"
                    atomic_write(weights, lambda handle: torch.save(model.state_dict(), handle))
                    best = {"step": update, "weights": weights.name, "sha256": digest(weights), "dice": mean}
                row = {"update": update, "training_loss": loss, "validation_dice": mean,
                       "validation_dice_by_case": scores, "selected": best}
                print(json.dumps(row), file=log, flush=True)
                print(f"{args.dataset}/{args.model}/fold-{args.fold} {update}/{protocol['updates']} Dice {mean:.5f}", flush=True)
                save_state(resume, model, optimizer, scheduler, update, best, identity)
                if previous is not None and previous != best:
                    (destination / previous["weights"]).unlink(missing_ok=True)
            batch = [future.result() for future in pending]
    if best is None:
        raise RuntimeError("No validation-selected checkpoint")
    write_json(destination / "complete.json", {**identity, "updates": protocol["updates"], "best": best})


def train_fit(args, manifest, cache, protocol):
    if args.dataset not in protocol["training_datasets"]:
        raise ValueError("Training is defined for NIH and the two AMOS modalities")
    if args.dataset == "nih" and args.model in ("unet", "attention_unet"):
        raise ValueError("The NIH benchmark uses the two models' frozen Phase 1 checkpoints. Import them with phase2.reference.")
    folds = {row["fold"]: row for row in manifest["folds"]}
    split = folds[args.fold]
    destination = fit_dir(args.run_root, args.dataset, args.model, args.fold)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (destination / "complete.json").exists():
            raise FileExistsError(f"Fit is already complete in {destination}")
        _fit(args, manifest, cache, split, protocol, destination)
