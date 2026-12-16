"""Run one Phase 2 fold or a validation-only T4 probe."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import platform
from time import monotonic

import numpy as np
import torch

from .common import ROOT, atomic_write, digest, fit_dir, read_json, write_json
from .data import has_cached_normalization, load_case, normalize_volume, random_training_patch
from .fit import configure, dice_loss, make_model, sample_stream
from .kaggle_data import DATASET_MODELS, GIB, load_local_case, window_tiles
from .metrics import predict_volume


def sampler(cache, manifest, name, patch, *, load_volume=None):
    image_is_normalized = has_cached_normalization(manifest)

    @lru_cache(maxsize=16)
    def case_data(case):
        if load_volume is not None:
            return load_volume(case)
        return load_local_case(cache, case, manifest["case_provenance"][case]["shape_hwd"])

    def sample(task):
        case, seed = task
        rng = np.random.default_rng(seed)
        image, mask = random_training_patch(
            *case_data(case), rng, modality=manifest["modality"], patch_size=patch,
            image_is_normalized=image_is_normalized,
        )
        if name == "segmate":
            center = int(rng.integers(1, image.shape[-1] - 1))
            return image[..., center-1:center+2], mask[..., center:center+1]
        return image, mask

    return sample


def validate(model, cache, manifest, cases, patch, device, *, load_volume=None, predicted_voxels=None):
    image_is_normalized = has_cached_normalization(manifest)
    scores = {}
    start = heartbeat = monotonic()
    for case in cases:
        if load_volume is None:
            image, label = load_local_case(cache, case, manifest["case_provenance"][case]["shape_hwd"])
        else:
            image, label = load_volume(case)
        target = label == 1
        if not target.any():
            raise ValueError(f"No pancreas reference voxels in validation case {case}")
        if not image_is_normalized:
            image = normalize_volume(image, manifest["modality"])
        pred = predict_volume(model, image, device, patch) == 1
        volume = int(pred.sum())
        scores[case] = 2 * np.count_nonzero(pred & target) / (volume + int(target.sum()))
        if predicted_voxels is not None:
            predicted_voxels[case] = volume
        now = monotonic()
        if now - heartbeat >= 40:
            elapsed = now - start
            eta = elapsed * (len(cases) - len(scores)) / len(scores)
            print(f"Inner validation: {len(scores)}/{len(cases)}, elapsed {elapsed:.0f}s, ETA {eta:.0f}s",
                  flush=True)
            heartbeat = now
    return scores


def training_step(model, batch, optimizer, scaler, device, microbatch, step_count, *, legacy_smoothing=False):
    optimizer.zero_grad(set_to_none=True)
    tracked_loss = torch.zeros((), device=device)
    original = step_count[0]
    for index in range(0, len(batch), microbatch):
        images, labels = zip(*batch[index:index + microbatch])
        image = torch.from_numpy(np.stack(images)[:, None]).to(device)
        label = torch.from_numpy(np.stack(labels)).to(device)
        context = torch.autocast("cuda", dtype=torch.float16) if scaler.is_enabled() else nullcontext()
        with context:
            logits = model.forward_center(image) if hasattr(model, "forward_center") else model(image)
            loss = dice_loss(logits, label, legacy_smoothing=legacy_smoothing) * (len(images) / len(batch))
        scaler.scale(loss).backward()
        tracked_loss += loss.detach()
    scaler.step(optimizer)
    scaler.update()
    return tracked_loss, step_count[0] > original


def load_weights(path):
    # Kaggle's supported PyTorch provides both static inspection and the restricted loader.
    get_globals = getattr(torch.serialization, "get_unsafe_globals_in_checkpoint", None)
    if get_globals is None or tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 6):
        raise RuntimeError("Resume requires preinstalled PyTorch 2.6 or newer for checkpoint inspection.")
    unsafe = get_globals(path)
    if unsafe:
        raise ValueError(f"Unexpected globals in {path.name}: {unsafe}")
    return torch.load(path, map_location="cpu", weights_only=True)


def save_state(path, model, optimizer, scheduler, scaler, best, spec, row):
    state = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        "torch_rng": torch.get_rng_state(), "best": best, "spec": spec, "row": row,
    }
    if next(model.parameters()).is_cuda:
        state["cuda_rng"] = torch.cuda.get_rng_state(next(model.parameters()).device)
    atomic_write(path, lambda handle: torch.save(state, handle))


def history(destination, row=None):
    log = destination / "train.jsonl"
    rows = []
    if log.exists():
        with log.open() as handle:
            for raw in handle:
                try:
                    rows.append(json.loads(raw))
                except json.JSONDecodeError:
                    if raw.endswith("\n") or handle.read(1):
                        raise
                    break
    if row is not None:
        rows = [old for old in rows if old["update"] < row["update"]] + [row]
        atomic_write(log, lambda handle: handle.writelines(json.dumps(x) + "\n" for x in rows), "w")
    return rows


def summarize(destination, best, rows, status):
    with (destination / "validation.csv").open("w", newline="") as handle:
        fields = ["update", "training_loss", "validation_dice", "validation_loss", "seconds", "peak_allocated_bytes",
                  "peak_reserved_bytes"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    last = rows[-1] if rows else None
    window = rows[-5:]
    change = window[-1]["validation_loss"] - window[0]["validation_loss"] if len(window) > 1 else None
    result = {"status": status, "best": best, "latest": last, "last_checks_validation_loss_change": change}
    write_json(destination / "summary.json", result)
    print(f"{status} | best update {best['step'] if best else 'none'} | last validation-loss change {change}",
          flush=True)


def initialize_cuda_worker(device):
    torch.set_num_threads(1)
    visible = torch.cuda.device_count()
    if visible != 1:
        raise RuntimeError(f"Each fit requires one visible CUDA device, found {visible}.")
    # A new worker must initialize the CUDA allocator before resetting its peak counters.
    torch.cuda.init()
    torch.cuda.set_device(device)
    torch.ones(1, device=device)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    print(f"CUDA ready on {torch.cuda.get_device_name(device)}", flush=True)


def fit(args, model_factory=make_model, checkpoint_loader=load_weights, *, server_recipe=None):
    protocol = read_json(ROOT / "configs/phase2/protocol.json")
    manifest = read_json(args.cache / "manifest.json")
    dataset = manifest["dataset"]
    if server_recipe is None and args.model not in DATASET_MODELS.get(dataset, ()):
        raise ValueError(f"{args.model} is outside the Kaggle model set for {dataset}")
    split = next(split for split in manifest["folds"] if split["fold"] == args.fold)
    patch = tuple(protocol["patch_hwd"])
    device = args.device
    gpu = device.type == "cuda"
    if gpu:
        initialize_cuda_worker(device)
    allow_tf32 = server_recipe["tf32"] if server_recipe is not None else False
    legacy_smoothing = server_recipe is not None and server_recipe["loss"] == "legacy_dice_smoothing"
    amp = gpu and (server_recipe is None or server_recipe["training_dtype"] == "float16_amp")
    configure({**protocol, "allow_tf32": allow_tf32}, device)
    model = model_factory(args.model, len(manifest["classes"]), protocol, args)
    batch_size = protocol["batch_size"]
    microbatch = 1 if gpu and args.model in ("mednext", "swin_unetr") else batch_size
    optimizer = torch.optim.Adam(model.parameters(), **protocol["optimizer"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, protocol["lr_step"], protocol["lr_decay"])
    scaler = torch.amp.GradScaler(device.type, init_scale=1024.0, enabled=amp)
    steps = [0]

    def count_step(*_):
        steps[0] += 1

    optimizer.register_step_post_hook(count_step)
    probe = args.probe
    fits = args.run_root / "probe" if probe else args.run_root
    destination = fit_dir(fits, dataset, args.model, args.fold)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "complete.json").exists():
        raise FileExistsError(f"Fit is already complete in {destination}")
    # Physical device index and session timing can change at a restart; the recipe cannot.
    identity = {
        "dataset": dataset, "model": args.model, "fold": args.fold, "protocol": protocol,
        "classes": manifest["classes"], "manifest_sha256": digest(args.cache / "manifest.json"),
        "model_manifest_sha256": digest(ROOT / "configs/phase2/sources.json"),
        "adapter_sha256": digest(ROOT / "phase2/models.py"), "source_bundle_sha256": args.source_sha,
        "training_dtype": "float16_amp" if gpu else "float32", "validation_dtype": "float32",
        "microbatch": microbatch, "tf32": False, "probe": probe,
        "loss": "soft_dice_symmetric_smoothing",
    }
    if server_recipe is not None:
        identity.update(server_recipe)
    details = {
        **identity, "torch": str(torch.__version__), "python": platform.python_version(), "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if gpu else None, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "effective_batch_size": batch_size, "patch_hwd": patch, "prefetch_workers": 1,
    }
    write_json(destination / "fit.json", details)
    total = args.probe_updates if probe else protocol["updates"]
    checks = total if probe else protocol["validation_every"]
    validation = split["validation"]
    if probe:
        largest = max(validation, key=lambda case: window_tiles(manifest["case_provenance"][case]["shape_hwd"], patch))
        validation = [largest]
    resume = destination / "resume.pt"
    best, updated = None, 0
    rows = history(destination)
    if resume.exists():
        state = checkpoint_loader(resume)
        if state["spec"] != identity:
            raise ValueError("Resume checkpoint does not match this code, fold, or execution recipe")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        if gpu:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        best = state["best"]
        updated = state["row"]["update"]
        if updated not in range(checks, total + 1, checks) or digest(destination / best["weights"]) != best["sha256"]:
            raise ValueError("Invalid resume step or changed selected checkpoint")
        rows = history(destination, state["row"])
        del state
        print(f"Restored fold {args.fold} at {updated}/{total}", flush=True)
    elif rows:
        raise ValueError("Validation history without a resume checkpoint")
    start_update = updated
    stream = sample_stream(split["train"], protocol["seed"], args.fold, updated * batch_size)
    image_is_normalized = has_cached_normalization(manifest)

    def load_server_volume(case):
        return load_case(args.cache / f"{case}.npz", image_is_normalized=image_is_normalized)

    load_volume = load_server_volume if server_recipe is not None else None
    sample = sampler(args.cache, manifest, args.model, patch, load_volume=load_volume)
    started = heartbeat = monotonic()
    memory_limit = 0.70 * torch.cuda.get_device_properties(device).total_memory if gpu and server_recipe is None else None
    estimated_block = args.block_seconds
    timings = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        def batch_future():
            tasks = [next(stream) for _ in range(batch_size)]
            return pool.submit(lambda: list(map(sample, tasks)))

        while updated < total:
            if monotonic() + estimated_block * 1.20 > args.deadline:
                break
            block_start = monotonic()
            pending = batch_future()
            model.train()
            train_loss = torch.zeros((), device=device)
            scale_retries = 0
            for _ in range(checks):
                update_start = monotonic()
                batch = pending.result()
                pending = batch_future() if (updated + 1) % checks else None
                for attempt in range(16):
                    loss, applied = training_step(
                        model, batch, optimizer, scaler, device, microbatch, steps,
                        legacy_smoothing=legacy_smoothing,
                    )
                    if applied:
                        break
                    scale_retries += 1
                else:
                    raise RuntimeError("AMP gradients failed 16 times on the same batch")
                scheduler.step()
                train_loss += loss
                updated += 1
                now = monotonic()
                if gpu and probe:
                    torch.cuda.synchronize(device)
                    timings.append(monotonic() - update_start)
                if now - heartbeat >= 40:
                    elapsed = now - started
                    eta = elapsed * (total - updated) / (updated - start_update)
                    print(f"fold {args.fold}: {updated}/{total} updates, elapsed {elapsed:.0f}s, "
                          f"projected remaining {eta / 60:.1f}m", flush=True)
                    heartbeat = now
            training_seconds = monotonic() - block_start
            value = float(train_loss / checks)
            if not math.isfinite(value) or (not legacy_smoothing and not -1e-6 <= value <= 1.0 + 1e-6):
                raise RuntimeError(f"Invalid mean Dice loss {value:.6g} at update {updated}")
            validation_start = monotonic()
            predicted_voxels = {} if server_recipe is not None else None
            scores = validate(model, args.cache, manifest, validation, patch, device,
                              load_volume=load_volume, predicted_voxels=predicted_voxels)
            validation_seconds = monotonic() - validation_start
            mean = float(np.mean(list(scores.values())))
            previous = best
            if best is None or mean > best["dice"]:
                path = destination / f"best-{updated:05}.pt"
                atomic_write(path, lambda handle: torch.save(model.state_dict(), handle))
                best = {"step": updated, "weights": path.name, "sha256": digest(path), "dice": mean}
            peak = torch.cuda.max_memory_allocated(device) if gpu else 0
            reserved = torch.cuda.max_memory_reserved(device) if gpu else 0
            row = {
                "update": updated, "training_loss": value, "validation_dice": mean, "validation_loss": 1 - mean,
                "validation_dice_by_case": scores, "selected": best, "seconds": monotonic() - block_start,
                "training_seconds": training_seconds, "validation_seconds": validation_seconds,
                "peak_allocated_bytes": peak, "peak_reserved_bytes": reserved, "amp_skipped_attempts": scale_retries,
            }
            if predicted_voxels is not None:
                row["validation_pancreas_voxels_by_case"] = predicted_voxels
            save_state(resume, model, optimizer, scheduler, scaler, best, identity, row)
            rows = history(destination, row)
            if previous is not None and best != previous:
                (destination / previous["weights"]).unlink(missing_ok=True)
            elapsed = monotonic() - block_start
            estimated_block = elapsed
            print(f"fold {args.fold}: {updated}/{total} | val Dice {mean:.5f} | block {elapsed:.1f}s | "
                  f"peak allocated/reserved {peak / GIB:.2f}/{reserved / GIB:.2f} GiB | "
                  f"projected remaining {(total - updated) / checks * elapsed / 60:.1f}m", flush=True)
            if memory_limit is not None and reserved > memory_limit:
                raise RuntimeError(f"Peak reserved VRAM {reserved / GIB:.2f} GiB exceeds 70% of card capacity "
                                   f"({memory_limit / GIB:.2f} GiB); review T4 settings before continuing")
    if probe:
        if best is None:
            raise RuntimeError("Session deadline reached before the probe")
        reconstructed = checkpoint_loader(resume)
        if reconstructed["spec"] != identity:
            raise RuntimeError("Probe resume identity mismatch")
        model.load_state_dict(reconstructed["model"], strict=True)
        optimizer.state.clear()
        optimizer.load_state_dict(reconstructed["optimizer"])
        scheduler.load_state_dict(reconstructed["scheduler"])
        scaler.load_state_dict(reconstructed["scaler"])
        del reconstructed
        seconds_per_step = (sum(timings[1:]) / len(timings[1:]) if len(timings) > 1
                            else rows[-1]["training_seconds"] / checks)
        if gpu:
            peak = torch.cuda.max_memory_allocated(device)
            reserved = torch.cuda.max_memory_reserved(device)
            if memory_limit is not None and reserved > memory_limit:
                raise RuntimeError("Checkpoint reload exceeded the T4 probe VRAM headroom")
        report = {
            **details, "seconds_per_update": seconds_per_step,
            "largest_inner_validation_case": validation[0], "seconds_per_validation_volume": validation_seconds,
            "seconds_checkpoint_io": max(0, elapsed - training_seconds - validation_seconds),
            "trial_updates": total, "peak_allocated_bytes": peak, "peak_reserved_bytes": reserved,
        }
        write_json(destination / "probe.json", report)
        # The probe exercises writing and loading these paths. Its weights must never enter the training release.
        for path in destination.glob("*.pt"):
            path.unlink()
        summarize(destination, best, rows, "probe complete")
    else:
        status = "complete" if updated == total else "paused"
        summarize(destination, best, rows, status)
        if updated == total:
            if best is None:
                raise RuntimeError("No validation-selected checkpoint")
            write_json(destination / "complete.json", {**identity, "updates": total, "best": best})
            resume.unlink(missing_ok=True)
        print(f"Fold {args.fold} {status} at {updated}/{total} successful Adam updates", flush=True)
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted({name for names in DATASET_MODELS.values() for name in names}), required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--third-party-root", type=Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--block-seconds", type=float, default=0.0)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--probe-updates", type=int, default=6)
    args = parser.parse_args()
    args.device = torch.device("cuda:0")
    fit(args)


if __name__ == "__main__":
    main()
