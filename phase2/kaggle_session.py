"""Stage a frozen Phase 2 cache and schedule independent Kaggle T4 fits."""

import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import monotonic, sleep
from zipfile import ZIP_STORED, ZipFile

from .common import ROOT, digest, fit_dir, read_json, write_json
from .kaggle_data import DATASET_MODELS, copy_hash, data_marker, stage_dataset, stage_files, verified_index, window_tiles


RESUME_NAME = "resume-index.json"
RESUME_FILES = re.compile(r"fold-([0-4])--(resume\.pt|best-[0-9]{5}\.pt|train\.jsonl)")


def resume_marker(model, dataset="nih"):
    return f"phase2_{dataset.replace('-', '_')}_resume_{model}.json"


def resume_archive(model, dataset):
    return f"phase2-{dataset}-{model}-resume.zip"


def make_resume_index(staging, model, folds, cache_sha, source_sha, *, dataset="nih"):
    files = {}
    for fold in folds:
        directory = fit_dir(staging / "runs", dataset, model, fold)
        resume = directory / "resume.pt"
        if directory.joinpath("complete.json").exists() or not resume.exists():
            continue
        log = directory / "train.jsonl"
        for path in (resume, log, *sorted(directory.glob("best-*.pt"))):
            if path.is_file():
                name = f"fold-{fold}--{path.name}"
                files[name] = {
                    "archive_path": str(path.relative_to(staging)),
                    "sha256": digest(path),
                    "bytes": path.stat().st_size,
                }
    if files:
        index = {"version": 1, "model": model, "cache_sha256": cache_sha,
                 "source_sha256": source_sha, "files": files}
        if dataset != "nih":
            index["dataset"] = dataset
        write_json(staging / RESUME_NAME, index)


def export_resume(results, output):
    with ZipFile(results) as archive:
        if RESUME_NAME not in archive.namelist():
            raise ValueError("Results ZIP has no incomplete fold with a saved checkpoint")
        index = json.loads(archive.read(RESUME_NAME))
        model, dataset = index["model"], index.get("dataset", "nih")
        archive_name = resume_archive(model, dataset)
        if model not in DATASET_MODELS.get(dataset, ()) or output.name != archive_name or output.exists():
            raise ValueError(f"Choose a new output path named {archive_name} for a supported model and dataset")
        files = index["files"]
        flat = {name: {key: info[key] for key in ("sha256", "bytes")} for name, info in files.items()}
        marker = json.dumps({**index, "files": flat}, sort_keys=True, indent=2).encode()
        if shutil.disk_usage(output.parent).free < sum(info["bytes"] for info in flat.values()) + 256 * 1024**2:
            raise OSError("Insufficient space for the continuation archive")
        with output.open("xb") as output_handle:
            try:
                with ZipFile(output_handle, "w", compression=ZIP_STORED) as target:
                    target.writestr(resume_marker(model, dataset), marker)
                    for name, info in files.items():
                        if not RESUME_FILES.fullmatch(name):
                            raise ValueError(f"Invalid continuation entry {name}")
                        with archive.open(info["archive_path"]) as source, target.open(name, "w") as dst:
                            if copy_hash(source, dst) != flat[name]:
                                raise ValueError(f"Checksum or size mismatch for {name}")
            except BaseException:
                output.unlink()
                raise
    print(f"{output} | RESUME_MANIFEST_SHA256 = {hashlib.sha256(marker).hexdigest()}")


def stage_resume(input_root, staging, config):
    expected_sha = config["resume_sha"]
    if not expected_sha:
        return set()
    model, dataset = config["model"], config.get("dataset", "nih")
    container, index, raw = verified_index(input_root, resume_marker(model, dataset),
                                           resume_archive(model, dataset).removesuffix(".zip"), expected_sha)
    if (index["version"], index.get("dataset", "nih"), index["model"], index["cache_sha256"], index["source_sha256"]) != (
        1, dataset, model, config["cache_sha"], config["source_sha"]
    ):
        raise ValueError("Continuation archive uses a different dataset, model, cache, or code bundle")
    files = {}
    for name, info in index["files"].items():
        match = RESUME_FILES.fullmatch(name)
        if not match or not re.fullmatch(r"[0-9a-f]{64}", info["sha256"]) or not isinstance(info["bytes"], int):
            raise ValueError(f"Invalid continuation manifest entry {name}")
        fold = int(match[1])
        if fold in config["folds"]:
            files[name] = info
    folds = {int(name[5]) for name in files}
    if not folds or any(f"fold-{fold}--resume.pt" not in files or not
                        any(name.startswith(f"fold-{fold}--best-") for name in files) for fold in folds):
        raise ValueError("Continuation input has no valid resume and selected weights for the requested folds")
    incoming = staging / ".incoming"
    incoming.mkdir()
    stage_files(container, incoming, files, "Resume checkpoints")
    for name in files:
        match = RESUME_FILES.fullmatch(name)
        folder = fit_dir(staging / "runs", dataset, model, int(match[1]))
        folder.mkdir(parents=True, exist_ok=True)
        (incoming / name).rename(folder / match[2])
    incoming.rmdir()
    (staging / "resume-input.json").write_bytes(raw)
    return folds


def print_tail(worker):
    with worker["path"].open() as handle:
        handle.seek(worker["position"])
        for line in handle:
            print(f"gpu{worker['gpu']} | {line.rstrip()}", flush=True)
        worker["position"] = handle.tell()


def queue_workers(folds, staging, cache, config, deadline, probe=False, estimates=(0, 0)):
    """Schedule variable-duration tasks without a barrier or fixed rank-to-fold split."""
    jobs = deque(folds)
    visible = [part.strip() for part in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")]
    if len(visible) != 2 or "" in visible or len(set(visible)) != 2:
        raise RuntimeError("The Kaggle session must expose two distinct CUDA devices.")
    running = {}
    last_status = start = monotonic()

    def launch(gpu, fold):
        logs = staging / "logs"
        logs.mkdir(exist_ok=True)
        name = f"{'probe' if probe else 'train'}-gpu{gpu}-fold{fold}.log"
        run_root = staging / f"gpu{gpu}" if probe else staging / "runs"
        args = [
            sys.executable, "-u", "-m", "phase2.kaggle_fit", "--model", config["model"],
            "--fold", str(fold), "--cache", str(cache), "--run-root", str(run_root),
            "--third-party-root", str(ROOT / "third_party"), "--source-sha", config["source_sha"],
            "--deadline", str(deadline), "--block-seconds", str(estimates[gpu]),
        ]
        if probe:
            args.append("--probe")
        path = logs / name
        with path.open("w") as log:
            process = subprocess.Popen(
                args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": visible[gpu], "OMP_NUM_THREADS": "1",
                     "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"},
            )
        running[gpu] = {"process": process, "gpu": gpu, "path": path, "position": 0, "fold": fold}
        print(f"gpu{gpu} | started {'probe' if probe else 'training'} for fold {fold}", flush=True)

    try:
        while running or jobs:
            if monotonic() >= deadline:
                print("Session training deadline reached. Packaging the last finished validation checkpoints.",
                      flush=True)
                break
            for gpu, worker in list(running.items()):
                print_tail(worker)
                status = worker["process"].poll()
                if status is not None:
                    print_tail(worker)
                    del running[gpu]
                    if status:
                        raise RuntimeError(f"{worker['path'].name} failed ({status}). See the attached logs.")
            for gpu in (0, 1):
                if jobs and gpu not in running and monotonic() + estimates[gpu] * 1.20 < deadline:
                    launch(gpu, jobs.popleft())
            if not running:
                break
            if monotonic() - last_status >= 45:
                elapsed = monotonic() - start
                for worker in running.values():
                    print(f"gpu{worker['gpu']} | fold {worker['fold']} active for this wave, "
                          f"elapsed {elapsed:.0f}s, queued {len(jobs)}", flush=True)
                last_status = monotonic()
            sleep(.5)
    finally:
        for worker in running.values():
            if worker["process"].poll() is None:
                worker["process"].terminate()
        for worker in running.values():
            try:
                worker["process"].wait(timeout=8)
            except subprocess.TimeoutExpired:
                worker["process"].kill()
                worker["process"].wait()
            print_tail(worker)


def run(staging, input_root, config, deadline, zip_results):
    protocol = read_json(ROOT / "configs/phase2/protocol.json")
    folds = config["folds"]
    model, dataset = config["model"], config.get("dataset", "nih")
    if model not in DATASET_MODELS.get(dataset, ()):
        raise ValueError(f"{model} is outside the Kaggle model set for {dataset}")
    cache = staging / ".cache"
    manifest = stage_dataset(input_root, cache, config["cache_sha"], folds, dataset)
    shutil.copyfile(cache / "manifest.json", staging / f"{dataset}-manifest.json")
    shutil.copyfile(cache / data_marker(dataset), staging / f"{dataset}-upload-manifest.json")
    resumed = stage_resume(input_root, staging, config) if config["mode"] == "train" else set()

    try:
        probe_folds = [folds[0], folds[-1]]
        queue_workers(probe_folds, staging, cache, config, min(deadline, monotonic() + 20 * 60), probe=True)
        probes = [fit_dir(staging / f"gpu{gpu}" / "probe", dataset, model, fold) / "probe.json"
                  for gpu, fold in enumerate(probe_folds)]
        if not all(path.is_file() for path in probes):
            raise RuntimeError("Probe did not finish on both T4s")
        measured = [read_json(path) for path in probes]
        shapes = manifest["case_provenance"]
        patch = protocol["patch_hwd"]
        validation_tiles = {
            split["fold"]: sum(window_tiles(shapes[case]["shape_hwd"], patch) for case in split["validation"])
            for split in manifest["folds"] if split["fold"] in folds
        }
        if dataset == "amos-mri":
            factors = [
                max(validation_tiles.values()) / window_tiles(shapes[row["largest_inner_validation_case"]]["shape_hwd"], patch)
                for row in measured
            ]
            estimation = "Warmed updates plus measured tile time scaled to the largest assigned inner fold"
        else:
            factors = [len(manifest["folds"][fold]["validation"]) for fold in probe_folds]
            estimation = "Warmed updates plus validation count times the largest probe validation volume"
        estimates = [
            protocol["validation_every"] * row["seconds_per_update"]
            + factor * row["seconds_per_validation_volume"] + row["seconds_checkpoint_io"]
            for row, factor in zip(measured, factors)
        ]
        toy_archive = staging / ".probe.zip"
        zip_results(staging / "gpu0", toy_archive)
        with ZipFile(toy_archive) as checked:
            if checked.testzip() is not None or not any(name.endswith("/probe.json") for name in checked.namelist()):
                raise RuntimeError("Could not verify the probe ZIP")
        toy_archive.unlink()
        checks = protocol["updates"] // protocol["validation_every"]
        timeline = [{"gpu": gpu, "estimated_seconds_per_block": seconds,
                     "estimated_hours_per_fresh_fold": checks * seconds / 3600}
                    for gpu, seconds in enumerate(estimates)]
        write_json(staging / "timing.json", {
            "per_gpu": timeline, "estimation": estimation,
            "session_remaining_seconds": max(0, deadline - monotonic()), "folds": folds,
            "inner_validation_tiles_by_fold": validation_tiles,
        })
        for row in timeline:
            print(f"gpu{row['gpu']} | estimated {row['estimated_hours_per_fresh_fold']:.2f} h per fresh fold; "
                  f"validation block {row['estimated_seconds_per_block']:.1f}s", flush=True)
        if config["mode"] == "train":
            ordered = sorted(folds, key=lambda fold: (fold in resumed, validation_tiles[fold]), reverse=True)
            if monotonic() + max(estimates) * 1.20 >= deadline:
                raise RuntimeError("Session cannot fit a full block of 280 updates and validation after the probe")
            if max(estimates) * checks * 1.20 > deadline - monotonic():
                print("A complete fit may span sessions. The training budget remains 28,000 updates per fold.",
                      flush=True)
            print(f"Training queue (fold IDs): {ordered}", flush=True)
            queue_workers(ordered, staging, cache, config, deadline, estimates=estimates)
            completed, paused, pending = [], [], []
            for fold in folds:
                path = fit_dir(staging / "runs", dataset, model, fold)
                if (path / "complete.json").exists():
                    completed.append(fold)
                elif (path / "resume.pt").exists():
                    paused.append(fold)
                else:
                    pending.append(fold)
            write_json(staging / "run-status.json", {
                "complete_folds": completed, "paused_folds": paused, "unstarted_folds": pending,
            })
            print(f"Completed {completed}; resumable {paused}; no saved updates {pending}", flush=True)
    finally:
        make_resume_index(staging, model, folds, config["cache_sha"], config["source_sha"], dataset=dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a flat continuation input from a Kaggle results ZIP")
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    export_resume(options.results, options.output)
