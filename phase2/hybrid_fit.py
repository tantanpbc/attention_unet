"""Run a hybrid Attention U-Net fold with its cohort's matched recipe."""

import fcntl
from hashlib import sha256
from types import SimpleNamespace

import torch

from .common import ROOT, digest, fit_dir
from .hybrid_attention import HYBRID_MODEL, hybrid_recipe
from .kaggle_fit import fit


def load_local_state(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def train_hybrid(args, cache):
    recipe = hybrid_recipe(args.dataset)
    if args.device.type != "cuda":
        raise ValueError("Use an A5000 for the matched hybrid training recipe")
    if args.probe and args.probe_updates < 2:
        raise ValueError("Use at least two probe updates to measure warmed throughput")
    sources = (
        "phase2/hybrid_fit.py", "phase2/hybrid_attention.py", "phase2/kaggle_fit.py",
        "phase2/fit.py", "phase2/data.py", "phase2/metrics.py",
        "models/networks/unet_CT_multi_att_dsv_3D.py", "models/networks/utils.py",
        "models/networks_other.py", "configs/phase2/protocol.json",
        "configs/phase2/hybrid_attention_unet.json",
    )
    source_sha = sha256("".join(digest(ROOT / path) for path in sources).encode()).hexdigest()
    job = SimpleNamespace(
        **vars(args), cache=cache, source_sha=source_sha, block_seconds=0.0, deadline=float("inf"),
    )
    run_root = args.run_root / "probe" if args.probe else args.run_root
    destination = fit_dir(run_root, args.dataset, HYBRID_MODEL, args.fold)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(job, checkpoint_loader=load_local_state, server_recipe=recipe)
