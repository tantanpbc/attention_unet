"""Run environment and checkpoint checks using synthetic inputs."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .common import ROOT, read_json
from .data import normalize_volume, random_training_patch
from .fit import configure, make_model, save_state, training_step
from .metrics import predict_volume, segmentation_metrics
from .models import DEFAULT_THIRD_PARTY_ROOT, MODEL_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"))
    parser.add_argument("--third-party-root", type=Path, default=DEFAULT_THIRD_PARTY_ROOT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    protocol = read_json(ROOT / "configs/phase2/protocol.json")
    configure(protocol, args.device)

    volume = np.zeros((8, 8, 8), dtype=np.float32)
    volume[2:-2, 2:-2, 2:-2] = np.arange(1, 65).reshape(4, 4, 4)
    normalized = normalize_volume(volume, "mri")
    assert np.all(normalized[volume == 0] == 0)
    assert abs(normalized[volume != 0].mean()) < 1e-6
    assert abs(normalized[volume != 0].std() - 1) < 1e-6
    mask = (volume > 25).astype(np.uint8)
    for modality in ("ct", "mri"):
        image, label = random_training_patch(volume, mask, np.random.default_rng(42), modality, patch_size=(8, 8, 8))
        assert image.shape == label.shape == volume.shape and np.isfinite(image).all()
    assert segmentation_metrics(mask, mask, 2)[1]["dice"] == 1.0
    print("CT/MRI normalization, augmentation and segmentation metrics passed")

    shape = (32, 32, 64)
    image = torch.randn(1, 1, *shape, device=args.device)
    for name in MODEL_NAMES:
        for classes in (2, 4):
            model = make_model(name, classes, protocol, args).eval()
            with torch.inference_mode():
                result = model(image)
            assert result.shape == (1, classes, *shape) and result.isfinite().all(), name
            del result, model
        print(f"{name}: binary and four-class output checks passed")

    model = make_model("unet", 2, protocol, args)
    optimizer = torch.optim.Adam(model.parameters(), **protocol["optimizer"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, protocol["lr_step"], protocol["lr_decay"])
    labels = (image[:, 0] > 0).to(torch.uint8)
    loss = training_step(model, image, labels, optimizer)
    scheduler.step()
    sample = np.zeros(shape, dtype=np.float32)
    expected = predict_volume([model], sample, args.device, shape)
    with TemporaryDirectory(prefix="phase2-smoke-") as directory:
        path = Path(directory) / "resume.pt"
        save_state(path, model, optimizer, scheduler, 1, None, {"synthetic": True})
        state = torch.load(path, weights_only=True, map_location="cpu")
        reloaded = make_model("unet", 2, protocol, args)
        reloaded.load_state_dict(state["model"], strict=True)
        fresh_optimizer = torch.optim.Adam(reloaded.parameters(), **protocol["optimizer"])
        fresh_optimizer.load_state_dict(state["optimizer"])
        fresh_scheduler = torch.optim.lr_scheduler.StepLR(fresh_optimizer, protocol["lr_step"], protocol["lr_decay"])
        fresh_scheduler.load_state_dict(state["scheduler"])
        assert state["step"] == fresh_scheduler.last_epoch == 1 and fresh_optimizer.state
        np.testing.assert_array_equal(expected, predict_volume([reloaded], sample, args.device, shape))
    print(f"Synthetic update and checkpoint reload passed on {args.device}. Loss {loss:.5f}")


if __name__ == "__main__":
    main()
