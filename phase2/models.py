"""Phase 2 model adapters for volumes with axes B, C, H, W, D."""

from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import torch
from torch import nn


MODEL_NAMES = ("unet", "attention_unet", "mednext", "segmate", "swin_unetr")
DEFAULT_THIRD_PARTY_ROOT = Path(__file__).resolve().parents[1] / "third_party"


def _checkout(root, name, source_file):
    folder = (root / name).resolve()
    if not (folder / source_file).is_file():
        raise FileNotFoundError(
            f"{name} sources are missing from {folder}. Run scripts/bootstrap_models.py."
        )
    return folder


def _import_package(folder, package, module):
    # Each external source supplies its package; restore the application import path afterward.
    sys.path.insert(0, str(folder))
    try:
        package_module = import_module(package)
        if not Path(package_module.__file__).resolve().is_relative_to(folder):
            raise ImportError(f"{package} is already loaded from outside the pinned checkout {folder}")
        return import_module(module)
    finally:
        sys.path.remove(str(folder))


class SegMateSlices(nn.Module):
    """Use three adjacent input slices per prediction, as in the SegMate 2.5D wrapper."""

    def __init__(self, backbone, num_classes, slice_batch_size):
        super().__init__()
        if slice_batch_size < 1:
            raise ValueError("slice_batch_size must be positive")
        # The published SegMate evaluation wrapper fuses three axial slices into one.
        self.fusion = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self.model = backbone
        self.num_classes = num_classes
        self.slice_batch_size = slice_batch_size

    def _predict_slices(self, triplets):
        logits, _, _ = self.model(self.fusion(triplets))
        return logits

    def forward_center(self, volume):
        """Predict B,C,H,W,1 from B,1,H,W,3 for the training step."""
        if volume.ndim != 5 or volume.shape[1] != 1 or volume.shape[-1] != 3:
            raise ValueError("SegMate center train input must have shape B,1,H,W,3")
        triplets = volume[:, 0].permute(0, 3, 1, 2).contiguous()
        return self._predict_slices(triplets).unsqueeze(-1)

    def forward(self, volume):
        """Stack center predictions in volume order, repeating the edge slices."""
        if volume.ndim != 5 or volume.shape[1] != 1 or volume.shape[-1] < 1:
            raise ValueError("SegMate volume input must have shape B,1,H,W,D with D >= 1")
        batch, _, height, width, depth = volume.shape
        axial = volume[:, 0]
        padded = torch.cat((axial[..., :1], axial, axial[..., -1:]), dim=-1)
        triplets = padded.unfold(-1, 3, 1).permute(0, 3, 4, 1, 2).reshape(-1, 3, height, width)
        logits = torch.cat([self._predict_slices(part) for part in triplets.split(self.slice_batch_size)])
        return logits.reshape(batch, depth, self.num_classes, height, width).permute(0, 2, 3, 4, 1)


def build_model(name, num_classes, *, third_party_root=None, slice_batch_size=8):
    """Construct a fresh model and return full-resolution segmentation logits on forward."""
    if num_classes < 2:
        raise ValueError("Segmentation requires at least two classes")
    if name in ("unet", "attention_unet", "same_width", "multi_gate"):
        from models.networks import get_network

        registry_name = (
            "unet_ct_dsv" if name in ("unet", "same_width") else "unet_ct_multi_att_dsv"
        )
        return get_network(
            registry_name, n_classes=num_classes, in_channels=1, feature_scale=4, tensor_dim="3D",
            nonlocal_mode="concatenation", attention_dsample=(2, 2, 2),
        )

    root = Path(third_party_root) if third_party_root is not None else DEFAULT_THIRD_PARTY_ROOT
    if name == "mednext":
        folder = _checkout(root, "MedNeXt", "nnunet_mednext/__init__.py")
        package = _import_package(folder, "nnunet_mednext", "nnunet_mednext")
        model = package.create_mednext_v1(1, num_classes, "S", kernel_size=3, deep_supervision=False)
        # Use the upstream outside-block checkpoint mode to fit the Phase 2 patch.
        # The factory's S architecture and its state dictionary stay intact.
        model.outside_block_checkpointing = True
        return model

    if name == "swin_unetr":
        folder = _checkout(root, "MONAI", "monai/networks/nets/swin_unetr.py")
        networks = _import_package(folder, "monai", "monai.networks.nets")
        return networks.SwinUNETR(
            in_channels=1, out_channels=num_classes, feature_size=24, use_checkpoint=True, spatial_dims=3,
        )

    if name == "segmate":
        relative = "models/segmate_v2.py"
        source = _checkout(root, "SegMate", relative) / relative
        # Load the architecture module directly because this checkout also has a models package.
        spec = spec_from_file_location("_phase2_upstream_segmate", source)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import the SegMate architecture from {source}")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        backbone = module.SegMate(
            num_classes=num_classes, in_channels=1, deep_supervision=False,
            encoder_name="tf_efficientnetv2_m", pretrained=False,
        )
        return SegMateSlices(backbone, num_classes, slice_batch_size)

    raise ValueError(f"Unknown Phase 2 model {name!r}. Choose from {', '.join(MODEL_NAMES)}.")
