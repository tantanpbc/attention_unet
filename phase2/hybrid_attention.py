"""Volumetric adaptation of Yan and Zhang's hybrid skip gate (Fig. 6)."""

import torch
from torch import nn
from torch.nn import functional as F

from models.networks.unet_CT_multi_att_dsv_3D import unet_CT_multi_att_dsv_3D
from models.networks_other import init_weights

from .common import ROOT, digest, read_json


HYBRID_MODEL = "hybrid_attention_unet"
HYBRID_CONFIG = ROOT / "configs/phase2/hybrid_attention_unet.json"
BACKBONE = ROOT / "models/networks/unet_CT_multi_att_dsv_3D.py"


def hybrid_recipe(dataset):
    """Identify the adapter, inherited backbone, and matching control recipe."""
    config = read_json(HYBRID_CONFIG)
    if dataset not in config["cohorts"]:
        raise ValueError(f"The hybrid benchmark has no training recipe for {dataset}")
    return {
        **config["cohorts"][dataset],
        "model_manifest_sha256": digest(HYBRID_CONFIG),
        "adapter_sha256": digest(ROOT / "phase2/hybrid_attention.py"),
        "backbone_sha256": digest(BACKBONE),
    }


class HybridAttentionGate(nn.Module):
    """Fuse independent spatial and channel weights from adjacent encoder scales."""

    def __init__(self, channels, context_channels):
        super().__init__()
        self.skip_projection = nn.Conv3d(channels, channels, 1)
        self.spatial_context = nn.Conv3d(context_channels, channels, 1)
        self.spatial_logits = nn.Conv3d(channels, channels, 1)
        self.channel_context = nn.Conv3d(context_channels, context_channels, 1)
        self.channel_logits = nn.Conv3d(channels + context_channels, channels, 1)
        init_weights(self, init_type="kaiming")

    def forward(self, skip, context):
        skip = self.skip_projection(skip)
        size = skip.shape[2:]
        spatial_context = F.interpolate(self.spatial_context(context), size=size, mode="trilinear",
                                        align_corners=False)
        spatial = self.spatial_logits(F.relu(skip + spatial_context)).sigmoid()

        channel_context = F.interpolate(self.channel_context(context), size=size, mode="trilinear",
                                        align_corners=False)
        # Pooling acts independently on each channel. Concatenating the
        # descriptors gives the same input as pooling the concatenated volume.
        average = torch.cat((F.adaptive_avg_pool3d(skip, 1), F.adaptive_avg_pool3d(channel_context, 1)), dim=1)
        maximum = torch.cat((F.adaptive_max_pool3d(skip, 1), F.adaptive_max_pool3d(channel_context, 1)), dim=1)
        channel = (self.channel_logits(average) + self.channel_logits(maximum)).sigmoid()
        return skip * spatial + skip * channel


class HybridAttentionUNet(unet_CT_multi_att_dsv_3D):
    """Keep the released encoder, decoder, and fused head with new skip gates."""

    def __init__(self, num_classes):
        super().__init__(feature_scale=4, n_classes=num_classes, in_channels=1)
        self.attentionblock2 = HybridAttentionGate(32, 64)
        self.attentionblock3 = HybridAttentionGate(64, 128)
        self.attentionblock4 = HybridAttentionGate(128, 256)
        del self.gating

    def forward(self, volume):
        level1 = self.conv1(volume)
        level2 = self.conv2(self.maxpool1(level1))
        level3 = self.conv3(self.maxpool2(level2))
        level4 = self.conv4(self.maxpool3(level3))
        center = self.center(self.maxpool4(level4))

        up4 = self.up_concat4(self.attentionblock4(level4, center), center)
        up3 = self.up_concat3(self.attentionblock3(level3, level4), up4)
        up2 = self.up_concat2(self.attentionblock2(level2, level3), up3)
        up1 = self.up_concat1(level1, up2)
        predictions = self.dsv1(up1), self.dsv2(up2), self.dsv3(up3), self.dsv4(up4)
        return self.final(torch.cat(predictions, dim=1))
