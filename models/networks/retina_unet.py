"""Attention U-Net with a 3D center–surround encoder block."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.networks_other import init_weights

from .unet_CT_multi_att_dsv_3D import unet_CT_multi_att_dsv_3D


def _center_surround_kernel():
    """Construct the k=5 spherical filter with signed masses +3 and -3."""
    radius, gamma = 2.0, 2.0 / 3.0
    sigma = (radius / gamma) * math.sqrt((1 - gamma**2) / (-6 * math.log(gamma)))
    axis = torch.arange(-2, 3, dtype=torch.float64)
    square_distance = axis.square()
    square_distance = (
        square_distance[:, None, None]
        + square_distance[None, :, None]
        + square_distance[None, None, :]
    )
    narrow = torch.exp(-square_distance / (2 * (gamma * sigma)**2)) / gamma**3
    wide = torch.exp(-square_distance / (2 * sigma**2))
    center = narrow > wide
    masses = torch.stack((
        torch.stack((narrow[center].sum(), wide[center].sum())),
        torch.stack((narrow[~center].sum(), wide[~center].sum())),
    ))
    target = masses.new_tensor([3.0, -3.0])
    narrow_weight, wide_weight = torch.linalg.solve(masses, target)
    return (narrow_weight * narrow + wide_weight * wide).reshape(1, 1, 5, 5, 5).float()


class _PoolAndSurround(nn.Module):
    def __init__(self, pool):
        super().__init__()
        self.pool = pool
        self.register_buffer("kernel", _center_surround_kernel())

    def forward(self, features):
        # The same kernel weights apply to every input and output channel.
        # One convolution on the channel sum gives both branches their response.
        channel_sum = features.sum(dim=1, keepdim=True)
        response = F.conv3d(channel_sum, self.kernel, stride=2, padding=2)
        pooled = self.pool(features)
        # Padded strided convolution rounds up on odd axes while pooling rounds down.
        height, width, depth = pooled.shape[-3:]
        return pooled, response[..., :height, :width, :depth]


class _RetinaEncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, is_batchnorm):
        super().__init__()
        if out_channels < 2:
            raise ValueError("The retina_unet encoder requires at least one channel per branch")
        on_channels = out_channels // 2
        off_channels = out_channels - on_channels

        def conv(source, target):
            layers = [nn.Conv3d(source, target, kernel_size=3, padding=1)]
            if is_batchnorm:
                layers.append(nn.BatchNorm3d(target))
            layers.append(nn.ReLU(inplace=True))
            return nn.Sequential(*layers)

        # Create all convolutions before reinitializing them to preserve the
        # benchmark's seeded initialization order and checkpoint keys.
        self.conv1 = conv(in_channels, on_channels)
        self.conv2 = conv(in_channels, off_channels)
        self.conv3 = conv(on_channels, on_channels)
        self.conv4 = conv(off_channels, off_channels)
        for branch_layer in self.children():
            init_weights(branch_layer, init_type="kaiming")

    def forward(self, inputs):
        pooled, response = inputs
        on = self.conv3(response.relu() + self.conv1(pooled))
        off = self.conv4((-response).relu() + self.conv2(pooled))
        return torch.cat((on, off), dim=1)


class RetinaUNet(unet_CT_multi_att_dsv_3D):
    """Add a 3D center–surround block to the second encoder stage of Attention U-Net."""

    def __init__(self, feature_scale=4, n_classes=21, is_deconv=True, in_channels=3,
                 nonlocal_mode="concatenation", attention_dsample=(2, 2, 2), is_batchnorm=True):
        super().__init__(feature_scale=feature_scale, n_classes=n_classes, is_deconv=is_deconv,
                         in_channels=in_channels, nonlocal_mode=nonlocal_mode,
                         attention_dsample=attention_dsample, is_batchnorm=is_batchnorm)
        projection = self.conv2.conv1[0]
        self.maxpool1 = _PoolAndSurround(self.maxpool1)
        self.conv2 = _RetinaEncoderBlock(projection.in_channels, projection.out_channels, is_batchnorm)
