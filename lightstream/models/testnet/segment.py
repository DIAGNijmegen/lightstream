"""Plain PyTorch TestNet backbone builders."""
import torch
import torch.nn as nn
from lightstream.core.layers.layer_norm import ChannelLayerNorm


def testnet_segment() -> nn.Module:
    """Build the segmentation TestNet backbone as a plain PyTorch module."""
    padding = 1
    encoder = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=padding), nn.ReLU(), ChannelLayerNorm(4),
        nn.Conv2d(4, 8, kernel_size=3, padding=padding), nn.ReLU(), ChannelLayerNorm(8),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, kernel_size=3, padding=padding), nn.ReLU(), ChannelLayerNorm(16),
        nn.Conv2d(16, 32, kernel_size=3, padding=padding), nn.ReLU(), ChannelLayerNorm(32),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=padding), nn.ReLU(), ChannelLayerNorm(64),
        nn.Conv2d(64, 64, kernel_size=3, padding=padding), nn.ReLU(), ChannelLayerNorm(64),
        nn.MaxPool2d(2),
    )
    decoder = nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(64, 64, kernel_size=3, padding=padding), nn.ReLU(),
        nn.Conv2d(64, 32, kernel_size=3, padding=padding), nn.ReLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(32, 32, kernel_size=3, padding=padding), nn.ReLU(),
        nn.Conv2d(32, 16, kernel_size=3, padding=padding), nn.ReLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(16, 16, kernel_size=3, padding=padding), nn.ReLU(),
        nn.Conv2d(16, 8, kernel_size=3, padding=padding), nn.ReLU(),
    )
    classifier = nn.Conv2d(8, 1, kernel_size=3, padding=1)
    return nn.Sequential(encoder, decoder, classifier)
