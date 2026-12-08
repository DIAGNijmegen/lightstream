"""Plain PyTorch TestNet backbone builders."""
import torch
import torch.nn as nn
from lightstream.core.layers.layer_norm import ChannelLayerNorm
from torch import Tensor
from lightstream.core.reducers import SoftmaxAttentionReducer


class GatedAttention(nn.Module):
    """Convolutional implementation of Gated Attention compatible with streaming."""

    def __init__(self, in_channels: int, hidden_channels: int, n_classes: int, scale_factor: int=1):
        super(GatedAttention, self).__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = n_classes
        self.sigmoid = nn.Sigmoid()

        self.sigmoid_branch = nn.Sequential(*[nn.Conv2d(in_channels, hidden_channels, kernel_size=1), nn.Sigmoid()])
        self.tanh_branch = nn.Sequential(*[nn.Conv2d(in_channels, hidden_channels, kernel_size=1), nn.Tanh()])

        self.att_logits = nn.Conv2d(hidden_channels, n_classes, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        sigmoid_att = self.sigmoid_branch(x)
        tanh_att = self.tanh_branch(x)

        dot_product = sigmoid_att * tanh_att

        att_logits = self.att_logits(dot_product)
        return att_logits

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.att_net = GatedAttention(16,16,1)
        self.classifier = nn.Conv2d(16, 1, kernel_size=1)
        self.reducer = SoftmaxAttentionReducer(accumulator_dtype=None, mask_resize=True, stopgrad_attention=True)
    def forward(self, x):
        att = self.att_net(x)
        logits = self.classifier(x)
        return self.reducer(logits, att)

def testnet() -> nn.Module:
    """Build the classification TestNet backbone as a plain PyTorch module."""
    padding = 0
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=padding), nn.ReLU(),
        ChannelLayerNorm(16),
        nn.Conv2d(16, 16, kernel_size=3, padding=padding), nn.ReLU(),
        ChannelLayerNorm(16),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 16, kernel_size=3, padding=padding), nn.ReLU(),
        ChannelLayerNorm(16),
        nn.Conv2d(16, 16, kernel_size=3, padding=padding), nn.ReLU(),
        ChannelLayerNorm(16),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 16, kernel_size=3, padding=padding), nn.ReLU(),
        ChannelLayerNorm(16),
        nn.Conv2d(16, 16, kernel_size=3, padding=padding), nn.ReLU(),
        ChannelLayerNorm(16),
        nn.MaxPool2d(2),
        Head(),
    )
