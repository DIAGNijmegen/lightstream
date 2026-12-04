"""Streaming reducer regressions for shared masks and NHW attention maps."""
import copy

import pytest
import torch
from torch import nn

from lightstream.core.reducers import AdditiveReducer, AttentionGeMReducer, FusedAttentionGeMReducer
from lightstream.core.scnn.scnn import StreamingCNN


class NHWAttentionHead(nn.Module):
    def __init__(self, fused):
        super().__init__()
        self.values = nn.Conv2d(3, 2, 1, dtype=torch.float64)
        self.attention = nn.Conv2d(3, 1, 1, dtype=torch.float64)
        self.reducer = (FusedAttentionGeMReducer(r_init=2, mask_resize=True) if fused
                        else AttentionGeMReducer(r_init=2, mask_resize=True))
        self.fused = fused

    def forward(self, image, mask=None):
        values = torch.nn.functional.softplus(self.values(image))
        attention = self.attention(image)[:, 0]
        if self.fused:
            return self.reducer(values, values, values, attention, attention, attention, mask=mask)
        return self.reducer(values, attention, mask=mask)


class RankSensitiveReducer(AdditiveReducer):
    def compute_tile_statistics(self, values, attention, *, valid_mask=None):
        assert attention.ndim == 4 and attention.shape[1] == 1
        weights = torch.where(valid_mask, attention.sigmoid(), 0)
        return (values * weights).sum((-2, -1), keepdim=True), weights.sum((-2, -1), keepdim=True)

    def compute_image_result(self, value_sum, weight_sum):
        return value_sum / weight_sum.clamp_min(1e-12)


def test_custom_reducer_receives_same_rank_in_eager_and_tiled_execution():
    reference = NHWAttentionHead(False)
    reference.reducer = RankSensitiveReducer()
    model = copy.deepcopy(reference)
    image = torch.randn(2, 3, 5, 7, dtype=torch.float64)
    expected = reference(image)
    streamed = StreamingCNN(model, tile_shape=(2, 3, 4, 4), deterministic=True,
                            saliency=False, copy_to_gpu=False, statistics_on_cpu=False,
                            normalize_on_gpu=False)
    torch.testing.assert_close(streamed(image), expected, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("resize_mask", [False, True])
def test_nhw_attention_and_shared_hw_mask_match_tiled_execution(fused, resize_mask):
    torch.manual_seed(192)
    reference = NHWAttentionHead(fused)
    model = copy.deepcopy(reference)
    image = torch.randn(2, 3, 5, 7, dtype=torch.float64)
    mask_shape = (3, 4) if resize_mask else (5, 7)
    mask = torch.arange(mask_shape[0] * mask_shape[1]).reshape(mask_shape) % 3 != 0
    upstream = torch.randn(2, 2, 1, 1, dtype=torch.float64)
    expected = reference(image, mask=mask)
    expected.backward(upstream)
    streamed = StreamingCNN(model, tile_shape=(2, 3, 4, 4), deterministic=True,
                            saliency=False, copy_to_gpu=False, statistics_on_cpu=False,
                            normalize_on_gpu=False)
    actual = streamed(image, mask=mask)
    torch.testing.assert_close(actual, expected.detach(), rtol=1e-9, atol=1e-11)
    streamed.backward(image, upstream, mask=mask)
    for name, parameter in reference.named_parameters():
        torch.testing.assert_close(dict(model.named_parameters())[name].grad, parameter.grad,
                                   rtol=1e-8, atol=1e-10)
