"""Verify analytical intersection and real replay after retiring support hooks."""

import operator

import pytest
import torch
from torch import nn

from lightstream.core.geometry import Lost
from tests.equivalence.engine_reference import compare_tiles


@pytest.mark.cuda
@pytest.mark.parametrize("operation", [operator.mul, operator.add])
@pytest.mark.parametrize("reversed_operands", [False, True])
def test_arithmetic_support_and_branch_gradients(operation, reversed_operands):
    """The common interior must include all dependencies of both operands."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for native and streamed branch gradients")

    class Fork(nn.Module):
        def __init__(self):
            super().__init__()
            self.vertical = nn.Conv2d(3, 3, (3, 1), padding=(1, 0), bias=False)
            self.horizontal = nn.Conv2d(3, 3, (1, 5), padding=(0, 2), bias=False)

        def forward(self, image):
            left, right = self.vertical(image), self.horizontal(image)
            return operation(right, left) if reversed_operands else operation(left, right)

    def verify_grid(engine, result):
        assert engine.geometry.tile_output_lost_all == [Lost(1, 2, 1, 2)]
        assert result.shape == (1, 3, 23, 27)

    torch.manual_seed(47)
    model = Fork().double().cuda().eval()
    image = torch.randn(1, 3, 23, 27, dtype=torch.float64, device="cuda")
    compare_tiles(model, image, (8, 10), check_heads=verify_grid)


@pytest.mark.cpu_safe
def test_forward_identity_is_registered_without_instrumentation(monkeypatch):
    """Keep torch's identity and its original installation boundary."""
    from lightstream import prepare_streaming

    def reject(*args, **kwargs):
        pytest.fail("identity must resolve without real tensor execution")

    identity = nn.Identity()
    monkeypatch.setattr(nn.Identity, "forward", reject)
    model = nn.Sequential(identity)
    engine = prepare_streaming(model, tile_size=6, normalize_on_gpu=False)
    assert model[0] is identity
    assert not identity._forward_hooks and not identity._backward_hooks
    assert engine.geometry.tile_output_lost_all == [Lost(0, 0, 0, 0)]
    engine.restore_analytical()
    assert model[0] is identity
