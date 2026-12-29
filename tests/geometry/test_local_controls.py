"""Hand-calculated spatial geometry controls without tensor execution."""

from types import SimpleNamespace

import pytest
from torch import nn
from torch.fx import Proxy

from lightstream.core.analytical_geometry.alignment import finalize_plan
from lightstream.core.analytical_geometry.forward import plan_resolved_trace
from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
from lightstream.core.analytical_geometry.operators.spatial.attention import NeighborhoodAttentionGeometry
from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
from lightstream.core.analytical_geometry.operators.spatial.pooling import PoolingGeometry
from lightstream.core.analytical_geometry.spatial import Spatial
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import default_registry
from lightstream.core.geometry import Lost

pytestmark = pytest.mark.cpu_safe


def test_three_convolutions_have_26_position_interior_and_step():
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Conv2d(3, 3, 3, padding=1)
            self.second = nn.Conv2d(3, 3, 3, padding=1)
            self.third = nn.Conv2d(3, 3, 3, padding=1)

        def forward(self, image):
            if not isinstance(image, Proxy):
                raise AssertionError("symbolic tracing only")
            return self.third(self.second(self.first(image)))

    trace = trace_calls(Network(), default_registry())
    bound, calls = plan_resolved_trace(trace, (32, 32), 3)
    widths = tuple(call.output.width - call.output.lost.left - call.output.lost.right
                   for call in bound.geometry.calls)
    assert widths == (30, 28, 26)
    assert tuple(call.output.lost for call in bound.geometry.calls) == (
        Lost(1, 1, 1, 1), Lost(2, 2, 2, 2), Lost(3, 3, 3, 3))
    output = bound.geometry.output_grids[0]
    assert (output.lost.top, output.height - output.lost.bottom) == (3, 29)
    assert (output.lost.left, output.width - output.lost.right) == (3, 29)
    finished, _ = finalize_plan(bound, calls, (7, 7))
    assert finished.safe_step == (26, 26)
    assert dict(finished.calls[-1].metadata)["dependency_loss"] == (3, 3, 3, 3)
    assert finished.input_dependency[1] == (0, 0, 0, 0)


def test_window_attention_and_interpolation_controls():
    grid = Spatial(12, 16, 3, (2, 2), (0, 0), Lost(0, 0, 0, 0))
    def context(config):
        return OperatorContext("local", "local_1", (Operand("x"),), (),
                               (SpatialOperand("x", grid),), config)
    pool = SimpleNamespace(kernel_size=2, stride=2, padding=0, dilation=1,
                           ceil_mode=False, return_indices=False)
    pooled = PoolingGeometry("max").forward(context(pool)).output
    assert (pooled.height, pooled.width, pooled.stride) == (6, 8, (4, 4))
    attention = NeighborhoodAttentionGeometry().forward(context(
        SimpleNamespace(kernel_size=3, dilation=1))).output
    assert attention.lost == Lost(1, 1, 1, 1)
    upsample = InterpolationGeometry().forward(context(("nearest", 2, None))).output
    assert (upsample.height, upsample.width, upsample.stride) == (24, 32, (1, 1))
    with pytest.raises(ValueError, match="dilation"):
        NeighborhoodAttentionGeometry().forward(context(SimpleNamespace(kernel_size=3, dilation=2)))
    with pytest.raises(ValueError, match="corner"):
        InterpolationGeometry().forward(context(("bilinear", 2, True)))
