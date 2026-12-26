"""Metadata-only reverse planning contracts."""

import pytest
from torch import nn
from torch.fx import Proxy

from lightstream.core.analytical_geometry.backward import propagate_backward
from lightstream.core.analytical_geometry.forward import plan_resolved_trace
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import default_registry
from lightstream.core.geometry import Lost

pytestmark = pytest.mark.cpu_safe


def test_fork_rejoin_unions_dependencies_and_repeated_operands():
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Conv2d(3, 3, 3, padding=1)
            self.right = nn.Identity()

        def forward(self, image):
            if not isinstance(image, Proxy):
                raise AssertionError("symbolic tracing only")
            left = self.left(image)
            right = self.right(image)
            merged = left + right
            return merged + merged

    trace = trace_calls(Network(), default_registry())
    plan, calls = plan_resolved_trace(trace, (15, 19), 3)
    heads, records, image = propagate_backward(plan, calls)
    assert heads == (Lost(1, 1, 1, 1),)
    assert image == (trace.image, Lost(0, 0, 0, 0))
    assert len(records) == 4
    assert len(records[-1][2]) == 1
    assert records[-1][2][0][0] == records[-2][0]
