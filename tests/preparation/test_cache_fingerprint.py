"""Symbolic-only cache identity controls."""

import pytest
from torch import nn
from torch.fx import Proxy

from lightstream.core.analytical_geometry.binding import bind_calls
from lightstream.core.analytical_geometry.cache_fingerprint import analytical_fingerprint
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import default_registry

pytestmark = pytest.mark.cpu_safe


class Symbolic(nn.Module):
    def __init__(self, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 3, stride=stride, padding=1)

    def forward(self, image):
        if not isinstance(image, Proxy):
            raise AssertionError("symbolic tracing only")
        return self.conv(image)


def key(model):
    trace = trace_calls(model, default_registry())
    return analytical_fingerprint(trace, bind_calls(trace), (16, 20), 3)


def test_fingerprint_is_data_and_changes_with_stride():
    first = key(Symbolic(1))
    assert type(first) is tuple
    assert first != key(Symbolic(2))
    assert first == key(Symbolic(1))


def test_rejects_nonpositive_tile():
    trace = trace_calls(Symbolic(), default_registry())
    with pytest.raises(ValueError, match="positive"):
        analytical_fingerprint(trace, bind_calls(trace), (0, 20), 3)
