"""Exercise the legacy square-cache API with data-only bound calls."""

from types import SimpleNamespace

import pytest

from lightstream.core import defaults
from lightstream.core.analytical_geometry import backward, binding, tracer
from lightstream.core.analytical_geometry.backward import graph_cache, minimum_square_tile
from lightstream.core.analytical_geometry.forward import ForwardCall
from lightstream.core.analytical_geometry.operators.base import Operand
from lightstream.core.analytical_geometry.operators.spatial.convolution import ConvolutionGeometry
from lightstream.core.geometry import Lost
from lightstream.core.registry import OperatorRegistration


pytestmark = pytest.mark.cpu_safe


def _legacy_graph(monkeypatch, kernel):
    """Keep the real requirement calculation between symbolic and cache boundaries."""
    trace = SimpleNamespace(graph=object())
    registry = object()
    resolved = SimpleNamespace(image="image", heads=("result",), paths=("mask",),
                               head_groups=((0,),))
    config = SimpleNamespace(kernel_size=kernel, stride=(2, 3), padding=0,
                             padding_mode="zeros", dilation=1)
    registration = OperatorRegistration("module", "conv", ConvolutionGeometry())
    call = ForwardCall("result", "conv", (Operand("image"),), (), ("image",), config, registration)

    def resolve(graph, operators):
        assert graph is trace.graph and operators is registry
        return resolved

    def bind(result):
        assert result is resolved
        return (call,)

    cache = {
        "required_input_alignment": (2, 3),
        "tile_output_shapes": [(1, 1, 5, 1)],
        "output_metadata": [{"path": "mask"}],
        "output_stride_per_output": [(1, 2, 3)],
        "tile_output_lost_all": [Lost(0, 0, 0, 0)],
    }
    sizes = []

    def materialize(source, height, width, channels, *, report):
        assert source is trace and report is None
        sizes.append((height, width, channels))
        return cache

    monkeypatch.setattr(defaults, "production_registry", lambda: registry)
    monkeypatch.setattr(tracer, "trace_calls", resolve)
    monkeypatch.setattr(binding, "bind_calls", bind)
    monkeypatch.setattr(backward, "graph_cache", materialize)
    return trace, cache, sizes


@pytest.mark.parametrize("initial_size", [1, 10**9])
def test_legacy_minimum_rounds_rectangular_bounds_once_and_explains_width(monkeypatch, initial_size):
    # A single valid window needs 3 x 11 pixels. Common square sides are
    # multiples of lcm(2, 3) = 6, so the first fitting square is 12 x 12.
    trace, cache, sizes = _legacy_graph(monkeypatch, (3, 11))
    minimum, selected, blocker = minimum_square_tile(trace, initial_size, channels=7)
    assert minimum == 12
    assert selected is cache
    assert sizes == [(12, 12, 7)]
    assert "mask (result)" in blocker
    assert "width 6 requires at least 11" in blocker


def test_first_aligned_square_has_no_predecessor(monkeypatch):
    trace, cache, sizes = _legacy_graph(monkeypatch, 1)
    assert minimum_square_tile(trace, 13) == (6, cache, None)
    assert sizes == [(6, 6, 3)]


def test_reporting_reuses_the_minimum_cache_and_shows_predecessor(monkeypatch):
    trace, cache, sizes = _legacy_graph(monkeypatch, (3, 11))
    lines = []
    assert graph_cache(trace, 12, 12, report=lines.append) is cache
    assert sizes == [(12, 12, 3)]
    assert any("12×12" in line and "2×3" in line for line in lines)
    assert any("6×6" in line and "width 6 requires at least 11" in line for line in lines)


def test_legacy_validation_and_provider_errors_precede_cache_creation(monkeypatch):
    trace, _, sizes = _legacy_graph(monkeypatch, 0)
    with pytest.raises(ValueError, match="positive"):
        minimum_square_tile(trace, 0)
    with pytest.raises(ValueError, match="kernel"):
        minimum_square_tile(trace, 64)
    assert sizes == []
