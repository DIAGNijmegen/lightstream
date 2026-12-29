"""Public sizing and cache binding on FX proxies and meta parameters only."""

import pytest
from torch import nn

from lightstream import analyze_geometry
from lightstream.core.analytical_geometry import cache
from lightstream.core.analytical_geometry.binding import bind_calls
from lightstream.core.analytical_geometry.errors import InvalidTileError
from lightstream.core.analytical_geometry.operators.spatial.convolution import ConvolutionGeometry
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import production_registry

pytestmark = pytest.mark.cpu_safe


def _model():
    return nn.Sequential(nn.Conv2d(3, 4, (3, 5), padding=(1, 2), device="meta"))


def test_repeated_rectangles_use_one_concrete_plan_each(monkeypatch):
    sizes = []
    original = cache.build_forward_plan

    def record(calls, image, size, *args):
        sizes.append(size)
        return original(calls, image, size, *args)

    monkeypatch.setattr(cache, "build_forward_plan", record)
    counts = dict.fromkeys(("tile_rule", "forward", "backward", "output_size"), 0)

    def counted(method, original):
        def record_call(*args, **kwargs):
            counts[method] += 1
            return original(*args, **kwargs)

        return record_call

    for method in counts:
        original_method = getattr(ConvolutionGeometry, method)
        monkeypatch.setattr(ConvolutionGeometry, method, counted(method, original_method))

    analysis = analyze_geometry(_model)
    assert counts == {"tile_rule": 1, "forward": 0, "backward": 0, "output_size": 0}
    assert analysis.minimum_tile_size == (3, 5)
    assert analysis.minimum_square_tile_size == 5
    assert analysis.required_input_alignment == analysis.tile_multiple == (1, 1)
    assert "height" in analysis.explain() and "width" in analysis.explain()
    with pytest.raises(InvalidTileError, match="width 4 requires at least 5"):
        analysis.for_tile((3, 4))
    assert sizes == []
    assert counts == {"tile_rule": 1, "forward": 0, "backward": 0, "output_size": 0}
    reports = []
    for size, step in [((3, 5), (1, 1)), ((80, 120), (78, 116)), (2560, (2558, 2556))]:
        encoded = analysis.for_tile(size, report=reports.append)
        assert f"safe_step {step}" in reports[-1]
        assert "crop (top, left, bottom, right) (1, 2, 1, 2)" in reports[-1]
        assert "height 2" in reports[-1] and "width 4" in reports[-1]
        assert encoded["plan"][9] == step
    assert sizes == [(3, 5), (80, 120), (2560, 2560)]
    assert len(reports) == 3
    assert counts == {"tile_rule": 1, "forward": 3, "backward": 3, "output_size": 0}


def test_public_cache_rebinds_without_forward_geometry(monkeypatch):
    reports = []
    encoded = analyze_geometry(_model()).for_tile((5, 9), report=reports.append)
    trace = trace_calls(_model(), production_registry())

    def forbid(*args, **kwargs):
        pytest.fail("warm reuse evaluated a forward grid")

    monkeypatch.setattr(cache, "build_forward_plan", forbid)
    bound = cache.decode_analytical_cache(encoded, trace, bind_calls(trace), (5, 9), 3)
    assert bound.geometry.minimum_tile_size == (3, 5)
    assert bound.geometry.safe_step == (3, 5)
    assert reports == [bound.requirements.explain(bound.geometry)]
    with pytest.raises(ValueError, match="fingerprint"):
        cache.decode_analytical_cache(encoded, trace, (), (9, 5), 3)


def test_reuse_detects_changed_kernel_configuration():
    model = _model()
    analysis = analyze_geometry(model)
    model[0].stride = (2, 1)
    with pytest.raises(ValueError, match="changed since analysis"):
        analysis.for_tile(32)


def test_validate_explicit_shapes_without_a_probe():
    analysis = analyze_geometry(nn.Sequential(nn.Identity()))
    for invalid in (False, (1,), (1, 0), (True, 1), (1, 1, 1), 1.5):
        with pytest.raises(ValueError, match="tile_size"):
            analysis.for_tile(invalid)
    with pytest.raises(TypeError, match="report"):
        analysis.for_tile(8, report=True)
    with pytest.raises(ValueError, match="channels"):
        analyze_geometry(_model, channels=False)
