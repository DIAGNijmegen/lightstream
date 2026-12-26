"""Symbolic preparation orchestration without model forward execution."""

import pytest
from torch import nn

from lightstream._streaming_setup import _prepare_analytical
from lightstream.core.engine.streaming_engine import StreamingEngine

pytestmark = pytest.mark.cpu_safe


class SymbolicOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Identity()

    def forward(self, image):
        from torch.fx import Proxy
        if not isinstance(image, Proxy):
            raise AssertionError("tensor forward forbidden")
        return self.layer(image)


def test_cold_warm_and_stale_callbacks_without_tensor_forward(monkeypatch, tmp_path):
    events = []
    class Engine:
        def __init__(self, trace, bound, cache):
            self.analytical_trace = trace
            self.analytical_plan = bound
            self.analytical_cache = cache
        def restore_analytical(self):
            events.append("restore")
    def install(cls, model, tile, trace, bound, cache, **options):
        events.append("install")
        return Engine(trace, bound, cache)
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    model = SymbolicOnly()
    options = {"before_streaming_init_callbacks": [lambda model: events.append("before")],
               "after_streaming_init_callbacks": [lambda model: events.append("after")]}
    path = tmp_path / "plan.json"
    first = _prepare_analytical(model, 4, path, constructor_options=options)
    assert events == ["before", "after", "install"]
    events.clear()
    second = _prepare_analytical(model, 4, path, constructor_options=options)
    assert events == ["install"]
    assert second.analytical_plan.geometry == first.analytical_plan.geometry
    events.clear()
    _prepare_analytical(model, 5, path, constructor_options=options)
    assert events == ["before", "after", "install"]


def test_strict_missing_and_exclusive_inputs_fail(tmp_path):
    model = SymbolicOnly()
    with pytest.raises(ValueError, match="cache required"):
        _prepare_analytical(model, 4, cache_only=True)
    with pytest.raises(ValueError, match="either"):
        _prepare_analytical(model, 4, tmp_path / "plan", supplied_cache={})


def test_before_callback_graph_change_restores_registration():
    model = SymbolicOnly()
    original = model.layer
    def change(module):
        module.layer = nn.ReLU()
    with pytest.raises(ValueError, match="callbacks changed"):
        _prepare_analytical(model, 4, constructor_options={"before_streaming_init_callbacks": [change]})
    assert model.layer is original

def test_warm_hit_skips_generation_and_callbacks(monkeypatch, tmp_path):
    from lightstream.core.analytical_geometry import cache as cache_module
    class Engine:
        def restore_analytical(self):
            pass
    def install(cls, model, tile, trace, bound, cache, **options):
        return Engine()
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    model = SymbolicOnly()
    path = tmp_path / "plan.json"
    _prepare_analytical(model, 4, path)
    def forbidden(*args, **kwargs):
        raise AssertionError("warm hit regenerated geometry")
    monkeypatch.setattr(cache_module, "encode_analytical_cache", forbidden)
    _prepare_analytical(model, 4, path, constructor_options={
        "before_streaming_init_callbacks": [forbidden],
        "after_streaming_init_callbacks": [forbidden],
    })


def test_install_failure_does_not_publish_or_retry(monkeypatch, tmp_path):
    model = SymbolicOnly()
    original = model.layer
    calls = []
    def fail(cls, model, tile, trace, bound, cache, **options):
        calls.append("install")
        raise RuntimeError("installation failed")
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(fail), raising=False)
    path = tmp_path / "plan.json"
    with pytest.raises(RuntimeError, match="installation failed"):
        _prepare_analytical(model, 4, path)
    assert calls == ["install"] and model.layer is original and not path.exists()


def test_unsupported_trace_fails_without_install(monkeypatch):
    model = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)))
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected installation")
    monkeypatch.setattr(StreamingEngine, "from_analytical", forbidden, raising=False)
    with pytest.raises(ValueError, match="Unsupported FX node"):
        _prepare_analytical(model, 4)
