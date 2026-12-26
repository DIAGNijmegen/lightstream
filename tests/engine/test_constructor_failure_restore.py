"""Symbolic constructor failure and restoration contracts."""

import pytest
import torch
from torch import nn

from lightstream.core.constructor import StreamingConstructor
from lightstream.core.layers import StreamingConv2d

pytestmark = pytest.mark.cpu_safe


class NoModelCopy(nn.Sequential):
    def __deepcopy__(self, memo):
        raise AssertionError("the model must not be deep-copied")


def model():
    return NoModelCopy(nn.Conv2d(3, 3, 1), nn.Conv2d(3, 3, 1))


def prepare(module, *, supplied_cache=None, constructor_options=None):
    options = dict(constructor_options or {})
    return StreamingConstructor(module, 4, statistics_on_cpu=True,
                                tile_cache=supplied_cache, **options).prepare_streaming_model()


def snapshot(module):
    params = tuple(module.parameters())
    return tuple(module.children()), params, tuple(p.detach().clone() for p in params)


def assert_restored(module, state):
    children, parameters, values = state
    assert all(a is b for a, b in zip(module.children(), children))
    for actual, expected, value in zip(module.parameters(), parameters, values):
        assert actual is expected
        torch.testing.assert_close(actual, value)


@pytest.mark.parametrize("stage", ["before", "after"])
def test_constructor_restores_model_after_callback_failure(stage):
    module = model()
    state = snapshot(module)
    def fail(current):
        with torch.no_grad():
            current[0].weight.fill_(9)
        raise RuntimeError("callback failed")
    with pytest.raises(RuntimeError, match="callback failed"):
        prepare(module, constructor_options={f"{stage}_streaming_init_callbacks": [fail]})
    assert_restored(module, state)


def test_stale_raw_cache_runs_preprocessing():
    module = model()
    events = []
    engine = prepare(module, supplied_cache={"engine_cache_version": 1},
                                 constructor_options={"before_streaming_init_callbacks": [lambda _: events.append("before")]})
    assert events == ["before"]
    engine.restore_analytical()


def test_compatible_cache_skips_model_copy_and_callbacks():
    first = prepare(model())
    cache = first.get_tile_cache()
    first.restore_analytical()
    events = []
    second = _prepare_analytical(model(), 4, supplied_cache=cache,
                                 constructor_options={"before_streaming_init_callbacks": [lambda _: events.append("before")],
                                                      "after_streaming_init_callbacks": [lambda _: events.append("after")]})
    assert events == []
    second.restore_analytical()


def test_fresh_prepare_uses_current_weights_and_restores_before_after_callback():
    module = model()
    with torch.no_grad():
        module[0].weight.fill_(2)
    state = snapshot(module)
    events = []
    def before(current):
        events.append("before")
        with torch.no_grad():
            current[0].weight.fill_(9)
    def after(current):
        events.append("after")
        assert_restored(current, state)
    engine = prepare(module, constructor_options={"before_streaming_init_callbacks": [before],
                                                                 "after_streaming_init_callbacks": [after]})
    assert events == ["before", "after"]
    engine.restore_analytical()
    assert_restored(module, state)


@pytest.mark.parametrize("warm", [False, True])
def test_failed_partial_conversion_restores_original_model(monkeypatch, warm):
    cache = None
    if warm:
        seed_model = model()
        seed_model[1].eval()
        seed = prepare(seed_model)
        cache = seed.get_tile_cache()
        seed.restore_analytical()
    module = model()
    module.train()
    module[1].eval()
    state = snapshot(module)
    devices = tuple(parameter.device for parameter in module.parameters())
    gradients = []
    for parameter in module.parameters():
        parameter.grad = torch.ones_like(parameter)
        gradients.append(parameter.grad)
    original = StreamingConv2d.from_reference.__func__
    calls = []
    def fail(cls, source, geometry):
        calls.append(source)
        if len(calls) == 2:
            raise RuntimeError("injected conversion failure")
        return original(cls, source, geometry)
    monkeypatch.setattr(StreamingConv2d, "from_reference", classmethod(fail))
    with pytest.raises(RuntimeError, match="injected conversion failure"):
        prepare(module, supplied_cache=cache, constructor_options={"saliency": True})
    assert len(calls) == 2 and module.training and not module[1].training
    assert_restored(module, state)
    for parameter, gradient, device in zip(module.parameters(), gradients, devices):
        assert parameter.grad is gradient and parameter.device == device
        torch.testing.assert_close(gradient, torch.ones_like(gradient))
    assert all(not layer._forward_hooks and not layer._backward_hooks for layer in module.modules())


def test_repeated_saliency_enable_disable_cleans_hooks():
    module = model()
    engine = prepare(module, constructor_options={"saliency": True})
    for _ in range(3):
        assert len(engine._hooks) == 1
        converted = tuple(engine.stream_module.modules())
        engine.disable()
        assert engine._hooks == [] and engine.saliency_input_module is None
        assert all(not layer._backward_hooks for layer in converted)
        engine.enable()
    assert len(engine._hooks) == 1
    engine.restore_analytical()