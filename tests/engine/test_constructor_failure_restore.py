"""Constructor failures leave the caller's model intact."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import lightstream.core.constructor as constructor_module

from lightstream.core.constructor import StreamingConstructor


@pytest.mark.parametrize("stage", ["before", "after"])
def test_constructor_restores_model_after_callback_failure(stage, monkeypatch):
    model = nn.Sequential(nn.Conv2d(3, 3, 1), nn.ReLU())
    original_children = list(model.children())
    original_weights = {key: value.clone() for key, value in model.state_dict().items()}

    def fail(_model):
        raise RuntimeError("callback failed")

    options = {f"{stage}_streaming_init_callbacks": [fail]}
    constructor = StreamingConstructor(model, 4, statistics_on_cpu=True, **options)
    monkeypatch.setattr(constructor, "create_streaming_model",
                        lambda: SimpleNamespace(stream_module=model))
    with pytest.raises(RuntimeError, match="callback failed"):
        constructor.prepare_streaming_model()
    assert all(actual is expected for actual, expected in zip(model.children(), original_children))
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original_weights[key])


def test_stale_raw_cache_runs_preprocessing(monkeypatch):
    model = nn.Sequential(nn.Conv2d(3, 3, 1), nn.ReLU())
    called = []
    constructor = StreamingConstructor(
        model, 4, statistics_on_cpu=True, tile_cache={"engine_cache_version": 1},
        before_streaming_init_callbacks=[lambda _model: called.append(True)],
    )
    monkeypatch.setattr(constructor, "create_streaming_model",
                        lambda: SimpleNamespace(stream_module=model))
    constructor.prepare_streaming_model()
    assert called == [True]


def test_compatible_cache_skips_model_copy_and_callbacks(monkeypatch):
    from lightstream.core.engine.streaming_engine import StreamingEngine

    def make_model():
        return nn.Sequential(nn.Conv2d(3, 3, 1), nn.ReLU())

    cache = StreamingEngine(make_model(), (1, 3, 4, 4), copy_to_gpu=False).get_tile_cache()
    model = make_model()
    callback_calls = []
    original_deepcopy = constructor_module.deepcopy
    copied_modules = []

    def track_copy(value):
        if isinstance(value, nn.Module):
            copied_modules.append(value)
        return original_deepcopy(value)

    monkeypatch.setattr(constructor_module, "deepcopy", track_copy)
    constructor = StreamingConstructor(
        model, 4, tile_cache=cache, copy_to_gpu=False,
        before_streaming_init_callbacks=[lambda _model: callback_calls.append("before")],
        after_streaming_init_callbacks=[lambda _model: callback_calls.append("after")],
    )
    constructor.prepare_streaming_model()
    assert copied_modules == []
    assert callback_calls == []


def test_fresh_prepare_uses_current_weights_and_restores_before_after_callback(monkeypatch):
    model = nn.Sequential(nn.Conv2d(3, 3, 1), nn.ReLU())
    constructor = StreamingConstructor(model, 4)
    with torch.no_grad():
        model[0].weight.fill_(2)
    expected = model[0].weight.detach().clone()
    events = []

    def before(current):
        events.append("before")
        with torch.no_grad():
            current[0].weight.fill_(9)

    def after(current):
        events.append("after")
        torch.testing.assert_close(current[0].weight, expected)

    def build():
        events.append("build")
        return SimpleNamespace(stream_module=model)

    constructor.before_streaming_init_callbacks = [before]
    constructor.after_streaming_init_callbacks = [after]
    original_deepcopy = constructor_module.deepcopy
    copied_modules = []

    def track_copy(value):
        if isinstance(value, nn.Module):
            copied_modules.append(value)
        return original_deepcopy(value)

    monkeypatch.setattr(constructor_module, "deepcopy", track_copy)
    monkeypatch.setattr(constructor, "create_streaming_model", build)
    constructor.prepare_streaming_model()
    assert events == ["before", "build", "after"]
    assert copied_modules == [model]
    torch.testing.assert_close(model[0].weight, expected)


def test_failed_partial_conversion_restores_original_model(monkeypatch):
    from lightstream.core.engine import layer_conversion
    from lightstream.core.engine.streaming_engine import StreamingEngine

    model = nn.Sequential(nn.Conv2d(3, 3, 1), nn.Conv2d(3, 3, 1))
    children = list(model.children())
    model.train()
    children[1].eval()
    parameters = list(model.parameters())
    devices = [parameter.device for parameter in parameters]
    gradients = []
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
        gradients.append(parameter.grad)
    values = {key: value.clone() for key, value in model.state_dict().items()}
    convert = layer_conversion._convert_conv
    calls = []

    def fail_second(module, geometry, reducers):
        calls.append(module)
        if len(calls) == 2:
            from lightstream.core.layers import StreamingConv2d
            assert isinstance(model[0], StreamingConv2d)
            raise RuntimeError("injected conversion failure")
        return convert(module, geometry, reducers)

    rules = list(layer_conversion._CONVERSION_RULES)
    rule = list(rules[0])
    rule[2] = fail_second
    rules[0] = tuple(rule)
    monkeypatch.setattr(layer_conversion, "_CONVERSION_RULES", tuple(rules))
    with pytest.raises(RuntimeError, match="injected conversion failure"):
        StreamingEngine(model, (1, 3, 4, 4), saliency=True)
    assert len(calls) == 2
    assert all(actual is original for actual, original in zip(model.children(), children))
    assert model.training and not children[1].training
    assert all(not module._forward_hooks and not module._backward_hooks for module in model.modules())
    for parameter, original, device, gradient in zip(model.parameters(), parameters, devices, gradients):
        assert parameter is original and parameter.device == device
        assert parameter.grad is gradient
        torch.testing.assert_close(parameter.grad, torch.ones_like(parameter))
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, values[key])


def test_compatible_constructor_cache_partial_conversion_failure_rolls_back(monkeypatch):
    from lightstream.core.engine.layer_conversion import _CONVERSION_RULES
    from lightstream.core.engine.streaming_engine import StreamingEngine

    def make_model():
        return nn.Sequential(nn.Conv2d(3, 3, 1), nn.Conv2d(3, 3, 1))

    cache_seed = StreamingEngine(make_model(), (1, 3, 4, 4), copy_to_gpu=False)
    cache = cache_seed.get_tile_cache()
    model = make_model()
    model.train()
    model[1].eval()
    children = list(model.children())
    parameters = list(model.parameters())
    gradients = []
    for parameter in parameters:
        parameter.grad = torch.full_like(parameter, 3)
        gradients.append(parameter.grad)
    weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
    events = []
    constructor = StreamingConstructor(
        model, 4, tile_cache=cache,
        before_streaming_init_callbacks=[lambda _model: events.append("before")],
        after_streaming_init_callbacks=[lambda _model: events.append("after")],
    )
    convert = _CONVERSION_RULES[0][2]
    calls = []

    def fail_second(module, geometry, reducers):
        calls.append(module)
        if len(calls) == 2:
            from lightstream.core.layers import StreamingConv2d
            assert isinstance(model[0], StreamingConv2d)
            raise RuntimeError("injected cached conversion failure")
        return convert(module, geometry, reducers)

    rules = list(_CONVERSION_RULES)
    rule = list(rules[0])
    rule[2] = fail_second
    rules[0] = tuple(rule)
    monkeypatch.setattr("lightstream.core.engine.layer_conversion._CONVERSION_RULES", tuple(rules))

    with pytest.raises(RuntimeError, match="injected cached conversion failure"):
        constructor.prepare_streaming_model()

    assert calls and len(calls) == 2
    assert events == []
    assert all(actual is original for actual, original in zip(model.children(), children))
    assert model.training and not children[1].training
    assert all(actual is original for actual, original in zip(model.parameters(), parameters))
    for parameter, gradient in zip(parameters, gradients):
        assert parameter.grad is gradient
        torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 3))
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, weights[name])


def test_repeated_saliency_enable_disable_cleans_hooks():
    from lightstream.core.engine.streaming_engine import StreamingEngine

    model = nn.Sequential(nn.Conv2d(3, 3, 1), nn.Conv2d(3, 3, 1))
    engine = StreamingEngine(model, (1, 3, 4, 4), saliency=True)
    for _ in range(3):
        assert len(engine._hooks) == 1
        assert engine.saliency_input_module is next(engine.stream_module.children())
        converted = list(engine.stream_module.modules())
        engine.disable()
        assert all(not module._backward_hooks for module in converted)
        assert engine._hooks == []
        assert engine.saliency_input_module is None
        assert all(not module._backward_hooks for module in engine.stream_module.modules())
        engine.enable()
    assert len(engine._hooks) == 1
