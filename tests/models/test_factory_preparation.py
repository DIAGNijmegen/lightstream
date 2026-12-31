"""Exercise public factory preparation without numerical model execution."""

import pytest
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.layers import StreamingConv2d
from lightstream.core.reducers.adapter import ReducerAdapter
from lightstream.models.resnet import streaming_resnet18
from lightstream.models.segment import streaming_wss
from lightstream.models.sshr import streaming_sshr
from lightstream.models.testnet import streaming_testnet, streaming_testnet_segment


@pytest.fixture(autouse=True)
def require_cuda_and_forbid_convolution_forward(monkeypatch):
    """Require the owner GPU selector and reject a real convolution probe."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for public factory preparation checks")

    def forbidden(*args, **kwargs):
        pytest.fail("factory preparation executed a convolution")

    monkeypatch.setattr(nn.Conv2d, "forward", forbidden)
    monkeypatch.setattr(StreamingConv2d, "forward", forbidden)


def assert_prepared(engine, reducer_count, *, batch_norm):
    """Check real FX calls, replacements, output adapters and pinned statistics."""
    assert engine.analytical_plan is not None
    assert engine._bindings is not None
    calls = engine.analytical_trace.calls
    conv_targets = [call.target for call in calls if call.kind == "call_module"
                    and call.registration.streaming_layer is StreamingConv2d]
    assert conv_targets
    assert all(isinstance(engine.stream_module.get_submodule(target), StreamingConv2d)
               for target in conv_targets)
    adapters = [output[1] for output in engine.analytical_outputs if output[1] is not None]
    assert len(adapters) == reducer_count
    assert all(isinstance(adapter, ReducerAdapter) for adapter in adapters)
    assert len(engine.analytical_outputs) == max(1, reducer_count)
    norms = [module for module in engine.stream_module.modules()
             if isinstance(module, nn.BatchNorm2d)]
    assert bool(norms) is batch_norm
    assert all(not norm.training and norm.track_running_stats for norm in norms)
    assert all(not parameter.requires_grad for norm in norms for parameter in norm.parameters())
    return calls


@pytest.mark.cuda
@pytest.mark.parametrize(
    "factory,options,tile_size,reducers,batch_norm",
    [
        (streaming_resnet18, {"weights": None}, 2560, 0, True),
        (streaming_wss, {"encoder": "resnet18", "weights": None}, 768, 4, True),
        (streaming_sshr, {"encoder": "resnet18", "weights": None}, 3072, 5, True),
        (streaming_testnet_segment, {}, 256, 0, False),
    ],
    ids=("resnet18", "wss", "sshr", "testnet-segment"),
)
def test_factory_preparation_installs_real_bindings(factory, options, tile_size, reducers, batch_norm):
    """Prepare bounded random-weight factory models through FX and installation."""
    engine = factory(tile_size=tile_size, verbose=False, **options)
    assert engine._analytical_cache_generated is True
    assert_prepared(engine, reducers, batch_norm=batch_norm)
    if reducers:
        assert all(adapter.reducer.mask_resize for adapter in engine._streaming_reducers)
    if factory is streaming_resnet18:
        cache = engine.get_tile_cache()
        warm = factory(tile_size=tile_size, verbose=False, tile_cache=cache,
                       cache_only=True, **options)
        assert_prepared(warm, reducers, batch_norm=True)
        assert warm._analytical_cache_generated is False
        assert warm.get_tile_cache() == cache
        assert warm.stream_module is not engine.stream_module


@pytest.mark.cuda
def test_testnet_gates_and_strict_factory_cache_reuse():
    """Retain both gate leaves and bind a fresh model on a strict cache hit."""
    cold = streaming_testnet(tile_size=960, verbose=False)
    cold_calls = assert_prepared(cold, 1, batch_norm=False)
    gates = {call.target for call in cold_calls if call.kind == "call_module"
             and isinstance(cold.analytical_trace.graph.get_submodule(call.target), (nn.Tanh, nn.Sigmoid))}
    assert any("tanh_branch" in target for target in gates)
    assert any("sigmoid_branch" in target for target in gates)
    cache = cold.get_tile_cache()
    warm = streaming_testnet(tile_size=960, verbose=False, tile_cache=cache, cache_only=True)
    warm_calls = assert_prepared(warm, 1, batch_norm=False)
    assert cold._analytical_cache_generated is True
    assert warm._analytical_cache_generated is False
    assert warm.get_tile_cache() == cache
    assert [call.target for call in warm_calls] == [call.target for call in cold_calls]
    assert warm.stream_module is not cold.stream_module
    assert warm.analytical_outputs[0][1] is not cold.analytical_outputs[0][1]


@pytest.mark.cuda
def test_convnext_atto_cold_and_strict_factory_cache_reuse():
    """Trace the real random-weight backbone and rebind its strict cache."""
    from lightstream.models.convnext import streaming_convnext_atto

    events = []

    def before(model):
        gammas = [module.gamma for module in model.modules()
                  if getattr(module, "gamma", None) is not None]
        assert gammas and all(torch.all(gamma == 1) for gamma in gammas)
        events.append("before")

    def after(model):
        gammas = [module.gamma for module in model.modules()
                  if getattr(module, "gamma", None) is not None]
        assert gammas and all(torch.any(gamma != 1) for gamma in gammas)
        events.append("after")

    options = dict(tile_size=3200, pretrained=False, verbose=False,
                   before_streaming_init_callbacks=[before],
                   after_streaming_init_callbacks=[after])
    cold = streaming_convnext_atto(**options)
    cold_calls = assert_prepared(cold, 0, batch_norm=False)
    assert cold._analytical_cache_generated is True
    assert events == ["before", "after"]
    dropouts = [module for module in cold.stream_module.modules()
                if isinstance(module, nn.Dropout)]
    assert dropouts and all(not module.training for module in dropouts)
    assert cold.stream_module.training
    assert all(parameter.requires_grad for parameter in cold.stream_module.parameters())

    events.clear()
    cache = cold.get_tile_cache()
    warm = streaming_convnext_atto(tile_cache=cache, cache_only=True, **options)
    warm_calls = assert_prepared(warm, 0, batch_norm=False)
    assert warm._analytical_cache_generated is False
    assert warm.get_tile_cache() == cache
    assert [call.target for call in warm_calls] == [call.target for call in cold_calls]
    assert warm.stream_module is not cold.stream_module
    assert events == []
    warm_dropouts = [module for module in warm.stream_module.modules()
                     if isinstance(module, nn.Dropout)]
    assert warm_dropouts and all(not module.training for module in warm_dropouts)
    changed_options = {**options, "tile_size": 3232}
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        streaming_convnext_atto(tile_cache=cache, cache_only=True, **changed_options)
    assert events == []


@pytest.mark.cuda
def test_direct_preparation_rejects_active_dropout():
    """The named factory policy must not change direct caller validation."""
    model = nn.Sequential(nn.Conv2d(3, 3, 1), nn.Dropout(p=0.5))
    with pytest.raises(UnsupportedGeometryError, match="Dropout must be in eval mode"):
        prepare_streaming(model, tile_size=32, verbose=False)
    assert model.training and model[1].training
