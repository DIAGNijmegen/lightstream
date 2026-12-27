"""Symbolic engine setup, call-local replay metadata and reversible installation."""

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.fx import Proxy

from lightstream.core.analytical_geometry.binding import bind_calls
from lightstream.core.analytical_geometry.cache import (
    decode_analytical_cache, encode_analytical_cache,
)
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import production_registry
from lightstream.core.engine.streaming_engine import StreamingEngine
from lightstream.core.geometry import Lost
from lightstream.core.layers import (
    ChannelLayerNorm, LayerScale, StreamingChannelLayerNorm, StreamingConv2d,
    StreamingLayerScale, StreamingUpsample2d,
)
from lightstream.core.reducers import MeanReducer, SoftmaxAttentionReducer
from lightstream.core.reducers.adapter import ReducerAdapter


pytestmark = pytest.mark.cpu_safe


def prepare(model, **options):
    """Use symbolic metadata only, including for the model's public outputs."""
    trace = trace_calls(model, production_registry())
    calls = bind_calls(trace)
    cache = encode_analytical_cache(trace, calls, (12, 12), 3)
    bound = decode_analytical_cache(cache, trace, calls, (12, 12), 3)
    return StreamingEngine.from_analytical(model, 12, trace, bound, cache, **options)


def test_parameterless_installation_uses_plan_without_probes(monkeypatch):
    """Configure an opaque parameterless module with all probe routes forbidden."""
    def forbidden(*args, **kwargs):
        raise AssertionError("analytical setup entered a probe or model forward")

    model = nn.Identity()
    monkeypatch.setattr(StreamingEngine, "_configure", forbidden)
    monkeypatch.setattr(StreamingEngine, "_measure_geometry", forbidden)
    monkeypatch.setattr(StreamingEngine, "_capture_public_output_spec", forbidden)
    monkeypatch.setattr(nn.Identity, "forward", lambda self, input: forbidden())
    engine = prepare(model)
    assert engine.stream_module is model
    assert engine.tile_shape == (1, 3, 12, 12)
    assert engine.geometry.tile_output_shapes == [(1, 3, 12, 12)]
    assert engine.analytical_plan.geometry.safe_step == (12, 12)
    assert engine._compute_full_output_sizes(SimpleNamespace(shape=(1, 3, 27, 35))) == ([27], [35])
    exported = engine.get_tile_cache()
    assert exported == engine.analytical_cache
    exported.clear()
    assert engine.get_tile_cache() == engine.analytical_cache
    assert engine.restore_analytical() is model


def test_real_reducer_child_named_root_is_distinct_from_an_opaque_root():
    """A real root attribute resolves to its adapter on the installed parent."""
    reducer = MeanReducer()
    model = nn.Sequential(OrderedDict(root=reducer))
    engine = prepare(model)
    assert engine.stream_module is model
    assert isinstance(model.root, ReducerAdapter)
    assert engine.analytical_outputs[0][1] is model.root
    engine.restore_analytical()
    assert model.root is reducer


def test_opaque_convolution_root_installs_and_restores_by_identity():
    """A synthetic FX root binds the specialized module itself."""
    reference = nn.Conv2d(3, 2, 3, padding=1)
    engine = prepare(reference)
    assert isinstance(engine.stream_module, StreamingConv2d)
    assert engine.stream_module.weight is reference.weight
    assert engine.stream_module.grad_lost == Lost(1, 1, 1, 1)
    assert engine.restore_analytical() is reference
    assert engine.stream_module is reference


def test_strided_convolution_replay_and_restoration():
    """Convolutions take the stride before each call and borders after it."""
    first = nn.Conv2d(3, 4, 3, stride=2, padding=1, dtype=torch.float64)
    second = nn.Conv2d(4, 5, 3, padding=1, dtype=torch.float64)
    model = nn.Sequential(first, second).eval()
    engine = prepare(model, saliency=True)
    assert engine.dtype == torch.float64 and engine.device == first.weight.device
    assert isinstance(model[0], StreamingConv2d)
    assert model[0].weight is first.weight
    assert tuple(model[0].output_stride) == (1, 1, 1)
    assert tuple(model[1].output_stride) == (1, 2, 2)
    assert model[1].grad_lost == Lost(2, 2, 1, 1)
    assert model[0].grad_lost == Lost(1, 1, 0, 0)
    assert engine.required_input_alignment == (2, 2)
    assert engine._compute_valid_input_step([3], [3]) == (6, 6)
    assert engine._compute_full_output_sizes(SimpleNamespace(shape=(1, 3, 31, 37))) == ([16], [19])
    engine.disable()
    assert model[0] is first and model[1] is second
    assert not first._backward_hooks
    assert first._is_full_backward_hook is None
    engine.enable()
    assert model[0].weight is first.weight and not model[0].training
    assert len(model[0]._backward_hooks) == 1
    assert engine.restore_analytical() is model
    assert not first._backward_hooks


def test_pooling_then_upsampling_binds_both_grids():
    """Floor pooling before interpolation changes full-image odd extents."""
    pool = nn.MaxPool2d(2)
    upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
    scale = LayerScale((1, 3, 1, 1))
    norm = ChannelLayerNorm(3)
    model = nn.Sequential(pool, scale, norm, upsample)
    engine = prepare(model)
    assert model[0] is pool
    assert isinstance(model[1], StreamingLayerScale)
    assert model[1].weight is scale.weight
    assert tuple(model[1].output_stride) == (1, 2, 2)
    assert isinstance(model[2], StreamingChannelLayerNorm)
    assert model[2].norm is norm.norm
    assert tuple(model[2].output_stride) == (1, 2, 2)
    assert isinstance(model[3], StreamingUpsample2d)
    assert tuple(model[3].pre_upsample_output_stride) == (1, 2, 2)
    assert tuple(model[3].output_stride) == (1, 1, 1)
    assert model[3].upsample_forward_output_lost == Lost(1, 1, 1, 1)
    assert model[3].upsample_backward_input_lost == Lost(0, 0, 0, 0)
    assert engine._compute_full_output_sizes(SimpleNamespace(shape=(1, 3, 27, 35))) == ([26], [34])
    engine.restore_analytical()
    assert model[1] is scale and model[2] is norm and model[3] is upsample


class GroupedOutputs(nn.Module):
    """Use the same symbolic feature for a dense head and two reducer slots."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 1, 1)
        self.pool = SoftmaxAttentionReducer()

    def forward(self, image, mask=None):
        if not isinstance(image, Proxy):
            raise AssertionError("real tensor execution is forbidden")
        feature = self.projection(image)
        return {"dense": feature, "pooled": self.pool(feature, feature, mask=mask)}


def test_public_structure_and_repeated_masked_payloads():
    """Symbolic slots keep duplicates even when all runtime values alias."""
    model = GroupedOutputs()
    reference = model.pool
    engine = prepare(model)
    assert isinstance(model.pool, ReducerAdapter)
    assert engine.geometry.output_spec == (
        "dict", [("dense", ("tensor", None)), ("pooled", ("tensor", None))],
    )
    assert [entry["path"] for entry in engine.output_metadata] == ["dense", "pooled[0]", "pooled[1]"]
    assert engine.analytical_outputs[1][1] is model.pool
    repeated = object()
    assembly = engine._assembly()
    assembly._resolve_reducer_head_map([repeated] * 3)
    assert engine._forward_state.reducer_head_map == {1: model.pool}
    assert engine._forward_state.reducer_input_indices == {1: (1, 2)}
    assert assembly._public_output_indices() == [0, 1]
    engine.restore_analytical()
    assert model.pool is reference


def test_failure_after_install_removes_engine_hooks_and_restores_aliases(monkeypatch):
    """A late setup error reaches the caller after original registrations return."""
    model = GroupedOutputs()
    original = model.alias = model.projection
    reducer = model.pool
    register = StreamingEngine._register_input_saliency_hook

    def fail_after_hook(engine):
        register(engine)
        assert isinstance(model.projection, StreamingConv2d)
        assert isinstance(model.pool, ReducerAdapter)
        assert len(model.projection._backward_hooks) == 1
        raise RuntimeError("saliency binding interrupted")

    monkeypatch.setattr(StreamingEngine, "_register_input_saliency_hook", fail_after_hook)
    with pytest.raises(RuntimeError, match="saliency binding interrupted"):
        prepare(model, saliency=True)
    assert model.alias is model.projection is original
    assert model.pool is reducer
    assert not original._backward_hooks
    assert original._is_full_backward_hook is None
