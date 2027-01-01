"""Bound-call tile declarations from registry metadata, without model instances."""

import operator
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.forward import ForwardCall, build_forward_plan
from lightstream.core.analytical_geometry.operators.base import Operand
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.requirements import derive_requirements
from lightstream.core.defaults import default_registry, production_registry
from lightstream.core.layers import (
    ChannelLayerNorm, LayerScale, NeighborhoodAttention2D,
)


pytestmark = pytest.mark.cpu_safe


def _call(registration, configuration=None, *, source="image", name="result"):
    """Bind metadata for one spatial argument without allocating an input grid."""
    return ForwardCall(name, "example", (Operand(source),), (), (source,), configuration, registration)


def _rule(registration, configuration=None):
    return registration.geometry.tile_rule(_call(registration, configuration))


@pytest.mark.parametrize("factory", [default_registry, production_registry])
def test_pointwise_aliases_and_channel_last_layout_preserve_spatial_axes(factory):
    registry = factory()
    modules = (
        nn.ReLU, nn.Identity, nn.GELU, nn.Sigmoid, nn.BatchNorm2d, nn.Dropout,
        ChannelLayerNorm, nn.LayerNorm, nn.Linear,
    )
    functions = (F.gelu, F.softplus, torch.relu, torch.sigmoid, torch.logit, F.layer_norm)
    for module in modules:
        assert _rule(registry.resolve_module(module)) == TileRule.identity()
    for function in functions:
        assert _rule(registry.resolve_function(function)) == TileRule.identity()
    for method in ("sigmoid", "logit"):
        assert _rule(registry.resolve_method(method)) == TileRule.identity()
    assert _rule(registry.resolve_method("permute"), (0, 2, 3, 1)) == TileRule.identity()
    if factory is production_registry:
        assert _rule(registry.resolve_module(LayerScale)) == TileRule.identity()


def test_binary_aliases_distinguish_branches_from_repeated_or_constant_inputs():
    registry = production_registry()
    registrations = [registry.resolve_function(target) for target in (
        operator.add, torch.add, operator.iadd, operator.mul, torch.mul,
    )]
    registrations.append(registry.resolve_method("mul"))
    for registration in registrations:
        config = None
        provider = registration.geometry
        left, right = Operand("left"), Operand("right")
        branch = ForwardCall("join", "example", (left,), (("other", right),),
                             ("left", "right"), config, registration)
        assert provider.tile_rule(branch) == TileRule.merge()
        additive = registration.target in (operator.add, operator.iadd, torch.add)
        constant = 0 if additive else 2
        for other in (left, constant):
            single = ForwardCall("join", "example", (left, other), (),
                                 ("left",), config, registration)
            assert provider.tile_rule(single) == TileRule.identity()


@pytest.mark.parametrize("factory", [default_registry, production_registry])
def test_rectangular_windows_and_attention_use_local_parameters(factory):
    registry = factory()
    conv = SimpleNamespace(kernel_size=(2, 5), stride=(2, 3), padding=(1, 0),
                           padding_mode="zeros", dilation=(3, 1))
    assert _rule(registry.resolve_module(nn.Conv2d), conv) == TileRule.window(
        (2, 5), (2, 3), (1, 0), (3, 1),
    )
    pool = SimpleNamespace(kernel_size=[3, 5], stride=None, padding=1,
                           dilation=(1, 2), ceil_mode=False, return_indices=False)
    assert _rule(registry.resolve_module(nn.MaxPool2d), pool) == TileRule.window(
        (3, 5), (3, 5), 1, (1, 2),
    )
    average = SimpleNamespace(kernel_size=3, stride=(1, 2), padding=0, ceil_mode=False)
    assert _rule(registry.resolve_module(nn.AvgPool2d), average) == TileRule.window(3, (1, 2))
    attention = SimpleNamespace(kernel_size=(3, 7), dilation=1)
    attention_rule = _rule(registry.resolve_module(NeighborhoodAttention2D), attention)
    assert attention_rule == TileRule.neighborhood((3, 7))
    upsample = registry.resolve_module(nn.Upsample)
    assert _rule(upsample, ("nearest", 2.0, None)) == TileRule.upsample(2)
    assert _rule(upsample, ("bilinear", (2.0, 3.0), False)) == TileRule.upsample((2, 3), bilinear=True)


def test_resampling_keeps_accumulated_input_period_across_local_strides():
    registry = production_registry()
    pool = SimpleNamespace(kernel_size=(2, 3), stride=None, padding=0, ceil_mode=False)
    conv = SimpleNamespace(kernel_size=1, stride=(3, 2), padding=0, padding_mode="zeros", dilation=1)
    calls = (
        _call(registry.resolve_module(nn.AvgPool2d), pool, name="pool"),
        _call(registry.resolve_module(nn.Conv2d), conv, source="pool", name="conv"),
        _call(registry.resolve_module(nn.Upsample), ("bilinear", (2, 3), False), source="conv"),
    )
    # The coarse grid advances six input pixels on both axes. Bilinear support
    # needs two coarse samples for one period, spanning 8 x 9 input pixels.
    requirements = derive_requirements(calls, "image", ("result",), ("output",), ((0,),))
    assert requirements.required_input_alignment == (6, 6)
    assert requirements.minimum_tile_size == (12, 12)


def _sshr_calls(operands, *, shifted=False):
    """Model SSHR's stride-4 skip and stride-32 context with one channel."""
    registry = production_registry()
    conv = registry.resolve_module(nn.Conv2d)

    def projection(name, source, stride, kernel=1):
        config = SimpleNamespace(kernel_size=kernel, stride=stride, padding=0,
                                 padding_mode="zeros", dilation=1, out_channels=1)
        return _call(conv, config, source=source, name=name)

    calls = [projection("skip", "image", 4)]
    if shifted:
        # A valid 3x3 moves the center one skip cell. Decimation still gives
        # 96 positions from 766 cells, just as it does from 768.
        calls.append(projection("shift", "skip", 1, kernel=3))
    calls.append(projection("deep", "shift" if shifted else "skip", 8))
    pool = SimpleNamespace(kernel_size=8, stride=8, padding=0, ceil_mode=False)
    calls.append(_call(registry.resolve_module(nn.AvgPool2d), pool, source="deep", name="pool"))
    calls.append(_call(registry.resolve_module(nn.Upsample), ("bilinear", 64, False),
                       source="pool", name="weights"))
    calls.append(ForwardCall("mul", "multiply", tuple(Operand(key) for key in operands),
                             (), operands, None, registry.resolve_function(operator.mul)))
    return tuple(calls)


@pytest.mark.parametrize("operands", [("skip", "weights"), ("weights", "skip")])
def test_sshr_block_pooling_preserves_skip_phase(operands):
    calls = _sshr_calls(operands)
    requirements = derive_requirements(calls, "image", ("mul",), ("output",), ((0,),))
    assert requirements.required_input_alignment == (256, 256)
    requirements.check((3072, 3072))
    plan = build_forward_plan(calls, "image", (3072, 3072), 1, ("mul",), ("output",),
                              ("tensor",), ((0,),))
    weights = next(call.output for call in plan.calls if call.call_id == "weights")
    assert weights.origin == (224, 224)
    assert weights.phase == (0, 0)
    (result,) = plan.output_grids
    assert (result.height, result.width, result.stride) == (768, 768, (4, 4))


@pytest.mark.parametrize("operands", [("skip", "weights"), ("weights", "skip")])
def test_sshr_block_pooling_keeps_an_upstream_shift(operands):
    calls = _sshr_calls(operands, shifted=True)
    with pytest.raises(ValueError, match="mul: incompatible operand"):
        derive_requirements(calls, "image", ("mul",), ("output",), ((0,),))
    with pytest.raises(UnsupportedGeometryError, match="incompatible spatial grids"):
        build_forward_plan(calls, "image", (3072, 3072), 1, ("mul",), ("output",),
                           ("tensor",), ((0,),))


def test_invalid_static_settings_keep_provider_diagnostics_before_grid_binding():
    registry = production_registry()
    invalid = (
        (nn.Conv2d, SimpleNamespace(padding="same", padding_mode="zeros"), "padding"),
        (nn.MaxPool2d, SimpleNamespace(ceil_mode=True), "ceil_mode"),
        (nn.Upsample, ("bilinear", 2, True), "corner"),
        (nn.Upsample, ("nearest", 1.5, None), "scale"),
        (NeighborhoodAttention2D, SimpleNamespace(kernel_size=4, dilation=1), "odd"),
        (NeighborhoodAttention2D, SimpleNamespace(kernel_size=3, dilation=2), "dilation"),
    )
    for module, config, message in invalid:
        with pytest.raises(UnsupportedGeometryError, match=message) as caught:
            _rule(registry.resolve_module(module), config)
        assert caught.value.call_id == "result"
