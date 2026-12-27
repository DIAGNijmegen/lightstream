"""Bound-call tile declarations from registry metadata, without model instances."""

import operator
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.forward import ForwardCall
from lightstream.core.analytical_geometry.operators.base import Operand
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.requirements import derive_requirements
from lightstream.core.defaults import default_registry, production_registry
from lightstream.core.layers import (
    ChannelLayerNorm, LayerScale, NeighborhoodAttention2D, StreamingMerge,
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
    registrations.append(registry.resolve_module(StreamingMerge))
    for registration in registrations:
        config = SimpleNamespace(mode="add") if registration.target is StreamingMerge else None
        provider = registration.geometry
        left, right = Operand("left"), Operand("right")
        branch = ForwardCall("join", "example", (left,), (("other", right),),
                             ("left", "right"), config, registration)
        assert provider.tile_rule(branch) == TileRule.merge()
        additive = registration.target in (operator.add, operator.iadd, torch.add, StreamingMerge)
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
