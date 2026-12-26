"""Data-only checks for explicit default and extension registries."""

import operator

import pytest
from torch import nn

from lightstream.core.defaults import default_registry, register_pointwise
from lightstream.core.registry import OperatorRegistry
from lightstream.core.reducers import MeanReducer


pytestmark = pytest.mark.cpu_safe


def test_defaults_are_independent_and_include_legacy_families():
    first, second = default_registry(), default_registry()
    assert first is not second
    for target in (nn.ReLU, nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d, nn.Upsample, MeanReducer):
        assert first.resolve_module(target) is not None
        assert first.resolve_module(target).streaming_layer is None
    assert first.resolve_function(operator.add) is not None
    assert first.resolve_method("permute") is not None
    replacement = object()
    first.register_module(nn.ReLU, geometry=replacement, replace=True)
    assert first.resolve_module(nn.ReLU).geometry is replacement
    assert second.resolve_module(nn.ReLU).geometry is not replacement


def test_direct_decorator_bulk_copy_and_opaque_layer_binding():
    class Opaque(nn.Module):
        pass

    class Another(nn.Module):
        pass

    class Third(nn.Module):
        pass

    class Specialized:
        reference_type = Opaque

    registry = OperatorRegistry()
    provider = object()
    registry.register_streaming_layer(Specialized, geometry=provider, leaf=True)
    registry.register_modules(Another, Third, geometry=provider, leaf=True)

    @registry.register_method("custom")
    class CustomProvider:
        pass

    assert registry.resolve_module(Opaque).leaf
    assert registry.resolve_module(Opaque).streaming_layer is Specialized
    assert registry.resolve_module(Another).geometry is registry.resolve_module(Third).geometry
    assert isinstance(registry.resolve_method("custom").geometry, CustomProvider)
    copied = registry.copy()
    copied.register_method("custom", geometry=provider, replace=True)
    assert copied.resolve_method("custom").geometry is provider
    assert registry.resolve_method("custom").geometry is not provider


def test_import_and_group_registration_do_not_mutate_empty_registry():
    untouched = OperatorRegistry()
    populated = OperatorRegistry()
    register_pointwise(populated)
    assert untouched.resolve_module(nn.ReLU) is None
    assert populated.resolve_module(nn.ReLU) is not None
