"""Data-only checks for explicit default and extension registries."""

import operator
import subprocess
import sys
from types import SimpleNamespace

import torch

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


def test_symbolic_parameter_scale_and_constant_only_negative():
    from lightstream.core.analytical_geometry.tracer import trace_calls

    class Scale(nn.Module):
        def __init__(self):
            super().__init__()
            self.gamma = nn.Parameter(torch.ones(3))

        def forward(self, x):
            return x.mul(self.gamma.reshape(1, -1, 1, 1))

    rules = default_registry()
    result = trace_calls(Scale(), rules)
    reshape = next(call for call in result.calls if call.target == "reshape")
    context = SimpleNamespace(target="reshape", call_id=reshape.call_id)
    assert reshape.registration.geometry.evaluate(context, (3,), (1, -1, 1, 1), spatial=False) == (1, 3, 1, 1)
    with pytest.raises(ValueError, match="spatial grid"):
        reshape.registration.geometry.evaluate(context, (3,), (1, -1, 1, 1), spatial=True)
    indexing = rules.resolve_function(operator.getitem).geometry
    assert indexing.evaluate(context, (3, 4), (1,), spatial=False) == (4,)
    with pytest.raises(ValueError, match="integer index"):
        indexing.evaluate(context, (3, 4), (slice(None),), spatial=False)


def test_import_order_keeps_registries_isolated():
    script = """
import importlib, sys
first, second = sys.argv[1:]
importlib.import_module(first)
from lightstream.core.registry import OperatorRegistry
from torch import nn
registry = OperatorRegistry()
registry.register_module(nn.ReLU, geometry=object())
before = registry.resolve_module(nn.ReLU)
importlib.import_module(second)
assert registry.resolve_module(nn.ReLU) is before
assert OperatorRegistry().resolve_module(nn.ReLU) is None
"""
    names = ("lightstream.core.registry", "lightstream.core.defaults")
    for first, second in (names, names[::-1]):
        subprocess.run([sys.executable, "-c", script, first, second], check=True)


def test_constant_reshape_rejects_unbound_keyword_dimensions():
    provider = default_registry().resolve_method("reshape").geometry
    context = SimpleNamespace(target="reshape", call_id="reshape_1")
    for arguments, kwargs in (((), (("size", (1,)),)),
                              ((1,), (("shape", (1,)),)),
                              ((), (("size", (1,)), ("size", (1,))))):
        with pytest.raises(ValueError) as error:
            provider.evaluate(context, (1,), arguments, spatial=False, kwargs=kwargs)
        assert all(part in str(error.value) for part in ("reshape", "reshape_1", "Remedy"))
    with pytest.raises(TypeError):
        provider.evaluate(context, (1,), (1,))
