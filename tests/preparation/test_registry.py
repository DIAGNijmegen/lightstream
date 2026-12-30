"""Independent checks of the isolated operator registry."""

import subprocess
import sys

import torch

import pytest
import torch.nn as nn

from lightstream.core.registry import OperatorRegistry


class Provider:
    version = 1


class OtherProvider:
    version = 2


class Base(nn.Module):
    pass


class Child(Base):
    pass


pytestmark = pytest.mark.cpu_safe


def test_exact_inherited_and_ambiguous():
    class Another(nn.Module):
        pass

    class Both(Base, Another):
        pass

    registry = OperatorRegistry()
    registry.register_module(Base, geometry=Provider())
    assert registry.resolve_module(Child) is None
    registry.register_module(Base, geometry=Provider(), include_subclasses=True, replace=True)
    assert registry.resolve_module(Child).target is Base
    registry.register_module(Another, geometry=Provider(), include_subclasses=True)
    with pytest.raises(ValueError, match="Ambiguous"):
        registry.resolve_module(Both)
    registry.register_module(Both, geometry=OtherProvider())
    assert isinstance(registry.resolve_module(Both).geometry, OtherProvider)


def test_copy_replacement_and_atomic_bulk():
    original = OperatorRegistry()
    original.register_module(Base, geometry=Provider())
    left, right = original.copy(), original.copy()
    left.register_module(Base, geometry=OtherProvider(), replace=True)
    right.register_module(Base, geometry=Provider(), replace=True)
    assert isinstance(left.resolve_module(Base).geometry, OtherProvider)
    assert isinstance(right.resolve_module(Base).geometry, Provider)
    assert isinstance(original.resolve_module(Base).geometry, Provider)
    with pytest.raises(ValueError, match="Duplicate"):
        left.register_modules(Child, Base, geometry=Provider())
    assert left.resolve_module(Child) is None
    with pytest.raises(ValueError, match="Duplicate"):
        left.register_modules(Child, Child, geometry=Provider())


def test_decorators_and_separate_target_kinds():
    registry, untouched = OperatorRegistry(), OperatorRegistry()

    def function(value):
        return value

    @registry.register_module(Base, leaf=True)
    class ModuleProvider(Provider):
        pass

    @registry.register_function(function)
    class FunctionProvider(Provider):
        pass

    @registry.register_method("view")
    class MethodProvider(Provider):
        pass

    @registry.register_streaming_layer(geometry=Provider())
    class StreamingChild:
        reference_type = Child

    assert isinstance(registry.resolve_module(Base).geometry, ModuleProvider)
    assert registry.resolve_module(Base).leaf
    assert isinstance(registry.resolve_function(function).geometry, FunctionProvider)
    assert isinstance(registry.resolve_method("view").geometry, MethodProvider)
    assert registry.resolve_module(Child).streaming_layer is StreamingChild
    assert untouched.resolve_module(Base) is None
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register_module(Base)(ModuleProvider)
    assert ModuleProvider.__name__ == "ModuleProvider"


def test_identities_distinguish_targets_and_provider_versions():
    registry = OperatorRegistry()
    provider = Provider()
    registry.register_modules(Base, Child, geometry=provider)
    first = registry.resolve_module(Base).cache_identity
    assert first != registry.resolve_module(Child).cache_identity
    registry.register_module(Base, geometry=OtherProvider(), replace=True)
    assert first != registry.resolve_module(Base).cache_identity


def test_import_order_does_not_mutate_existing_registry():
    script = """
import importlib
import sys
import torch.nn as nn

first, second = sys.argv[1:]
importlib.import_module(first)
from lightstream.core.registry import OperatorRegistry
registry = OperatorRegistry()
registry.register_module(nn.ReLU, geometry=object())
before = registry.resolve_module(nn.ReLU)
importlib.import_module(second)
assert registry.resolve_module(nn.ReLU) is before
assert OperatorRegistry().resolve_module(nn.ReLU) is None
"""
    names = ("lightstream.core.registry", "lightstream.core.analytical_geometry.spatial")
    for first, second in (names, names[::-1]):
        subprocess.run([sys.executable, "-c", script, first, second], check=True)


def test_function_identity_versions_and_collisions():
    registry = OperatorRegistry()
    provider = Provider()
    registry.register_functions(torch.relu, torch.sigmoid, geometry=provider)
    assert registry.resolve_function(torch.relu).cache_identity != registry.resolve_function(torch.sigmoid).cache_identity
    changed = Provider()
    changed.version = 2
    before = registry.resolve_function(torch.relu).cache_identity
    registry.register_function(torch.relu, geometry=changed, replace=True)
    assert before != registry.resolve_function(torch.relu).cache_identity
    first = lambda value: value
    second = lambda value: value
    registry.register_function(first, geometry=provider)
    with pytest.raises(ValueError, match="Ambiguous.*identity"):
        registry.register_function(second, geometry=provider)


def test_invalid_bulk_and_streaming_layer():
    registry = OperatorRegistry()
    for register, target in ((registry.register_modules, Base),
                             (registry.register_functions, torch.relu),
                             (registry.register_methods, "view")):
        with pytest.raises(ValueError, match="geometry"):
            register(target, geometry=None)
    class Layer:
        reference_type = Base
    with pytest.raises(TypeError, match="class"):
        registry.register_streaming_layer(Layer(), geometry=Provider())


def test_function_targets_reject_stateful_callables_and_support_descriptors():
    from dataclasses import dataclass
    from functools import partial
    import operator

    @dataclass(frozen=True)
    class CallableObject:
        value: int

        def __call__(self, value):
            return value + self.value

    registry = OperatorRegistry()
    for target in (CallableObject(1), partial(operator.add, 1), partial(operator.mul, 2)):
        with pytest.raises(TypeError, match="stable function"):
            registry.register_function(target, geometry=Provider())
        with pytest.raises(TypeError, match="stable function"):
            registry.register_function(target)(Provider)
    registry.register_function(torch.Tensor.relu, geometry=Provider())
    assert registry.resolve_function(torch.Tensor.relu).cache_identity
    assert registry.resolve_function(CallableObject(1)) is None


def test_decorator_keeps_module_configuration_on_only_its_registry():
    registry = OperatorRegistry()
    untouched = registry.copy()
    describe = lambda module: (module.training,)

    @registry.register_module(Base, leaf=True, module_configuration=describe)
    class LocalProvider(Provider):
        pass

    assert registry.resolve_module(Base).module_configuration is describe
    assert untouched.resolve_module(Base) is None
    assert LocalProvider.__name__ == "LocalProvider"
    with pytest.raises(TypeError, match="module_configuration"):
        registry.register_module(Child, geometry=Provider(), module_configuration=1)
    assert registry.resolve_module(Child) is None


def test_copy_preserves_complete_streaming_registration():
    """Copies retain provider identity, leaf policy, configuration and binding."""
    registry = OperatorRegistry()
    provider = Provider()
    describe = lambda module: ("configured",)

    class StreamingBase:
        reference_type = Base

    registry.register_streaming_layer(StreamingBase, geometry=provider, leaf=True,
                                      include_subclasses=True, module_configuration=describe)
    copied = registry.copy()
    original = registry.resolve_module(Base)
    registration = copied.resolve_module(Child)
    assert registration is original
    assert registration.geometry is provider and registration.geometry.version == 1
    assert registration.leaf and registration.include_subclasses
    assert registration.module_configuration is describe
    assert registration.streaming_layer is StreamingBase
    assert registration.cache_identity == original.cache_identity


def test_builtin_activations_share_pointwise_geometry():
    from lightstream.core.defaults import production_registry

    registry = production_registry()
    rules = [registry.resolve_module(target) for target in (nn.ReLU, nn.Sigmoid, nn.Tanh)]
    assert all(rule.leaf for rule in rules)
    assert rules[0].geometry is rules[1].geometry is rules[2].geometry
