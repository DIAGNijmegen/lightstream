"""Explicit, independent operator registrations for preparation.

Registries start empty and importing this module does not register defaults. A
copy has its own mappings; geometry providers are shared and must not contain
per-analysis state. Providers own their configuration and versioning. The
``cache_identity`` identifies the target as well as the provider; cache code
must additionally fingerprint provider configuration and any relevant inputs.

``register_module(Target, geometry=provider)`` registers directly; omitting
``geometry`` returns an instance-bound decorator for a zero-argument provider
class. Functions and methods behave likewise. Streaming-layer decorators
instead decorate the layer class, whose ``reference_type`` identifies its
native module. Registration never changes the decorated definition.
"""

from dataclasses import dataclass
import inspect
from typing import Any

import torch.nn as nn


def _identity(value: Any) -> str:
    """Return a qualified identity suitable for inclusion in a cache key."""
    if isinstance(value, str):
        return value
    if isinstance(value, type) or hasattr(value, "__qualname__"):
        target = value
    else:
        target = type(value)
    module = getattr(target, "__module__", None)
    if module is None and hasattr(target, "__objclass__"):
        module = target.__objclass__.__module__
    return f"{module}.{target.__qualname__}"


@dataclass(frozen=True)
class OperatorRegistration:
    """A target and its stateless provider and optional specialized layer."""

    kind: str
    target: Any
    geometry: Any
    leaf: bool = False
    include_subclasses: bool = False
    streaming_layer: type | None = None
    module_configuration: Any = None

    @property
    def cache_identity(self) -> tuple:
        """Identify the target and provider; configuration is fingerprinted separately."""
        return (
            self.kind,
            _identity(self.target),
            _identity(self.geometry),
            getattr(self.geometry, "version", None),
            _identity(self.streaming_layer) if self.streaming_layer else None,
        )


class OperatorRegistry:
    """Own explicit operator rules; no registry is modified by imports.

    Exact module types take precedence over opted-in base classes. Multiple
    inherited candidates are rejected rather than relying on registration order.
    Function targets are matched by identity and method targets by exact name.
    """

    def __init__(self) -> None:
        self._modules = {}
        self._functions = {}
        self._methods = {}

    def copy(self) -> "OperatorRegistry":
        """Return a registry with independent mappings and shared providers."""
        result = type(self)()
        result._modules = self._modules.copy()
        result._functions = self._functions.copy()
        result._methods = self._methods.copy()
        return result

    def _insert(self, kind, targets, geometry, *, leaf=False,
                include_subclasses=False, streaming_layer=None, module_configuration=None, replace=False):
        if geometry is None:
            raise ValueError("A geometry provider is required")
        if module_configuration is not None and not callable(module_configuration):
            raise TypeError("module_configuration must be callable")
        mapping = getattr(self, f"_{kind}s")
        targets = tuple(targets)
        if not targets:
            raise ValueError("At least one target is required")
        if len(set(targets)) != len(targets):
            raise ValueError("Duplicate target in registration")
        for target in targets:
            if kind == "module" and (not isinstance(target, type) or not issubclass(target, nn.Module)):
                raise TypeError("Module target must be an nn.Module type")
            if kind == "function" and not (
                inspect.isfunction(target) or inspect.isbuiltin(target)
                or inspect.ismethoddescriptor(target)
            ):
                raise TypeError("Function target must be a stable function or method descriptor")
            if kind == "method" and (not isinstance(target, str) or not target):
                raise TypeError("Method target must be a nonempty string")
            if target in mapping and kind == "function" and mapping[target].target is not target:
                raise ValueError(f"Ambiguous {kind} target: {target!r}")
            if target in mapping and not replace:
                raise ValueError(f"Duplicate {kind} target: {target!r}")
            for existing in (*mapping, *targets):
                if existing != target and _identity(existing) == _identity(target):
                    raise ValueError(f"Ambiguous {kind} cache identity: {_identity(target)}")
        for target in targets:
            mapping[target] = OperatorRegistration(kind, target, geometry, leaf,
                                                   include_subclasses, streaming_layer, module_configuration)

    def _register(self, kind, targets, geometry, **options):
        if geometry is None:
            def decorator(provider_type):
                self._insert(kind, targets, provider_type(), **options)
                return provider_type
            return decorator
        self._insert(kind, targets, geometry, **options)

    def register_module(self, target, geometry=None, *, leaf=False, include_subclasses=False, module_configuration=None, replace=False):
        """Register one module type, or decorate its zero-argument provider.

        ``module_configuration`` may describe the module's geometry options
        using deterministic, data-only values. It is called during preparation.
        """
        return self._register("module", (target,), geometry, leaf=leaf,
                              include_subclasses=include_subclasses, module_configuration=module_configuration, replace=replace)

    def register_modules(self, *targets, geometry, leaf=False, include_subclasses=False, module_configuration=None, replace=False):
        """Register several module types atomically with the same provider."""
        if geometry is None:
            raise ValueError("A geometry provider is required")
        return self._register("module", targets, geometry, leaf=leaf,
                              include_subclasses=include_subclasses, module_configuration=module_configuration, replace=replace)

    def register_function(self, target, geometry=None, *, replace=False):
        """Register an exact function target, or decorate its provider."""
        return self._register("function", (target,), geometry, replace=replace)

    def register_functions(self, *targets, geometry, replace=False):
        """Register several function targets atomically."""
        if geometry is None:
            raise ValueError("A geometry provider is required")
        return self._register("function", targets, geometry, replace=replace)

    def register_method(self, target, geometry=None, *, replace=False):
        """Register an exact FX method name, or decorate its provider."""
        return self._register("method", (target,), geometry, replace=replace)

    def register_methods(self, *targets, geometry, replace=False):
        """Register several FX method names atomically."""
        if geometry is None:
            raise ValueError("A geometry provider is required")
        return self._register("method", targets, geometry, replace=replace)

    def register_streaming_layer(self, layer=None, geometry=None, *, leaf=False,
                                 include_subclasses=False, module_configuration=None, replace=False):
        """Register a specialized class using its native ``reference_type``.

        With ``layer`` omitted, return a decorator for the specialized class.
        """
        def register(cls):
            if not isinstance(cls, type):
                raise TypeError("Streaming layer must be a class")
            target = getattr(cls, "reference_type", None)
            self._insert("module", (target,), geometry, leaf=leaf,
                         include_subclasses=include_subclasses,
                         streaming_layer=cls, module_configuration=module_configuration, replace=replace)
            return cls
        if geometry is None:
            raise ValueError("A geometry provider is required for a streaming layer")
        return register if layer is None else register(layer)

    def resolve_module(self, target):
        """Resolve a module instance or type, rejecting ambiguous inherited rules."""
        module_type = target if isinstance(target, type) else type(target)
        if module_type in self._modules:
            return self._modules[module_type]
        candidates = [rule for cls, rule in self._modules.items()
                      if rule.include_subclasses and issubclass(module_type, cls)]
        if len(candidates) > 1:
            raise ValueError(f"Ambiguous module target: {module_type!r}")
        return candidates[0] if candidates else None

    def resolve_function(self, target):
        """Resolve an exact FX function target, or return None."""
        rule = self._functions.get(target)
        return rule if rule is not None and rule.target is target else None

    def resolve_method(self, target):
        """Resolve an exact FX method name, or return None."""
        return self._methods.get(target)
