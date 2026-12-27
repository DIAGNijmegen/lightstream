"""Symbolic-only cache identity controls."""

import pytest
from torch import nn
from torch.fx import Proxy

from lightstream.core.analytical_geometry.binding import bind_calls
from lightstream.core.analytical_geometry.cache import _fingerprint_location
from lightstream.core.analytical_geometry.cache_fingerprint import analytical_fingerprint
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import default_registry

pytestmark = pytest.mark.cpu_safe


class Symbolic(nn.Module):
    def __init__(self, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 3, stride=stride, padding=1)

    def forward(self, image):
        if not isinstance(image, Proxy):
            raise AssertionError("symbolic tracing only")
        return self.conv(image)


def key(model):
    trace = trace_calls(model, default_registry())
    return analytical_fingerprint(trace, bind_calls(trace), (16, 20), 3)


def test_fingerprint_is_data_and_changes_with_stride():
    first = key(Symbolic(1))
    assert type(first) is tuple


    changed = key(Symbolic(2))
    assert first != changed
    assert _fingerprint_location(first, changed) == "registrations[0]"
    assert _fingerprint_location((), changed) == "root"
    assert first == key(Symbolic(1))


def test_rejects_nonpositive_tile():
    trace = trace_calls(Symbolic(), default_registry())
    with pytest.raises(ValueError, match="positive"):
        analytical_fingerprint(trace, bind_calls(trace), (0, 20), 3)


def test_data_tags_containers_and_rejects_cycles():
    from torch.fx.immutable_collections import immutable_dict, immutable_list
    from lightstream.core.analytical_geometry.cache_fingerprint import _data

    assert _data(True) != _data(1)
    assert _data(immutable_list([1, 2])) == _data([1, 2])
    assert _data(immutable_dict({"a": slice(1, None)})) == _data({"a": slice(1, None)})
    recursive = []
    recursive.append(recursive)
    with pytest.raises(ValueError, match="cyclic"):
        _data(recursive)
    with pytest.raises(ValueError, match="unverifiable"):
        _data(object())


def test_training_mode_changes_identity():
    training = Symbolic()
    evaluation = Symbolic().eval()
    assert key(training) != key(evaluation)


def test_provider_version_is_required():
    from dataclasses import replace
    trace = trace_calls(Symbolic(), default_registry())
    calls = bind_calls(trace)
    provider = calls[0].registration.geometry
    class Unversioned:
        pass
    altered = replace(trace.calls[0], registration=replace(trace.calls[0].registration,
                                                           geometry=Unversioned()))
    changed = replace(trace, calls=(altered,))
    with pytest.raises(ValueError, match="version required"):
        analytical_fingerprint(changed, calls, (16, 20), 3)


def test_operand_order_changes_fingerprint_with_same_targets():
    import operator

    class Branches(nn.Module):
        def __init__(self, reverse):
            super().__init__()
            self.left = nn.ReLU()
            self.right = nn.Sigmoid()
            self.reverse = reverse

        def forward(self, image):
            left, right = self.left(image), self.right(image)
            return operator.add(right, left) if self.reverse else operator.add(left, right)

    assert key(Branches(False)) != key(Branches(True))


def test_targets_with_shared_provider_are_distinct():
    class Activation(nn.Module):
        def __init__(self, activation):
            super().__init__()
            self.activation = activation

        def forward(self, image):
            return self.activation(image)

    assert key(Activation(nn.ReLU())) != key(Activation(nn.Identity()))


def test_ordinary_weight_values_do_not_change_fingerprint():
    import torch

    model = Symbolic()
    before = key(model)
    with torch.no_grad():
        model.conv.weight.fill_(7)
        model.conv.bias.fill_(3)
    assert key(model) == before


def test_scalar_constant_changes_fingerprint():
    class Scale(nn.Module):
        def __init__(self, factor):
            super().__init__()
            self.factor = factor

        def forward(self, image):
            return image * self.factor

    assert key(Scale(2)) != key(Scale(3))


def test_extra_call_configuration_changes_fingerprint():
    trace = trace_calls(Symbolic(), default_registry())
    calls = bind_calls(trace)
    first = analytical_fingerprint(trace, calls, (16, 20), 3, lambda call: ("option", 1))
    second = analytical_fingerprint(trace, calls, (16, 20), 3, lambda call: ("option", 2))
    assert first != second


def test_custom_provider_hook_option_changes_fingerprint_at_same_version():
    from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry

    class CustomProvider(PointwiseGeometry):
        version = 1

        def __init__(self, option):
            super().__init__()
            self.option = option

        def cache_fingerprint(self):
            return ("option", self.option)

    class Activation(nn.Module):
        def __init__(self):
            super().__init__()
            self.activation = nn.Identity()

        def forward(self, image):
            return self.activation(image)

    def fingerprint(option):
        registry = default_registry()
        registry.register_module(nn.Identity, geometry=CustomProvider(option), leaf=True, replace=True)
        trace = trace_calls(Activation(), registry)
        return analytical_fingerprint(trace, bind_calls(trace), (16, 20), 3)

    assert fingerprint(1) != fingerprint(2)


def test_batchnorm_missing_running_stat_changes_identity():
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.BatchNorm2d(3)

        def forward(self, image):
            return self.norm(image)

    model = Network().eval()
    before = key(model)
    model.norm.running_mean = None
    assert key(model) != before


def test_provider_version_change_changes_identity():
    from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry

    class Versioned(PointwiseGeometry):
        def __init__(self, version):
            super().__init__()
            self.version = version

        def cache_fingerprint(self):
            return ()

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.activation = nn.Identity()

        def forward(self, image):
            return self.activation(image)

    def fingerprint(version):
        registry = default_registry()
        registry.register_module(nn.Identity, geometry=Versioned(version), leaf=True, replace=True)
        trace = trace_calls(Network(), registry)
        return analytical_fingerprint(trace, bind_calls(trace), (16, 20), 3)

    assert fingerprint(1) != fingerprint(2)


def test_opaque_external_module_configuration_hook_changes_identity():
    from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry

    class External(nn.Module):
        def __init__(self, option):
            super().__init__()
            self.option = option

        def forward(self, image):
            raise AssertionError("opaque module must not execute")

    def fingerprint(option):
        registry = default_registry()
        registry.register_module(External, geometry=PointwiseGeometry(), leaf=True)
        trace = trace_calls(External(option), registry)
        calls = bind_calls(trace)
        return analytical_fingerprint(trace, calls, (16, 20), 3,
                                      lambda call: ("option", call.configuration.option))

    assert fingerprint(1) != fingerprint(2)
