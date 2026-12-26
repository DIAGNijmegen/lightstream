"""Symbolic-only cache identity controls."""

import pytest
from torch import nn
from torch.fx import Proxy

from lightstream.core.analytical_geometry.binding import bind_calls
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
    assert first != key(Symbolic(2))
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
