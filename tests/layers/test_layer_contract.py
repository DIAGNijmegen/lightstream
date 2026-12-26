"""Static-shape contract checks that do not execute a network."""

import pytest
import torch
from torch import nn

from lightstream.core.layers.base import StreamingLayer
from lightstream.core.registry import OperatorRegistry


pytestmark = pytest.mark.cpu_safe


class ExternalReference(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
        self.register_buffer("offset", torch.tensor([3.0], dtype=torch.float64))


class ExternalLayer(nn.Module):
    reference_type = ExternalReference

    def __init__(self, reference, geometry):
        super().__init__()
        self.reference = reference
        self.geometry = geometry
        self.train(reference.training)

    @classmethod
    def from_reference(cls, module, geometry):
        return cls(module, geometry)

    def to_reference(self):
        return self.reference


class OptionalBaseLayer(ExternalLayer, StreamingLayer):
    """The optional base adds no lifecycle methods."""


def test_optional_base_has_no_dummy_callbacks():
    layer = OptionalBaseLayer.from_reference(ExternalReference(), object())
    for name in ("begin_image", "end_image", "begin_pass", "end_pass", "begin_tile", "end_tile"):
        assert not hasattr(layer, name)


def test_external_layer_round_trip_without_callbacks():
    reference = ExternalReference()
    reference.eval()
    geometry = object()
    layer = ExternalLayer.from_reference(reference, geometry)
    restored = layer.to_reference()
    assert restored is reference
    assert layer.reference.weight is reference.weight
    assert restored.weight is reference.weight
    assert restored.offset is reference.offset
    assert restored.weight.dtype == torch.float64
    assert restored.weight.device == reference.weight.device
    assert not layer.training and not restored.training
    assert layer.geometry is geometry
    for name in ("begin_image", "end_image", "begin_pass", "end_pass", "begin_tile", "end_tile"):
        assert not hasattr(layer, name)


def test_registry_infers_external_layer_direct_and_decorator():
    provider = object()
    direct = OperatorRegistry()
    assert direct.register_streaming_layer(ExternalLayer, geometry=provider) is ExternalLayer
    assert direct.resolve_module(ExternalReference).streaming_layer is ExternalLayer
    decorated = OperatorRegistry()
    assert decorated.register_streaming_layer(geometry=provider)(ExternalLayer) is ExternalLayer
    assert decorated.resolve_module(ExternalReference).streaming_layer is ExternalLayer
