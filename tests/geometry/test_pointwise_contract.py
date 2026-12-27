"""Data-only checks for pointwise geometry and call-local validation."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lightstream.core.analytical_geometry.binding import _reducer_channel, _validate_reducer_channel
from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.base import (
    Operand, OperandDependency, OperatorContext, SpatialOperand,
)
from lightstream.core.analytical_geometry.operators.pointwise import (
    LinearGeometry, PointwiseGeometry, validate_batch_norm,
    validate_channel_layer_norm, validate_dropout, validate_layer_norm,
)
from lightstream.core.analytical_geometry.spatial import Spatial
from lightstream.core.defaults import production_registry
from lightstream.core.reducers import AdditiveReducer
from lightstream.core.geometry import Lost


pytestmark = pytest.mark.cpu_safe


def grid(layout="NCHW"):
    return Spatial(31, 29, 4, (2, 3), (1, -2), Lost(1, 2, 3, 4), layout, True)


def context(configuration=None, source=None, keyword=False):
    operand = Operand("image")
    return OperatorContext(
        "example.target", "call_2", () if keyword else (operand,),
        (("input", operand),) if keyword else (),
        (SpatialOperand("image", source or grid()),), configuration,
    )


def test_reducer_channel_requires_one_nchw_field_and_exclusive_consumers():
    """Only the auxiliary input gets its missing axis restored before replay."""
    image = object()
    node = SimpleNamespace(name="attention")
    reducer = Mock(spec=AdditiveReducer)
    user = SimpleNamespace(op="call_module", target="reduce", args=(image, node, node))
    node.users = (user,)
    graph = SimpleNamespace(graph=SimpleNamespace(nodes=(node,)), get_submodule=lambda name: reducer)

    def selection(index):
        return SimpleNamespace(call_id=node.name, args=(Operand("image"), index), kwargs=())

    call = selection((slice(None), 0))
    assert _reducer_channel(call, graph)
    for index in ((slice(None), 1), (slice(1), 0), (slice(None), False), (slice(None), 0, 0)):
        assert not _reducer_channel(selection(index), graph)
    user.args = (node, image)
    assert not _reducer_channel(call, graph)
    user.args = (image, node)
    node.users = (user, SimpleNamespace(op="output"))
    assert not _reducer_channel(call, graph)

    _validate_reducer_channel(context(), replace(grid(), channels=1))
    for invalid in (grid(), replace(grid("NHWC"), channels=1)):
        with pytest.raises(UnsupportedGeometryError, match="single NCHW channel"):
            _validate_reducer_channel(context(), invalid)


def test_new_activation_preserves_complete_grid_and_dependencies():
    registry = production_registry()
    assert isinstance(registry.resolve_function(torch.nn.functional.softplus).geometry, PointwiseGeometry)
    relu = registry.resolve_function(torch.relu)
    assert relu is not None
    assert registry.resolve_function(torch.relu_) is None
    assert relu.cache_identity != registry.resolve_function(torch.sigmoid).cache_identity
    provider = relu.geometry
    assert isinstance(provider, PointwiseGeometry)
    call = context(keyword=True)
    result = provider.forward(call)
    assert result.output == grid()
    assert result.alignment == (1, 1)
    assert provider.output_size(((63, 79),), result.size_metadata) == (63, 79)
    lost = Lost(2, 1, 4, 3)
    assert provider.backward(call, result, lost).dependencies == (OperandDependency("image", lost),)


def test_pointwise_rejects_missing_or_multiple_spatial_inputs():
    provider = PointwiseGeometry()
    call = context()
    for invalid in (
        replace(call, args=(), operands=()),
        replace(call, args=(Operand("image"), Operand("other")),
                operands=call.operands + (SpatialOperand("other", grid()),)),
    ):
        with pytest.raises(UnsupportedGeometryError, match="call_2.*one spatial input"):
            provider.forward(invalid)


def test_linear_changes_only_channels_and_keeps_backward_borders():
    source = grid("NHWC")
    call = context(SimpleNamespace(in_features=4, out_features=7), source)
    provider = LinearGeometry()
    result = provider.forward(call)
    assert result.output == replace(source, channels=7)
    lost = Lost(2, 0, 1, 3)
    assert provider.backward(call, result, lost).dependencies == (OperandDependency("image", lost),)
    for bad_source, in_features in ((grid(), 4), (source, 5)):
        with pytest.raises(UnsupportedGeometryError, match="call_2.*trailing channel"):
            provider.forward(context(SimpleNamespace(in_features=in_features, out_features=7), bad_source))


def batch_norm(**changes):
    values = dict(training=False, track_running_stats=True, running_mean=object(),
                  running_var=object(), num_features=4)
    values.update(changes)
    return SimpleNamespace(**values)


def test_batch_norm_requires_fixed_statistics_layout_and_channels():
    provider = PointwiseGeometry(validate=validate_batch_norm)
    assert provider.forward(context(batch_norm())).output == grid()
    for config in (batch_norm(training=True), batch_norm(track_running_stats=False),
                   batch_norm(running_mean=None), batch_norm(running_var=None),
                   batch_norm(num_features=5)):
        with pytest.raises(UnsupportedGeometryError, match="example.target.*call_2"):
            provider.forward(context(config))
    with pytest.raises(UnsupportedGeometryError, match="NCHW"):
        provider.forward(context(batch_norm(), grid("NHWC")))


@pytest.mark.parametrize("shape", [4, (4,), [4]])
def test_layer_norm_accepts_only_trailing_channel(shape):
    provider = PointwiseGeometry(validate=validate_layer_norm)
    source = grid("NHWC")
    assert provider.forward(context(shape, source)).output == source
    for bad_shape, bad_source in (((4, 1), source), ((5,), source), ((4,), grid())):
        with pytest.raises(UnsupportedGeometryError, match="call_2.*channel axis"):
            provider.forward(context(bad_shape, bad_source))


def test_channel_layer_norm_and_dropout_validation():
    norm = PointwiseGeometry(validate=validate_channel_layer_norm)
    assert norm.forward(context(SimpleNamespace(num_channels=4))).output == grid()
    for source, channels in ((grid(), 5), (grid("NHWC"), 4)):
        with pytest.raises(UnsupportedGeometryError, match="call_2.*NCHW"):
            norm.forward(context(SimpleNamespace(num_channels=channels), source))
    dropout = PointwiseGeometry(validate=validate_dropout)
    assert dropout.forward(context(SimpleNamespace(training=False))).output == grid()
    with pytest.raises(UnsupportedGeometryError, match="call_2.*eval mode"):
        dropout.forward(context(SimpleNamespace(training=True)))
