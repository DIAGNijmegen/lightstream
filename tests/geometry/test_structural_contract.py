"""Data-only structural geometry checks; no model or tensor execution."""

from dataclasses import replace

import pytest

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
from lightstream.core.analytical_geometry.operators.pointwise import (
    PointwiseGeometry, validate_layer_norm,
)
from lightstream.core.analytical_geometry.operators.structural import (
    MergeGeometry, PermuteGeometry, reshape_constant,
)
from lightstream.core.analytical_geometry.spatial import Spatial
from lightstream.core.geometry import Lost


pytestmark = pytest.mark.cpu_safe


def grid():
    return Spatial(16, 20, 4, (2, 2), (0, 0), Lost(1, 2, 3, 1))


def call(args, kwargs=(), bindings=None, configuration=None):
    if bindings is None:
        bindings = (SpatialOperand("x", grid()),)
    return OperatorContext("merge", "call_1", args, kwargs, bindings, configuration)


def test_intersection_and_both_dependencies_for_sigmoid_branch():
    left = grid()
    right = replace(left, lost=Lost(3, 1, 2, 4))
    context = call((Operand("x"),), (("other", Operand("sigmoid")),),
                   (SpatialOperand("x", left), SpatialOperand("sigmoid", right)))
    provider = MergeGeometry("multiply")
    result = provider.forward(context)
    assert result.output.lost == Lost(3, 2, 3, 4)
    lost = Lost(4, 3, 5, 6)
    dependencies = provider.backward(context, result, lost).dependencies
    assert [(item.binding_id, item.lost) for item in dependencies] == [("x", lost), ("sigmoid", lost)]
    assert provider.output_size(((16, 20), (16, 20)), None) == (16, 20)
    with pytest.raises(ValueError, match="matching"):
        provider.output_size(((16, 20), (16, 21)), None)


def test_repeated_and_scalar_bindings():
    add = MergeGeometry("add")
    repeated = call((Operand("x"), Operand("x")))
    result = add.forward(repeated)
    assert result.output == grid()
    assert [item.binding_id for item in add.backward(repeated, result, Lost(0, 0, 0, 0)).dependencies] == ["x"]
    scalar = call((), (("input", 0), ("other", Operand("x"))))
    assert add.forward(scalar).output == grid()
    for constant in (1, 2, 1.5, (4, 1, 1)):
        assert add.forward(call((Operand("x"), constant))).output == grid()
        assert add.forward(call((constant, Operand("x")))).output == grid()
    multiply = MergeGeometry("multiply")
    for constant in (3.0, (4, 1, 1), (1,)):
        assert multiply.forward(call((Operand("x"), constant))).output == grid()
    for constant in ((4, 16, 1), (2, 1, 1), (1, 1, 1, 1, 1)):
        for provider in (add, multiply):
            with pytest.raises(UnsupportedGeometryError, match="broadcast"):
                provider.forward(call((Operand("x"), constant)))


def test_incompatible_grid_is_actionable_and_resampled_rule_preserved():
    provider = MergeGeometry("add")
    shifted = replace(grid(), origin=(2, 0))
    bindings = (SpatialOperand("x", grid()), SpatialOperand("y", shifted))
    context = call((Operand("x"), Operand("y")), bindings=bindings)
    with pytest.raises(UnsupportedGeometryError, match="call_1.*incompatible"):
        provider.forward(context)
    resampled = replace(shifted, resampled=True)
    aligned = replace(context, operands=(bindings[0], SpatialOperand("y", resampled)))
    assert provider.forward(aligned).output.resampled
    for operands in ((grid(), replace(resampled, phase=(2, 0))),
                     (replace(resampled, phase=(2, 0)), grid())):
        bad = replace(context, operands=tuple(SpatialOperand(name, value)
                                             for name, value in zip(("x", "y"), operands)))
        with pytest.raises(UnsupportedGeometryError, match="incompatible"):
            provider.forward(bad)
    for changed in (replace(grid(), channels=5), replace(grid(), stride=(1, 2)),
                    replace(grid(), layout="NHWC"), replace(grid(), width=21)):
        with pytest.raises(UnsupportedGeometryError, match="incompatible"):
            provider.forward(replace(context, operands=(bindings[0], SpatialOperand("y", changed))))


def test_permutation_exposes_channel_last_and_returns_borders():
    provider = PermuteGeometry()
    context = call((Operand("x"),), configuration=(0, 2, 3, 1))
    result = provider.forward(context)
    assert result.output == replace(grid(), layout="NHWC")
    assert result.output.layout[-1] == "C" and result.output.channels == 4
    lost = Lost(2, 3, 4, 5)
    assert provider.backward(context, result, lost).dependencies[0].lost == lost
    for axes in ((0, 2, 2, 1), (0, 1, 2), (0, 1, 2, -1)):
        with pytest.raises(UnsupportedGeometryError, match="permutation"):
            provider.forward(replace(context, configuration=axes))


def test_static_constant_reshape_and_rejection():
    context = call((Operand("x"), 0))
    assert reshape_constant(context, (4,), (1, -1, 1, 1)) == (1, 4, 1, 1)
    assert reshape_constant(context, (4,), ((4, 1, 1),)) == (4, 1, 1)
    for dimensions in ((-1, -1), (3, 2), (0, -1), (1.0, 4)):
        with pytest.raises(UnsupportedGeometryError, match="reshape"):
            reshape_constant(context, (4,), dimensions)


def test_permuted_grid_composes_with_channel_layer_norm_validator():
    permutation = PermuteGeometry()
    permute_call = call((Operand("x"),), configuration=(0, 2, 3, 1))
    channel_last = permutation.forward(permute_call).output
    norm = PointwiseGeometry(validate=validate_layer_norm)
    norm_call = OperatorContext(
        "layer_norm", "norm_1", (Operand("features"),), (),
        (SpatialOperand("features", channel_last),), (4,),
    )
    result = norm.forward(norm_call)
    assert result.output == channel_last
    lost = Lost(2, 3, 4, 5)
    dependencies = norm.backward(norm_call, result, lost).dependencies
    assert len(dependencies) == 1
    assert dependencies[0].binding_id == "features"
    assert dependencies[0].lost == lost
    for shape in ((20, 4), (5,)):
        with pytest.raises(UnsupportedGeometryError, match="norm_1.*channel axis"):
            norm.forward(replace(norm_call, configuration=shape))
    channels_first = replace(norm_call, operands=(SpatialOperand("features", grid()),))
    with pytest.raises(UnsupportedGeometryError, match="norm_1.*channel axis"):
        norm.forward(channels_first)


def test_decoder_skip_phase_from_even_pooling_and_odd_sizes():
    from lightstream.core.analytical_geometry.errors import UnsupportedTileError
    from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
    from lightstream.core.analytical_geometry.operators.spatial.window import window_geometry

    provider = MergeGeometry("add")
    for size in (10, 11):
        source = Spatial(size, size, 4, (1, 1), (0, 0), Lost(0, 0, 0, 0))
        pooled = window_geometry(source, 2, 2, 0, 1, 4)
        context = OperatorContext("resize", "up", (Operand("pooled"),), (),
                                  (SpatialOperand("pooled", pooled),), ("nearest", 2, None))
        resized = InterpolationGeometry().forward(context).output
        assert resized.origin == (1, 1) and resized.phase == (0, 0)
        for left, right in ((source, resized), (resized, source)):
            merge = call((Operand("x"), Operand("y")),
                         bindings=(SpatialOperand("x", left), SpatialOperand("y", right)))
            if size == 10:
                assert provider.forward(merge).output.phase == (0, 0)
            else:
                with pytest.raises(UnsupportedTileError, match="different tile extents"):
                    provider.forward(merge)
