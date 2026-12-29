"""Metadata-only contracts for registered forward planning."""

from dataclasses import replace

import pytest

from lightstream.core.analytical_geometry.forward import (
    ForwardCall, bind_forward_plan, build_forward_plan,
)
from lightstream.core.analytical_geometry.operators.base import (
    ForwardGeometry, GeometryOperator, Operand,
)
from lightstream.core.analytical_geometry.operators.structural import MergeGeometry
from lightstream.core.registry import OperatorRegistration


pytestmark = pytest.mark.cpu_safe


class RectangularScale(GeometryOperator):
    """External size rule with observable evaluation counts."""

    version = 1

    def __init__(self):
        self.size_calls = 0

    def forward(self, context):
        source = context.resolve(context.args[0]).grid
        height, width = context.configuration
        return ForwardGeometry(replace(source, height=source.height * height,
                                       width=source.width * width), (height, width))

    def backward(self, context, forward, output_lost):
        raise AssertionError("forward planning must not invoke backward")

    def output_size(self, input_sizes, metadata):
        self.size_calls += 1
        height, width = input_sizes[0]
        return height * metadata[0], width * metadata[1]


def registration(provider):
    return OperatorRegistration("method", "example", provider)


def call(call_id, source, factors, provider):
    return ForwardCall(call_id, "example", (Operand(source),), (), (source,),
                       factors, registration(provider))


def build(calls, heads=("scaled",), paths=("output",), groups=((0,),)):
    return build_forward_plan(calls, "image", (8, 10), 3, heads, paths,
                              ("tensor",), groups)


def test_custom_rule_rebinds_after_data_copy_and_evaluates_two_images():
    provider = RectangularScale()
    calls = (call("scaled", "image", (2, 3), provider),)
    plan = build(calls)
    # ModelGeometry is reconstructed from its static fields as a cache decoder
    # would do; neither the provider nor configuration appears in its data.
    decoded = replace(plan)
    rebound_provider = RectangularScale()
    rebound = (call("scaled", "image", (2, 3), rebound_provider),)
    bound = bind_forward_plan(decoded, rebound)
    assert bound.output_sizes((7, 11)) == ((14, 33),)
    assert bound.output_sizes((13, 5)) == ((26, 15),)
    assert rebound_provider.size_calls == 2
    assert provider.size_calls == 0
    assert decoded.output_size_transforms[1][-1] == (2, 3)


def test_shared_branch_is_evaluated_once_and_repeated_operand_is_preserved():
    provider = RectangularScale()
    shared = call("scaled", "image", (2, 3), provider)
    merge = ForwardCall("merge", "add", (Operand("scaled"), Operand("scaled")),
                        (), ("scaled",), None, registration(MergeGeometry("add")))
    plan = build((shared, merge), ("scaled", "merge"), ("a", "b"), ((0,), (1,)))
    assert bind_forward_plan(plan, (shared, merge)).output_sizes((9, 7)) == ((18, 21), (18, 21))
    assert provider.size_calls == 1
    assert len(plan.calls[1].inputs) == 1


def test_grouped_heads_keep_paths_and_validate_payload_alignment():
    provider = RectangularScale()
    calls = (call("first", "image", (2, 3), provider),
             call("second", "image", (2, 3), provider))

    def grouped(payloads):
        return build(payloads, ("first", "second"), ("out[0]", "out[1]"), ((0, 1),))

    plan = grouped(calls)
    assert plan.reducer_groups == ((0, 1),)
    assert plan.output_paths == ("out[0]", "out[1]")
    assert bind_forward_plan(plan, calls).output_sizes((9, 7)) == ((18, 21), (18, 21))

    mismatch = (calls[0], call("second", "image", (1, 3), provider))
    with pytest.raises(ValueError, match="^reducer payloads require matching extents$"):
        grouped(mismatch)

    class ShiftedScale(RectangularScale):
        def forward(self, context):
            result = super().forward(context)
            # Equal extents still disagree when the sampling sites differ by half a pixel.
            return replace(result, output=replace(result.output, origin=(1, 0)))

    shifted = (calls[0], call("second", "image", (2, 3), ShiftedScale()))
    with pytest.raises(ValueError, match="^reducer payloads require aligned NCHW grids$"):
        grouped(shifted)


def test_keyword_reference_and_unknown_dimensions_are_checked():
    provider = RectangularScale()
    merge = ForwardCall("merge", "add", (), (("input", Operand("image")),
                        ("other", Operand("image"))), ("image",), None,
                        registration(MergeGeometry("add")))
    plan = build((merge,), ("merge",))
    assert bind_forward_plan(plan, (merge,)).output_sizes((7, 13)) == ((7, 13),)
    bad = call("scaled", "missing", (1, 1), provider)
    with pytest.raises(ValueError, match="unbound"):
        build((bad,))
    with pytest.raises(ValueError, match="positive integer"):
        bind_forward_plan(plan, (merge,)).output_sizes((7, -1))


def test_rebinding_rejects_changed_identity_and_non_data_metadata():
    provider = RectangularScale()
    calls = (call("scaled", "image", (2, 3), provider),)
    plan = build(calls)
    with pytest.raises(ValueError, match="identity mismatch"):
        bind_forward_plan(plan, (replace(calls[0], target="other"),))
    class BadMetadata(RectangularScale):
        def forward(self, context):
            return ForwardGeometry(context.resolve(context.args[0]).grid, object())

    with pytest.raises(TypeError, match="only data"):
        build((call("scaled", "image", (1, 1), BadMetadata()),))


def test_trace_entry_preserves_head_metadata_and_rebinds(monkeypatch):
    from types import SimpleNamespace
    from lightstream.core.analytical_geometry import binding
    from lightstream.core.analytical_geometry.forward import plan_resolved_trace

    provider = RectangularScale()
    calls = (call("scaled", "image", (2, 3), provider),)
    trace = SimpleNamespace(image="image", heads=("scaled", "scaled"),
                            paths=("spatial", "reducer[0]"),
                            output_spec=("tuple", (("tensor",), ("tensor",))),
                            head_groups=((0,), (1,)))
    monkeypatch.setattr(binding, "bind_calls", lambda value: calls)
    plan, resolved = plan_resolved_trace(trace, (8, 10), 3)
    assert resolved[0].registration is calls[0].registration
    assert plan.geometry.output_paths == trace.paths
    assert plan.geometry.reducer_groups == trace.head_groups
    assert plan.output_sizes((7, 11)) == ((14, 33), (14, 33))
    rebound, _ = plan_resolved_trace(trace, (8, 10), 3, plan.geometry)
    assert rebound.output_sizes((13, 5)) == ((26, 15), (26, 15))


def test_symbolic_trace_to_rebound_plan_with_masked_reducer():
    import copy
    from torch import nn
    from torch.fx import Proxy
    from lightstream.core.analytical_geometry.forward import plan_resolved_trace
    from lightstream.core.analytical_geometry.tracer import trace_calls
    from lightstream.core.defaults import default_registry
    from lightstream.core.reducers import SoftmaxAttentionReducer

    class SymbolicNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Conv2d(3, 3, 1, stride=(2, 3))
            self.activation = nn.ReLU()
            self.reducer = SoftmaxAttentionReducer()

        def forward(self, image, mask=None):
            if not isinstance(image, Proxy):
                raise AssertionError("only symbolic tracing is allowed")
            projected = self.project(image)
            activated = self.activation(self.activation(projected))
            return [activated, {"pool": self.reducer(activated, activated, mask=mask)}]

    trace = trace_calls(SymbolicNetwork(), default_registry())
    bound, calls = plan_resolved_trace(trace, (16, 18), 3)
    assert trace.mask is not None
    assert bound.geometry.output_paths == ("[0]", "[1].pool[0]", "[1].pool[1]")
    assert bound.geometry.reducer_groups == ((0,), (1, 2))
    assert bound.geometry.required_input_alignment == (2, 3)
    assert len(calls) == 3
    assert bound.output_sizes((17, 23)) == ((9, 8),) * 3
    artifact = copy.deepcopy(bound.geometry)
    rebound, rebound_calls = plan_resolved_trace(trace, (16, 18), 3, artifact)
    assert len(rebound_calls) == 3
    assert rebound.output_sizes((24, 31)) == ((12, 11),) * 3
    assert artifact.output_size_transforms == bound.geometry.output_size_transforms


@pytest.mark.parametrize("changes, error", [
    ({"stride": (0, 1)}, "stride"),
    ({"origin": (object(), 0)}, "origin"),
    ({"phase": (True, 0)}, "phase"),
    ({"height": 2.0}, "integers"),
    ({"layout": "invalid"}, "layout"),
    ({"resampled": 1}, "boolean"),
])
def test_provider_grid_rejects_non_data_and_invalid_fields(changes, error):
    class InvalidGrid(RectangularScale):
        def forward(self, context):
            return ForwardGeometry(replace(context.resolve(context.args[0]).grid, **changes))

    with pytest.raises((TypeError, ValueError), match=error):
        build((call("scaled", "image", (1, 1), InvalidGrid()),))


def test_provider_grid_rejects_spatial_subclass():
    from lightstream.core.analytical_geometry.spatial import Spatial

    class ExtendedSpatial(Spatial):
        pass

    class InvalidGrid(RectangularScale):
        def forward(self, context):
            source = context.resolve(context.args[0]).grid
            return ForwardGeometry(ExtendedSpatial(**vars(source)))

    with pytest.raises(TypeError, match="exact Spatial"):
        build((call("scaled", "image", (1, 1), InvalidGrid()),))


def test_stateful_tuple_is_rejected_at_size_boundary():
    class StatefulTuple(tuple):
        pass

    tile = StatefulTuple((8, 10))
    tile.provider = RectangularScale()
    with pytest.raises(ValueError, match="tile_size"):
        build_forward_plan((), "image", tile, 3, ("image",), ("output",),
                           ("tensor",), ((0,),))


def test_provider_cannot_mutate_another_call_or_input_grid():
    class MutatingProvider(RectangularScale):
        def forward(self, context):
            source = context.resolve(context.args[0]).grid
            source.lost.left = 2
            return ForwardGeometry(replace(source, lost=type(source.lost)(0, 0, 0, 0)))

    mutating = call("first", "image", (1, 1), MutatingProvider())
    sibling = call("second", "image", (1, 1), RectangularScale())
    plan = build((mutating, sibling), ("first", "second"), ("a", "b"), ((0,), (1,)))
    assert plan.input_grids[0].lost.left == 0
    assert plan.calls[0].inputs[0].lost.left == 0
    assert plan.calls[1].inputs[0].lost.left == 0
    assert plan.output_grids[1].lost.left == 0


class LegacySpatialCopy(GeometryOperator):
    """Reconstruct the pre-phase fields like an existing external provider."""

    version = 1

    def forward(self, context):
        from lightstream.core.analytical_geometry.spatial import Spatial

        source = context.operands[0].grid
        changes = context.configuration or {}
        fields = dict(height=source.height, width=source.width, channels=source.channels,
                      stride=source.stride, origin=source.origin, lost=source.lost,
                      layout=source.layout, resampled=source.resampled)
        fields.update(changes)
        return ForwardGeometry(Spatial(**fields))

    def backward(self, context, forward, output_lost):
        raise AssertionError("forward planning must not invoke backward")


class PhaseWindow(LegacySpatialCopy):
    def forward(self, context):
        from lightstream.core.analytical_geometry.operators.spatial.window import window_geometry

        source = context.operands[0].grid
        return ForwardGeometry(window_geometry(source, 2, 1, context.configuration, 1,
                                               source.channels))


def phase_call(name, source, provider, configuration=None):
    return ForwardCall(name, name, (Operand(source),), (), (source,), configuration,
                       registration(provider))


@pytest.mark.parametrize("paddings", [(0, 1), (1, 0)])
def test_legacy_copy_preserves_cancelling_window_phases_through_skip(paddings):
    first = phase_call("first", "image", PhaseWindow(), paddings[0])
    copy = phase_call("copy", "first", LegacySpatialCopy())
    second = phase_call("second", "copy", PhaseWindow(), paddings[1])
    for operands in (("image", "second"), ("second", "image")):
        merge = ForwardCall("merge", "add", tuple(Operand(name) for name in operands),
                            (), operands, None, registration(MergeGeometry("add")))
        plan = build((first, copy, second, merge), ("merge",))
        assert plan.calls[1].output.phase == plan.calls[0].output.phase
        assert plan.output_grids[0].phase == (0, 0)
        assert replace(plan).output_grids[0].phase == (0, 0)


def test_legacy_copy_does_not_hide_real_phase_shift():
    from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError

    shift = phase_call("shift", "image", LegacySpatialCopy(), {"origin": (2, 0), "resampled": True,
                                                                "phase": (2, 0)})
    copy = phase_call("copy", "shift", LegacySpatialCopy())
    for operands in (("image", "copy"), ("copy", "image")):
        merge = ForwardCall("merge", "add", tuple(Operand(name) for name in operands),
                            (), operands, None, registration(MergeGeometry("add")))
        with pytest.raises(UnsupportedGeometryError, match="incompatible"):
            build((shift, copy, merge), ("merge",))


@pytest.mark.parametrize("changes", [{"stride": (2, 2)}, {"resampled": True}])
def test_legacy_copy_rejects_ambiguous_resampling(changes):
    from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError

    with pytest.raises(UnsupportedGeometryError, match="explicit phase"):
        build((phase_call("scaled", "image", LegacySpatialCopy(), changes),))


def test_legacy_copy_infers_origin_displacement_and_preserves_explicit_phase():
    shifted = phase_call("shifted", "image", LegacySpatialCopy(), {"origin": (2, -1)})
    explicit = phase_call("explicit", "shifted", LegacySpatialCopy(), {"phase": (7, -3)})
    plan = build((shifted, explicit), ("explicit",))
    assert plan.calls[0].output.phase == (2, -1)
    assert plan.output_grids[0].phase == (7, -3)


def test_legacy_multi_input_result_requires_explicit_phase():
    from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError

    copy = phase_call("copy", "image", LegacySpatialCopy())
    multi = ForwardCall("multi", "legacy", (Operand("image"), Operand("copy")), (),
                        ("image", "copy"), None, registration(LegacySpatialCopy()))
    with pytest.raises(UnsupportedGeometryError, match="explicit phase"):
        build((copy, multi), ("multi",))
