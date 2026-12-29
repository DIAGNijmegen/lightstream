"""Independent metadata-only minimum and replay requirements."""

from types import SimpleNamespace

import pytest

from lightstream.core.analytical_geometry.errors import InvalidTileError, UnsupportedGeometryError
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.requirements import derive_requirements


pytestmark = pytest.mark.cpu_safe


def _call(name, rule, *operands):
    def describe(call):
        assert call.call_id == name
        return rule

    provider = SimpleNamespace(tile_rule=describe)
    return SimpleNamespace(call_id=name, target=name, input_ids=operands,
                           registration=SimpleNamespace(geometry=provider))


def _solve(*calls, heads=None, groups=None):
    heads = heads or (calls[-1].call_id,)
    paths = tuple(f"head-{i}" for i in range(len(heads)))
    groups = groups or tuple((i,) for i in range(len(heads)))
    return derive_requirements(calls, "image", heads, paths, groups)


def test_anisotropic_windows_have_exact_thresholds_and_no_dimension_scan():
    # A full 3 by 5 kernel fits exactly, even with symmetric exterior padding.
    analysis = _solve(_call("projection", TileRule.window((3, 5), padding=(1, 2)), "image"))
    assert analysis.minimum_tile_size == (3, 5)
    assert analysis.tile_multiple == (1, 1)
    analysis.check((3, 5))
    analysis.check((10**9, 10**9))
    with pytest.raises(InvalidTileError, match="height 2.*at least 3"):
        analysis.check((2, 5))
    with pytest.raises(InvalidTileError, match="width 4.*at least 5"):
        analysis.check((3, 4))
    assert "projection" in analysis.explain()


def test_stride_period_is_not_a_blanket_tile_divisibility_rule():
    rule = TileRule.window(1, stride=(2, 3))
    analysis = _solve(_call("decimate", rule, "image"))
    assert analysis.minimum_tile_size == (2, 3)
    assert analysis.required_input_alignment == (2, 3)
    analysis.check((9, 11))


def test_downstream_resampling_requires_whole_cells_and_one_complete_step():
    # Two usable source cells yield four outputs minus a half cell at each end.
    calls = (_call("encode", TileRule.window(1, stride=2), "image"),
             _call("resize", TileRule.upsample(2, bilinear=True), "encode"))
    result = _solve(*calls)
    assert result.minimum_tile_size == (4, 4)
    assert result.tile_multiple == (2, 2)
    with pytest.raises(InvalidTileError, match="next valid width 8"):
        result.check((4, 7))

    # Resampling one axis also constrains the other axis at physical edges.
    striped = _solve(_call("lower", TileRule.window(1, stride=(2, 3)), "image"),
                     _call("raise", TileRule.upsample((2, 1)), "lower"))
    assert striped.tile_multiple == (2, 3)
    striped.check((2, 3))
    with pytest.raises(InvalidTileError, match="next valid width 6"):
        striped.check((2, 4))


def test_neighborhood_branch_and_shared_head_constraints():
    calls = (_call("shared", TileRule.neighborhood(7), "image"),
             _call("fine", TileRule.neighborhood(7), "shared"),
             _call("coarse", TileRule.window(1, stride=4), "shared"))
    solution = _solve(*calls, heads=("fine", "coarse"))
    # The fine branch loses six on both ends and must retain four for replay.
    assert solution.minimum_tile_size == (16, 16)
    assert solution.limits[0].call_id == "fine"
    assert solution.limits[0].count == 4

    # Each residue needs a full window. On the width axis, positions 0, 3,
    # 6, 9 and 12 fit at 13, but positions 2, 5, 8, 11 and 14 need 15.
    rule = TileRule.neighborhood((3, 5), dilation=(2, 3))
    assert rule.fingerprint() != TileRule.neighborhood((3, 5)).fingerprint()
    sampled = _call("sampled", rule, "image")
    separate = _solve(sampled)
    assert separate.minimum_tile_size == (6, 15)
    assert separate.tile_multiple == separate.required_input_alignment == (1, 1)
    # The next retained query needs another two cells on both sides.
    stacked = _solve(sampled, _call("next", TileRule.neighborhood(5), "sampled"))
    assert stacked.minimum_tile_size == (9, 17)


def test_reducer_payloads_and_elementwise_inputs_share_the_valid_intersection():
    calls = (_call("wide", TileRule.window((1, 7), padding=(0, 3)), "image"),
             _call("high", TileRule.window((5, 1), padding=(2, 0)), "image"))
    bundled = _solve(*calls, heads=("wide", "high"), groups=((0, 1),))
    summed = _solve(*calls, _call("sum", TileRule.merge(), "wide", "high"))
    assert bundled.minimum_tile_size == summed.minimum_tile_size == (5, 7)


def test_missing_rule_names_the_call_instead_of_sampling_it():
    call = _call("unknown", None, "image")
    with pytest.raises(UnsupportedGeometryError, match="unknown.*tile_rule"):
        _solve(call)


def test_resampling_phase_checks_even_windows_and_shifted_lattices():
    # Both k=1 decimation and even k=2 pooling are anchored at index zero.
    for kernel in (1, 2):
        calls = (_call("down", TileRule.window(kernel, stride=2), "image"),
                 _call("up", TileRule.upsample(2), "down"))
        for operands in (("image", "up"), ("up", "image")):
            analysis = _solve(*calls, _call("join", TileRule.merge(), *operands))
            analysis.check((10, 10))
            with pytest.raises(InvalidTileError):
                analysis.check((9, 9))

    # A valid window removes two cells; appending both cells at the end
    # restores the extent but leaves the leading lattice shifted by one cell.
    shift = TileRule.window(3).then(TileRule.border(after=2))
    calls = (_call("down", TileRule.window(1, stride=2), "image"),
             _call("up", TileRule.upsample(2), "down"),
             _call("shift", shift, "up"))
    for operands in (("up", "shift"), ("shift", "up")):
        with pytest.raises(ValueError, match="incompatible"):
            _solve(*calls, _call("join", TileRule.merge(), *operands))


def test_even_stride_one_windows_cancel_before_residual_merge():
    calls = (_call("first", TileRule.window(2), "image"),
             _call("second", TileRule.window(2, padding=1), "first"))
    for operands in (("image", "second"), ("second", "image")):
        result = _solve(*calls, _call("join", TileRule.merge(), *operands))
        result.check((10, 10))


def test_square_minimum_combines_independent_bounds_and_multiples():
    rule = TileRule.window(1, stride=(2, 3)).with_input_constraints(
        minimum=(7, 11), multiple=(4, 6)
    )
    result = _solve(_call("custom", rule, "image"))
    assert result.required_input_alignment == (2, 3)
    assert result.minimum_tile_size == (8, 12)
    assert result.tile_multiple == (4, 6)
    assert result.minimum_square_tile_size == 12
    result.check((12, 12))
    for size in range(1, 12):
        with pytest.raises(InvalidTileError):
            result.check((size, size))
    assert rule.fingerprint() != TileRule.window(1, stride=(2, 3)).fingerprint()


def test_composed_input_constraints_remain_independent_of_origins():
    rule = TileRule.identity().with_input_constraints((5, 7), (2, 3)).then(
        TileRule.window(1).with_input_constraints((9, 4), (5, 2))
    )
    result = _solve(_call("composed", rule, "image"))
    assert result.minimum_tile_size == (10, 12)
    assert result.tile_multiple == (10, 6)
    assert result.required_input_alignment == (1, 1)
    assert result.minimum_square_tile_size == 30
    result.check((30, 30))
    with pytest.raises(InvalidTileError):
        result.check((29, 29))

def test_grouped_asymmetric_resampled_square():
    calls = (_call("down", TileRule.window(1, stride=(2, 3)), "image"),
             _call("up", TileRule.upsample((2, 3)), "down"),
             _call("wide", TileRule.window((1, 7), padding=(0, 3)), "up"),
             _call("high", TileRule.window((5, 1), padding=(2, 0)), "up"))
    result = _solve(*calls, heads=("wide", "high"), groups=((0, 1),))
    # Shared leading crop is (2, 3); one replay period needs (2, 3)
    # more output positions. Inverting the windows and sampler requires
    # (5, 7) input pixels, rounded to the resampling units (2, 3).
    assert result.minimum_tile_size == (6, 9)
    assert result.tile_multiple == result.required_input_alignment == (2, 3)
    size = result.minimum_square_tile_size
    assert size == 12
    result.check((size, size))
    for smaller in range(1, size):
        with pytest.raises(InvalidTileError):
            result.check((smaller, smaller))


@pytest.mark.parametrize("minimum,multiple", [(0, 1), (1, 0), (True, 1), (1, (2, -1)),
                                               ((1, 2, 3), 1), (1, 1.5)])
def test_invalid_input_constraints_are_rejected(minimum, multiple):
    with pytest.raises(ValueError):
        TileRule.identity().with_input_constraints(minimum, multiple)


def test_composed_constraints_use_lcm_not_product():
    rule = TileRule.identity().with_input_constraints(multiple=(4, 6)).then(
        TileRule.identity().with_input_constraints(multiple=(6, 9)))
    assert rule.input_multiple == (12, 18)