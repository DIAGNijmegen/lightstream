"""Model-free declarations, composition and cache data for local tile rules."""

from dataclasses import FrozenInstanceError

import pytest

from lightstream.core.analytical_geometry.operators.sizing import Stage, TileRule


pytestmark = pytest.mark.cpu_safe


def test_ordered_stages_keep_rectangular_parameters_and_defaults():
    window = TileRule.window((4, 3), stride=(2, 1), padding=(0, 1), dilation=2)
    rule = (TileRule.identity().then(TileRule.merge()).then(window)
            .then(TileRule.neighborhood((3, 5))).then(TileRule.upsample(2))
            .then(TileRule.upsample((3, 1), bilinear=True))
            .then(TileRule.border(before=(1, 0), after=2)))
    assert tuple(stage.kind for stage in rule.stages) == (
        "identity", "merge", "window", "neighborhood", "nearest", "bilinear", "border",
    )
    _, _, local, attention, nearest, bilinear, border = rule.stages
    assert window.stages == (local,)
    assert (local.kernel, local.stride, local.padding, local.dilation) == (
        (4, 3), (2, 1), (0, 1), (2, 2),
    )
    assert attention.kernel == (3, 5)
    assert nearest.scale == (2, 2)
    assert bilinear.scale == (3, 1)
    assert (border.before, border.after) == ((1, 0), (2, 2))
    assert TileRule.window(3) == TileRule.window((3, 3), (1, 1), (0, 0), (1, 1))
    assert TileRule.border().stages[0].before == (0, 0)


def test_immutable_rule_and_versioned_fingerprint_include_order_and_parameters():
    window = TileRule.window(3)
    scale = TileRule.upsample(2)
    rule = window.then(scale)
    with pytest.raises(FrozenInstanceError):
        rule.stages = ()
    with pytest.raises(FrozenInstanceError):
        rule.stages[0].kernel = (5, 5)
    with pytest.raises(TypeError):
        rule.stages[0].kernel[0] = 5

    fingerprint = rule.fingerprint()
    assert fingerprint == (
        "TileRule", 2, (
            ("window", (3, 3), (1, 1), (0, 0), (1, 1), (1, 1), (0, 0), (0, 0)),
            ("nearest", (1, 1), (1, 1), (0, 0), (1, 1), (2, 2), (0, 0), (0, 0)),
        ), (1, 1), (1, 1),
    )
    assert fingerprint == TileRule.window((3, 3)).then(scale).fingerprint()
    assert fingerprint != scale.then(window).fingerprint()
    assert fingerprint != TileRule.window(3, padding=1).then(scale).fingerprint()
    assert fingerprint != window.then(TileRule.upsample(2, bilinear=True)).fingerprint()
    assert len({fingerprint, scale.then(window).fingerprint()}) == 2


@pytest.mark.parametrize("construct, message", [
    (lambda: TileRule.window(True), "kernel"),
    (lambda: TileRule.window((2, 3.0)), "kernel"),
    (lambda: TileRule.window(3, stride=(0, 1)), "stride"),
    (lambda: TileRule.window(3, dilation=-1), "dilation"),
    (lambda: TileRule.window(3, padding=(1, -1)), "padding"),
    (lambda: TileRule.neighborhood((2, 3)), "odd"),
    (lambda: TileRule.neighborhood((3, 4)), "odd"),
    (lambda: TileRule.upsample((1, False)), "scale"),
    (lambda: TileRule.upsample(0), "scale"),
    (lambda: TileRule.upsample(2, bilinear=1), "bilinear"),
    (lambda: TileRule.border(before=(1,)), "before"),
    (lambda: TileRule.border(after=(1, 2, 3)), "after"),
    (lambda: TileRule.border(after=-1), "after"),
])
def test_invalid_spatial_parameters_fail_at_declaration(construct, message):
    with pytest.raises(ValueError, match=message):
        construct()


def test_direct_construction_cannot_bypass_stage_validation():
    class Integer(int):
        pass

    with pytest.raises(ValueError, match="kernel"):
        TileRule.window(Integer(3))
    with pytest.raises(ValueError, match="kind"):
        Stage("unknown")
    with pytest.raises(ValueError, match="stride"):
        Stage("identity", stride=(1, 2))
    with pytest.raises(ValueError, match="kernel"):
        Stage("window", kernel=[3, 3])
    with pytest.raises(ValueError, match="nonempty"):
        TileRule(())
    with pytest.raises(ValueError, match="tuple"):
        TileRule([Stage("identity")])
    with pytest.raises(ValueError, match="Stage"):
        TileRule((object(),))
    with pytest.raises(TypeError, match="TileRule"):
        TileRule.identity().then(Stage("merge"))
