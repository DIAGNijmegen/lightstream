import pytest
import torch
from copy import deepcopy
from types import SimpleNamespace

from lightstream.core.constructor import StreamingConstructor
from lightstream.core.engine.streaming_engine import StreamingEngine
from lightstream.core.engine.planning import compute_valid_output_sizes
from lightstream.core.layers import StreamingUpsample2d
from lightstream.core.layers.layer_scale import LayerScale, StreamingLayerScale
from lightstream.core.geometry import Box, Lost, Sides
from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
from lightstream.core.analytical_geometry.spatial import Spatial


def install_upsample(reference, height, width, channels):
    # Use input-pixel units on the output grid: the low-resolution source
    # has stride two, including the pooled tile in the rectification test.
    grid = Spatial(height, width, channels, (2, 2), (0, 0), Lost(0, 0, 0, 0))
    context = OperatorContext("resize", "resize_1", (Operand("x"),), (),
                              (SpatialOperand("x", grid),),
                              (reference.mode, 2, reference.align_corners))
    binding = SimpleNamespace(forward=InterpolationGeometry().forward(context),
                              backward_valid_lost=Lost(0, 0, 0, 0),
                              upsample_backward_input_lost=Lost(0, 0, 0, 0))
    layer = StreamingUpsample2d.from_reference(reference, binding).cuda()
    layer.begin_tile(SimpleNamespace(input_box=Box(0, height * 2, 0, width * 2,
                                                   Sides(True, True, True, True))))
    return layer


def require_cuda():
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for the native and streaming upsampling")


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
def test_streaming_upsample_roundtrip_preserves_fields_and_matches_interpolate(mode):
    require_cuda()
    upsample = torch.nn.Upsample(
        scale_factor=2, mode=mode, align_corners=False if mode == "bilinear" else None
    )
    upsample = upsample.cuda()
    module = install_upsample(upsample, 4, 5, 2)
    roundtrip = module.to_reference()
    assert roundtrip is upsample

    for converted in (module, roundtrip):
        assert converted.size == upsample.size
        assert converted.scale_factor == upsample.scale_factor
        assert converted.mode == upsample.mode
        assert converted.align_corners == upsample.align_corners
        assert converted.recompute_scale_factor == upsample.recompute_scale_factor

    x = torch.arange(1 * 2 * 4 * 5, dtype=torch.float32, device="cuda").reshape(1, 2, 4, 5)
    interpolate_kwargs = {
        "size": upsample.size,
        "scale_factor": upsample.scale_factor,
        "mode": upsample.mode,
        "recompute_scale_factor": upsample.recompute_scale_factor,
    }
    if upsample.mode != "nearest":
        interpolate_kwargs["align_corners"] = upsample.align_corners
    expected = torch.nn.functional.interpolate(x, **interpolate_kwargs)

    torch.testing.assert_close(module(x), expected)
    torch.testing.assert_close(roundtrip(x), expected)


@pytest.mark.cuda
def test_streaming_upsample_from_torch_matches_interpolate():
    require_cuda()
    upsample = torch.nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False)
    upsample = upsample.cuda()
    module = install_upsample(upsample, 9, 11, 3)

    x = torch.rand(1, 3, 9, 11, device="cuda")
    expected = torch.nn.functional.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
    out = module(x)

    torch.testing.assert_close(out, expected)


@pytest.mark.cuda
def test_streaming_upsample_nearest_matches_interpolate():
    module = StreamingUpsample2d(scale_factor=2, mode="nearest")

    x = torch.rand(1, 3, 9, 11)
    expected = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
    out = module(x)

    torch.testing.assert_close(out, expected)


@pytest.mark.cuda
def test_streaming_upsample_from_torch_nearest_matches_interpolate():
    require_cuda()
    upsample = torch.nn.Upsample(scale_factor=2, mode="nearest")
    upsample = upsample.cuda()
    module = install_upsample(upsample, 9, 11, 3)

    x = torch.rand(1, 3, 9, 11, device="cuda")
    expected = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
    out = module(x)

    assert module.align_corners is None
    torch.testing.assert_close(out, expected)


@pytest.mark.cuda
def test_streaming_upsample_to_torch_nearest_emits_valid_upsample():
    require_cuda()
    module = StreamingUpsample2d(scale_factor=2, mode="nearest").cuda()
    upsample = module.to_reference()

    x = torch.rand(1, 3, 9, 11, device="cuda")
    expected = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
    out = upsample(x)

    assert upsample.align_corners is None
    torch.testing.assert_close(out, expected)


@pytest.mark.cpu_safe
def test_streaming_upsample_rejects_align_corners_for_nearest():
    with pytest.raises(ValueError, match="align_corners=None"):
        StreamingUpsample2d(scale_factor=2, mode="nearest", align_corners=True)


@pytest.mark.cpu_safe
def test_streaming_upsample_rejects_align_corners_true_for_bilinear():
    with pytest.raises(ValueError):
        StreamingUpsample2d(scale_factor=2.0, mode="bilinear", align_corners=True)


@pytest.mark.cpu_safe
def test_constructor_keeps_upsample_modules():
    from lightstream.core.defaults import production_registry

    registration = production_registry().resolve_module(torch.nn.Upsample)
    assert registration is not None and registration.leaf
    assert registration.streaming_layer is StreamingUpsample2d


@pytest.mark.cuda
def test_constructor_converts_nearest_upsample_to_streaming_upsample():
    # Nearest doubling restores the unit grid after a stride-two projection.
    upsample = torch.nn.Upsample(scale_factor=2, mode="nearest")
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 3, 1, stride=2), upsample).eval()
    constructor = StreamingConstructor(
        model,
        tile_size=8,
        verbose=False,
        deterministic=True,
        copy_to_gpu=False,
        statistics_on_cpu=False,
        normalize_on_gpu=False,
    )

    scnn = constructor.prepare_streaming_model()
    converted = scnn.stream_module[1]

    assert isinstance(converted, StreamingUpsample2d)
    assert converted.mode == "nearest"
    assert converted.scale_factor == upsample.scale_factor
    assert converted.size == upsample.size
    assert converted.recompute_scale_factor == upsample.recompute_scale_factor
    assert converted.align_corners is None


def _bound_resize(mode, factor):
    """Provide an integer pre-resize lattice even for the eight-fold case."""
    model = torch.nn.Sequential(
        torch.nn.AvgPool2d(factor),
        torch.nn.Upsample(scale_factor=factor, mode=mode,
                          align_corners=False if mode == "bilinear" else None),
    )
    engine = StreamingEngine(model, (1, 3, factor * 5, factor * 5))
    return engine, model[1]


@pytest.mark.cpu_safe
def test_bilinear_interpolation_plan_removes_one_output_position_per_edge():
    engine, layer = _bound_resize("bilinear", 2)
    assert layer.upsample_forward_output_lost == Lost(1, 1, 1, 1)
    assert compute_valid_output_sizes(engine.geometry) == ([8], [8])
    assert engine.output_metadata[0]["shape"][-2:] == (10, 10)


@pytest.mark.cpu_safe
def test_nearest_interpolation_has_no_extra_loss():
    model = torch.nn.Sequential(
        torch.nn.AvgPool2d(2), torch.nn.Upsample(scale_factor=2, mode="nearest")
    )
    engine = StreamingEngine(model, (1, 3, 10, 14))
    assert engine.geometry.tile_output_lost_all == [Lost(0, 0, 0, 0)]
    assert compute_valid_output_sizes(engine.geometry) == ([10], [14])
    assert model[1].upsample_forward_output_lost == Lost(0, 0, 0, 0)


@pytest.mark.cpu_safe
@pytest.mark.parametrize(
    ("scale_factor", "expected_loss"),
    [
        (2, 1),
        (4, 2),
        (8, 4),
    ],
)
def test_bilinear_upsample_plan_scale_factor_loss_formula(scale_factor, expected_loss):
    engine, layer = _bound_resize("bilinear", scale_factor)
    lost = layer.upsample_forward_output_lost
    assert (lost.top, lost.bottom, lost.left, lost.right) == (expected_loss,) * 4
    assert engine.geometry.tile_output_lost_all == [lost]


@pytest.mark.cuda
def test_streaming_upsample_backward_keeps_pre_upsample_coordinate_gradients():
    module = StreamingUpsample2d(scale_factor=2, mode="nearest")
    module.output_stride = torch.tensor([1, 1, 1])
    module.pre_upsample_output_stride = torch.tensor([1, 2, 2])

    first = torch.ones(1, 1, 4, 4, requires_grad=True)
    module.input_loc = Box(0, 0, 0, 0, Sides(left=0, top=0, right=0, bottom=0))
    module(first).sum().backward()
    assert torch.count_nonzero(first.grad).item() == first.numel()

    second = torch.ones(1, 1, 4, 4, requires_grad=True)
    module.input_loc = Box(0, 0, 4, 0, Sides(left=0, top=0, right=0, bottom=0))
    module(second).sum().backward()

    assert torch.count_nonzero(second.grad).item() == second.numel()


@pytest.mark.cuda
def test_streaming_upsample_backward_masks_input_gradient_with_backward_valid_lost():
    module = StreamingUpsample2d(scale_factor=2, mode="nearest")
    module.backward_valid_lost = Lost(top=1, left=1, bottom=1, right=1)
    module.input_loc = Box(0, 0, 0, 0, Sides(left=0, top=0, right=0, bottom=0))

    x = torch.ones(1, 1, 4, 4, requires_grad=True)
    module(x).sum().backward()

    expected = torch.tensor(
        [[[[0.0, 0.0, 0.0, 0.0], [0.0, 4.0, 4.0, 0.0], [0.0, 4.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]]
    )
    torch.testing.assert_close(x.grad, expected)


@pytest.mark.cuda
def test_streaming_upsample_backward_valid_lost_is_side_aware():
    module = StreamingUpsample2d(scale_factor=2, mode="nearest")
    module.backward_valid_lost = Lost(top=1, left=1, bottom=1, right=1)
    module.input_loc = Box(0, 0, 0, 0, Sides(left=1, top=1, right=0, bottom=0))

    x = torch.ones(1, 1, 4, 4, requires_grad=True)
    module(x).sum().backward()

    expected = torch.tensor(
        [[[[4.0, 4.0, 4.0, 0.0], [4.0, 4.0, 4.0, 0.0], [4.0, 4.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]]
    )
    torch.testing.assert_close(x.grad, expected)


@pytest.mark.cuda
def test_streaming_upsample_backward_valid_lost_does_not_depend_on_seen_indices_ownership():
    module = StreamingUpsample2d(scale_factor=2, mode="nearest")
    module.backward_valid_lost = Lost(top=1, left=1, bottom=1, right=1)
    module.pre_upsample_output_stride = torch.tensor([1, 2, 2])
    module.seen_indices = Box(0, 4, 4, 0, None)
    module.input_loc = Box(0, 0, 0, 0, Sides(left=0, top=0, right=0, bottom=0))

    x = torch.ones(1, 1, 4, 4, requires_grad=True)
    module(x).sum().backward()

    assert torch.count_nonzero(x.grad).item() == 4
    torch.testing.assert_close(x.grad[:, :, 1:3, 1:3], torch.full((1, 1, 2, 2), 4.0))


@pytest.mark.cuda
def test_bilinear_upsample_backward_keeps_shared_lowres_dependencies():
    module = StreamingUpsample2d(scale_factor=2, mode="bilinear", align_corners=False)
    # This high-resolution grad-output loss is intentionally different from the
    # low-resolution backward-input loss. The backward pass must not use it to
    # crop grad_in directly.
    module.grad_lost = Lost(top=0, left=0, bottom=99, right=99)
    module.upsample_backward_input_lost = Lost(top=1, left=1, bottom=1, right=1)
    module.input_loc = Box(0, 0, 0, 0, Sides(left=0, top=0, right=0, bottom=0))

    x = torch.ones(1, 1, 4, 4, requires_grad=True)
    module(x).sum().backward()

    # Output-query ownership is established at the replay head. Dependencies
    # may therefore accumulate into low-resolution border cells shared with
    # another replay tile.
    expected = torch.full((1, 1, 4, 4), 4.0)
    torch.testing.assert_close(x.grad, expected)
    assert module.seen_indices == Box(0, 0, 0, 0, None)


class _LocalRectificationTopology(torch.nn.Module):
    """Small channel-count version of SSHR's LocalRectification block."""

    def __init__(self):
        super().__init__()
        self.rec_block = torch.nn.Sequential(
            torch.nn.AvgPool2d(kernel_size=2, stride=2),
            torch.nn.Conv2d(3, 5, kernel_size=1, bias=False),
            torch.nn.ReLU(),
            torch.nn.Conv2d(5, 2, kernel_size=1, bias=False),
            torch.nn.Sigmoid(),
            torch.nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        )
        self.gamma = LayerScale(shape=1, init_value=0.375)

    def forward(self, shallow, deep):
        weights = self.rec_block(deep)
        return shallow + self.gamma(shallow * weights)


@pytest.mark.cuda
def test_local_rectification_shifted_tile_gradients_keep_bilinear_dependencies():
    """Owned high-resolution queries may share low-resolution dependencies."""
    require_cuda()
    torch.manual_seed(912)
    reference = _LocalRectificationTopology().double().cuda()
    streamed = deepcopy(reference)
    streamed.rec_block[5] = install_upsample(streamed.rec_block[5], 4, 5, 2)
    streamed.gamma = StreamingLayerScale.from_reference(streamed.gamma, None)

    shallow = torch.randn(1, 2, 12, 14, dtype=torch.double, device="cuda", requires_grad=True)
    deep = torch.randn(1, 3, 12, 14, dtype=torch.double, device="cuda", requires_grad=True)
    upstream = torch.randn(1, 2, 12, 14, dtype=torch.double, device="cuda")
    reference(shallow, deep).backward(upstream)
    reference_shallow_grad = shallow.grad.detach().clone()
    reference_deep_grad = deep.grad.detach().clone()

    stream_shallow = shallow.detach().clone().requires_grad_(True)
    stream_deep = deep.detach().clone().requires_grad_(True)
    upsample = streamed.rec_block[5]
    # Both values are expressed on the low-resolution grad_in lattice. The
    # former implementation wrongly treated the first as an ownership mask.
    upsample.backward_valid_lost = Lost(0, 0, 0, 0)
    upsample.upsample_backward_input_lost = Lost(1, 1, 1, 1)

    records = []
    for y in (0, 4):
        for x in (0, 4):
            sides = Sides(left=x == 0, top=y == 0, right=x == 4, bottom=y == 4)
            input_loc = Box(y, 8, x, 10, sides)
            upsample.input_loc = input_loc
            streamed.gamma.input_loc = input_loc
            tile_output = streamed(
                stream_shallow[:, :, y : y + 8, x : x + 10],
                stream_deep[:, :, y : y + 8, x : x + 10],
            )

            # Shifted final tiles own disjoint output queries, while adjacent
            # queries retain overlapping dependencies in the pooled lattice.
            local_y0, local_y1 = ((0, 6) if y == 0 else (2, 8))
            local_x0, local_x1 = ((0, 7) if x == 0 else (3, 10))
            tile_output[:, :, local_y0:local_y1, local_x0:local_x1].backward(
                upstream[:, :, y + local_y0 : y + local_y1, x + local_x0 : x + local_x1]
            )
            records.append((deepcopy(input_loc), deepcopy(input_loc.sides)))

    assert [(record.y, record.x) for record, _ in records] == [(0, 0), (0, 4), (4, 0), (4, 4)]
    assert records[-1][1] == Sides(left=False, top=False, right=True, bottom=True)
    assert upsample.upsample_backward_input_lost == Lost(1, 1, 1, 1)
    assert upsample.backward_valid_lost == Lost(0, 0, 0, 0)
    torch.testing.assert_close(stream_shallow.grad, reference_shallow_grad, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(stream_deep.grad, reference_deep_grad, atol=1e-10, rtol=1e-10)
    for index in (1, 3):
        torch.testing.assert_close(
            streamed.rec_block[index].weight.grad,
            reference.rec_block[index].weight.grad,
            atol=1e-10,
            rtol=1e-10,
        )
    torch.testing.assert_close(
        streamed.gamma.weight.grad, reference.gamma.weight.grad, atol=1e-10, rtol=1e-10
    )


@pytest.mark.cpu_safe
def test_upsample_binding_records_pre_upsample_output_stride():
    engine, layer = _bound_resize("bilinear", 2)
    assert layer.output_stride.tolist() == [1, 1, 1]
    assert layer.pre_upsample_output_stride.tolist() == [1, 2, 2]
    assert engine.output_strides == ((1, 1),)
    assert engine.required_input_alignment == (2, 2)
    assert layer.backward_valid_lost == Lost(0, 0, 0, 0)


@pytest.mark.cpu_safe
def test_upsample_installs_backward_valid_lost():
    _, layer = _bound_resize("nearest", 2)
    assert layer.backward_valid_lost == Lost(0, 0, 0, 0)


@pytest.mark.cpu_safe
def test_nearest_upsample_replay_has_no_bilinear_input_lost():
    _, layer = _bound_resize("nearest", 2)
    assert layer.backward_valid_lost == Lost(0, 0, 0, 0)
    assert layer.upsample_backward_input_lost is None


@pytest.mark.cuda
def test_installed_nearest_upsample_uses_backward_valid_lost_without_bilinear_input_lost():
    from types import SimpleNamespace
    from lightstream.core.analytical_geometry.operators.base import Operand, OperatorContext, SpatialOperand
    from lightstream.core.analytical_geometry.operators.spatial.interpolation import InterpolationGeometry
    from lightstream.core.analytical_geometry.spatial import Spatial

    reference = torch.nn.Upsample(scale_factor=2, mode="nearest")
    grid = Spatial(4, 4, 1, (2, 2), (0, 0), Lost(0, 0, 0, 0))
    call = OperatorContext("resize", "resize_1", (Operand("x"),), (),
                           (SpatialOperand("x", grid),), ("nearest", 2, None))
    binding = SimpleNamespace(
        forward=InterpolationGeometry().forward(call),
        backward_valid_lost=Lost(1, 1, 1, 1),
        upsample_backward_input_lost=Lost(0, 0, 0, 0),
    )
    module = StreamingUpsample2d.from_reference(reference, binding)
    module.grad_lost = Lost(0, 0, 99, 99)
    module.input_loc = Box(0, 0, 0, 0, Sides(left=0, top=0, right=0, bottom=0))

    assert isinstance(module, StreamingUpsample2d)
    assert module.mode == "nearest"
    assert module.backward_valid_lost == Lost(top=1, left=1, bottom=1, right=1)
    assert module.upsample_backward_input_lost is None

    x = torch.ones(1, 1, 4, 4, requires_grad=True)
    module(x).sum().backward()

    expected = torch.tensor(
        [[[[0.0, 0.0, 0.0, 0.0], [0.0, 4.0, 4.0, 0.0], [0.0, 4.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]]
    )
    torch.testing.assert_close(x.grad, expected)


@pytest.mark.cpu_safe
def test_safe_step_matches_distinct_branch_ownership_and_replay_period():
    from types import SimpleNamespace
    from lightstream.core.analytical_geometry.alignment import replay_alignment
    from lightstream.core.analytical_geometry.spatial import Spatial

    post = Spatial(32, 32, 1, (2, 2), (0, 0), Lost(3, 5, 7, 11))
    pre = Spatial(16, 16, 1, (4, 4), (0, 0), Lost(2, 4, 6, 8))
    geometry = SimpleNamespace(
        output_grids=(post, pre), output_paths=("fine", "coarse"),
        required_input_alignment=(4, 4), reducer_groups=(),
    )
    period, step = replay_alignment(geometry, (post.lost, pre.lost))
    assert period == (4, 4)
    assert step == (32, 16)


@pytest.mark.cpu_safe
def test_single_head_safe_step_respects_decoder_phase():
    """Ownership constrains the step even when a wider replay halo is available."""
    from types import SimpleNamespace
    from lightstream.core.analytical_geometry.alignment import replay_alignment
    from lightstream.core.analytical_geometry.spatial import Spatial

    output = Spatial(32, 32, 1, (2, 2), (0, 0), Lost(6, 6, 6, 6))
    geometry = SimpleNamespace(
        output_grids=(output,), output_paths=("image",),
        required_input_alignment=(4, 4), reducer_groups=(),
    )
    period, step = replay_alignment(geometry, (Lost(3, 3, 3, 3),))
    assert period == (4, 4)
    assert step == (40, 40)
