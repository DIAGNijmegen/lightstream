from lightstream.core.engine.model_tile_geometry import ModelTileGeometry
from lightstream.core.engine.layer_conversion import convert_modules_for_streaming
import pytest
import torch
from copy import deepcopy

from lightstream.core.constructor import StreamingConstructor
from lightstream.core.scnn.scnn import StreamingCNN
from lightstream.core.layers import StreamingUpsample2d
from lightstream.core.layers.streaminglayerscale import LayerScale, StreamingLayerScale
from lightstream.core.layers.streamingmerge import StreamingMerge
from lightstream.core.scnn.utils import Box, Lost, Sides


@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
def test_streaming_upsample_roundtrip_preserves_fields_and_matches_interpolate(mode):
    upsample = torch.nn.Upsample(
        scale_factor=2, mode=mode, align_corners=False if mode == "bilinear" else None
    )
    module = StreamingUpsample2d.from_torch_upsample(upsample)
    roundtrip = module.to_torch_upsample()

    for converted in (module, roundtrip):
        assert converted.size == upsample.size
        assert converted.scale_factor == upsample.scale_factor
        assert converted.mode == upsample.mode
        assert converted.align_corners == upsample.align_corners
        assert converted.recompute_scale_factor == upsample.recompute_scale_factor

    x = torch.arange(1 * 2 * 4 * 5, dtype=torch.float32).reshape(1, 2, 4, 5)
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
    upsample = torch.nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False)
    module = StreamingUpsample2d.from_torch_upsample(upsample)

    x = torch.rand(1, 3, 9, 11)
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
    upsample = torch.nn.Upsample(scale_factor=2, mode="nearest")
    module = StreamingUpsample2d.from_torch_upsample(upsample)

    x = torch.rand(1, 3, 9, 11)
    expected = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
    out = module(x)

    assert module.align_corners is None
    torch.testing.assert_close(out, expected)


@pytest.mark.cuda
def test_streaming_upsample_to_torch_nearest_emits_valid_upsample():
    module = StreamingUpsample2d(scale_factor=2, mode="nearest")
    upsample = module.to_torch_upsample()

    x = torch.rand(1, 3, 9, 11)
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
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 3, 1), torch.nn.Upsample(scale_factor=2.0, mode="nearest"))
    constructor = StreamingConstructor(model, tile_size=32, verbose=False, statistics_on_cpu=False)
    assert torch.nn.Upsample in constructor.keep_modules


@pytest.mark.cuda
def test_constructor_converts_nearest_upsample_to_streaming_upsample():
    upsample = torch.nn.Upsample(scale_factor=2, mode="nearest")
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 3, 1), upsample).eval()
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


@pytest.mark.cuda
def test_bilinear_upsample_statistics_add_explicit_border_loss():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn.eps = 1e-5
    scnn.dtype = torch.float32
    scnn.device = torch.device("cuda", torch.cuda.current_device())
    scnn._saved_tensors = {}
    scnn.geometry.module_stats = {}
    scnn._print_verbose = lambda *args, **kwargs: None

    module = torch.nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
    inpt = torch.ones(1, 3, 5, 7)

    with torch.no_grad():
        output = module(inpt)
        scnn._geometry_probe()._forward_gather_statistics_hook(module, (inpt,), output)

    lost = scnn.geometry.module_stats[module]["lost"]
    assert (lost.top, lost.bottom, lost.left, lost.right) == (1, 1, 1, 1)
    assert torch.all(output[:, :, :1, :] == 0)
    assert torch.all(output[:, :, -1:, :] == 0)
    assert torch.all(output[:, :, :, :1] == 0)
    assert torch.all(output[:, :, :, -1:] == 0)
    assert torch.all(output[:, :, 1:-1, 1:-1] == 1)

@pytest.mark.cuda
def test_nearest_upsample_statistics_do_not_add_explicit_border_loss():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn.eps = 1e-5
    scnn.dtype = torch.float32
    scnn.device = torch.device("cuda", torch.cuda.current_device())
    scnn._saved_tensors = {}
    scnn.geometry.module_stats = {}
    scnn._print_verbose = lambda *args, **kwargs: None

    module = torch.nn.Upsample(scale_factor=2, mode="nearest")
    inpt = torch.ones(1, 3, 5, 7)

    with torch.no_grad():
        output = module(inpt)
        scnn._geometry_probe()._forward_gather_statistics_hook(module, (inpt,), output)

    lost = scnn.geometry.module_stats[module]["lost"]
    assert lost == Lost(0, 0, 0, 0)
    assert output.shape[-2:] == (10, 14)
    assert torch.all(output == 1)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("scale_factor", "expected_loss"),
    [
        (2, 1),
        (4, 2),
        (8, 4),
    ],
)
def test_bilinear_upsample_statistics_scale_factor_loss_formula(scale_factor, expected_loss):
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn.eps = 1e-5
    scnn.dtype = torch.float32
    scnn.device = torch.device("cuda", torch.cuda.current_device())
    scnn._saved_tensors = {}
    scnn.geometry.module_stats = {}
    scnn._print_verbose = lambda *args, **kwargs: None

    module = torch.nn.Upsample(scale_factor=scale_factor, mode="bilinear", align_corners=False)
    inpt = torch.ones(1, 3, 5, 5)

    with torch.no_grad():
        output = module(inpt)
        scnn._geometry_probe()._forward_gather_statistics_hook(module, (inpt,), output)

    lost = scnn.geometry.module_stats[module]["lost"]
    assert (lost.top, lost.bottom, lost.left, lost.right) == (
        expected_loss,
        expected_loss,
        expected_loss,
        expected_loss,
    )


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
        self.multiply = StreamingMerge("multiply")
        self.gamma = LayerScale(shape=1, init_value=0.375)
        self.add = StreamingMerge("add")

    def forward(self, shallow, deep):
        weights = self.rec_block(deep)
        return self.add(shallow, self.gamma(self.multiply(shallow, weights)))


@pytest.mark.cuda
def test_local_rectification_shifted_tile_gradients_keep_bilinear_dependencies():
    """Owned high-resolution queries may share low-resolution dependencies."""
    torch.manual_seed(912)
    reference = _LocalRectificationTopology().double()
    streamed = deepcopy(reference)
    streamed.rec_block[5] = StreamingUpsample2d.from_torch_upsample(streamed.rec_block[5])
    streamed.gamma = StreamingLayerScale.from_layer_scale(streamed.gamma)

    shallow = torch.randn(1, 2, 12, 14, dtype=torch.double, requires_grad=True)
    deep = torch.randn(1, 3, 12, 14, dtype=torch.double, requires_grad=True)
    upstream = torch.randn(1, 2, 12, 14, dtype=torch.double)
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


@pytest.mark.cuda
def test_upsample_statistics_store_pre_upsample_output_stride():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn.eps = 1e-5
    scnn.dtype = torch.float32
    scnn.device = torch.device("cuda", torch.cuda.current_device())
    scnn._saved_tensors = {}
    scnn.geometry.module_stats = {}
    scnn._stats_per_grad_fn = {}
    scnn._print_verbose = lambda *args, **kwargs: None

    module = torch.nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
    inpt = torch.ones(1, 3, 5, 5, requires_grad=True)
    output = module(inpt)

    with torch.no_grad():
        scnn._geometry_probe()._forward_gather_statistics_hook(module, (inpt,), output.detach().clone())
    scnn._geometry_probe()._forward_gather_statistics_hook(module, (inpt,), output)

    stats = scnn.geometry.module_stats[module]
    assert stats["output_stride"].tolist() == [1, 1, 1]
    assert stats["pre_upsample_output_stride"].tolist() == [1, 2, 2]
    assert stats["backward_valid_lost"] == Lost(0, 0, 0, 0)


@pytest.mark.cuda
def test_upsample_backward_statistics_store_backward_valid_lost():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn.eps = 1e-5
    scnn.dtype = torch.float32
    scnn.device = torch.device("cuda", torch.cuda.current_device())
    scnn._saved_tensors = {}
    scnn.geometry.module_stats = {}
    scnn._print_verbose = lambda *args, **kwargs: None

    module = torch.nn.Upsample(scale_factor=2, mode="nearest")
    inpt = torch.ones(1, 1, 4, 4, requires_grad=True)
    output = module(inpt)
    scnn.geometry.module_stats[module] = {}

    output.sum().backward()
    scnn._geometry_probe()._backward_gather_statistics_hook(module, (inpt.grad,), (torch.ones_like(output),))

    assert scnn.geometry.module_stats[module]["backward_valid_lost"] == Lost(0, 0, 0, 0)


@pytest.mark.cuda
def test_nearest_upsample_backward_statistics_do_not_store_bilinear_input_lost():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn.eps = 1e-5
    scnn.dtype = torch.float32
    scnn.device = torch.device("cuda", torch.cuda.current_device())
    scnn._saved_tensors = {}
    scnn.geometry.module_stats = {}
    scnn._print_verbose = lambda *args, **kwargs: None

    module = torch.nn.Upsample(scale_factor=2, mode="nearest")
    inpt = torch.ones(1, 1, 4, 4, requires_grad=True)
    output = module(inpt)
    scnn.geometry.module_stats[module] = {}

    output.sum().backward()
    scnn._geometry_probe()._backward_gather_statistics_hook(module, (inpt.grad,), (torch.ones_like(output),))

    stats = scnn.geometry.module_stats[module]
    assert stats["backward_valid_lost"] == Lost(0, 0, 0, 0)
    assert stats.get("upsample_backward_input_lost") is None


@pytest.mark.cuda
def test_converted_nearest_upsample_uses_backward_valid_lost_without_bilinear_input_lost():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    scnn._streaming_reducers = []
    torch_upsample = torch.nn.Upsample(scale_factor=2, mode="nearest")
    scnn.geometry.module_stats = {
        torch_upsample: {
            "grad_lost": Lost(top=0, left=0, bottom=99, right=99),
            "backward_valid_lost": Lost(top=1, left=1, bottom=1, right=1),
            "upsample_backward_input_lost": Lost(top=0, left=0, bottom=0, right=0),
            "output_stride": torch.tensor([1, 1, 1]),
            "pre_upsample_output_stride": torch.tensor([1, 2, 2]),
        }
    }

    module = convert_modules_for_streaming(torch_upsample, scnn.geometry, scnn._streaming_reducers)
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
def test_safe_input_step_accounts_for_upsample_forward_and_backward_lost_regions():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    torch.nn.Module.__init__(scnn)
    scnn.tile_shape = (1, 1, 64, 64)
    scnn.geometry.tile_gradient_lost = Lost(0, 0, 0, 0)
    scnn._print_verbose = lambda *args, **kwargs: None

    module = StreamingUpsample2d(scale_factor=2, mode="bilinear", align_corners=False)
    module.grad_lost = Lost(top=3, left=5, bottom=7, right=11)
    module.upsample_backward_input_lost = Lost(top=2, left=4, bottom=6, right=8)
    module.pre_upsample_output_stride = torch.tensor([1, 4, 4])
    module.output_stride = torch.tensor([1, 2, 2])
    module.post_upsample_output_stride = module.output_stride
    scnn.stream_module = torch.nn.Sequential(module)
    scnn.geometry.module_stats = {module: {"lost": Lost(top=3, left=5, bottom=7, right=11)}}

    safe_h, safe_w = scnn._compute_internal_safe_input_step()

    # Forward loss is in post-upsample output coordinates:
    #   H: 64 - (3 + 7) * 2 = 44
    #   W: 64 - (5 + 11) * 2 = 32
    # Backward input loss is in pre-upsample low-resolution coordinates:
    #   H: 64 - (2 + 6) * 4 = 32
    #   W: 64 - (4 + 8) * 4 = 16
    assert (safe_h, safe_w) == (32, 16)


@pytest.mark.cpu_safe
def test_single_output_valid_input_step_is_reduced_by_upsample_safe_step_without_losing_alignment():
    scnn = StreamingCNN.__new__(StreamingCNN)
    scnn.geometry = ModelTileGeometry()
    torch.nn.Module.__init__(scnn)
    scnn.analytical_plan = None
    scnn.tile_shape = (1, 1, 64, 64)
    scnn.geometry.tile_gradient_lost = Lost(0, 0, 0, 0)
    scnn.geometry.tile_output_shapes = [(1, 1, 32, 32)]
    scnn.geometry.output_stride_per_output = [torch.tensor([1, 2, 2])]
    scnn._print_verbose = lambda *args, **kwargs: None

    module = StreamingUpsample2d(scale_factor=2, mode="bilinear", align_corners=False)
    module.grad_lost = Lost(top=0, left=0, bottom=0, right=0)
    module.upsample_backward_input_lost = Lost(top=3, left=3, bottom=3, right=3)
    module.pre_upsample_output_stride = torch.tensor([1, 4, 4])
    module.output_stride = torch.tensor([1, 2, 2])
    module.post_upsample_output_stride = module.output_stride
    scnn.stream_module = torch.nn.Sequential(module)
    scnn.geometry.module_stats = {module: {"lost": Lost(top=0, left=0, bottom=0, right=0)}}

    step_h, step_w = scnn._compute_valid_input_step([32], [32])

    assert (step_h, step_w) == (40, 40)
