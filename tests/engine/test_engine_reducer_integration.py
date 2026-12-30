"""CUDA-only integration of structural head discovery, pooling and replay."""

import operator

import pytest
import torch
from torch import nn

from tests.engine.helpers import _FixtureSoftplus, _softplus_registry

from lightstream.core.geometry import Sides
from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
from tests.engine.helpers import AllReducerHeadsNet, _make_streaming as _prepare_copy
from tests.equivalence.engine_reference import compare_tiles
from lightstream.core.reducers import FusedAttentionGeMReducer, GeMReducer, MeanReducer, NGWPReducer
from lightstream.core.reducers import SoftmaxAttentionReducer
from lightstream.core.reducers.adapter import ReducerAdapter


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def require_cuda():
    """Guard both reference calls and payload fixtures before any layer construction."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for reducer integration")


def _fixture_registry(model):
    """Declare the fixture's scalar-only pointwise rules on a private registry."""
    registry = _softplus_registry()
    if isinstance(model, SharedRGeMNet):
        # The four exponent branches clamp one input and add scalar offsets.
        # This local rule applies solely to that fixture's scalar additions.
        registry.register_method("clamp_min", geometry=PointwiseGeometry())
        registry.register_function(operator.add, geometry=PointwiseGeometry(), replace=True)
    return registry


def _make_streaming(model, tile_size):
    return _prepare_copy(model, tile_size=tile_size, registry=_fixture_registry(model))


class MixedHeadsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 5, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
        )
        self.raw_head = nn.Conv2d(5, 4, kernel_size=1, bias=False)
        self.reducer_head = nn.Sequential(nn.Conv2d(5, 4, kernel_size=1, bias=False), MeanReducer())

    def forward(self, x):
        feat = self.backbone(x)
        return {"raw": self.raw_head(feat), "reduced": self.reducer_head(feat)}


class GeMHeadNet(nn.Module):
    def __init__(self, learnable_r: bool):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 5, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
        )
        self.gem_head = nn.Sequential(
            nn.Conv2d(5, 3, kernel_size=1, bias=False),
            GeMReducer(r=3.2, eps=1e-6, learnable_r=learnable_r),
        )

    def forward(self, x):
        feat = self.backbone(x)
        return self.gem_head(feat)


class SharedRGeMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = nn.Parameter(torch.tensor(4.0, device="cuda", dtype=torch.float64))
        self.red1 = GeMReducer(r_parameter=self.r)
        self.red2 = GeMReducer(r_parameter=self.r)
        self.red3 = GeMReducer(r_parameter=self.r)
        self.red4 = GeMReducer(r_parameter=self.r)

    def forward(self, x, mask=None):
        x = x.clamp_min(1e-3)
        return (
            self.red1(x, mask=mask),
            self.red2(x + 0.1, mask=mask),
            self.red3(x + 0.2, mask=mask),
            self.red4(x + 0.3, mask=mask),
        )


class NGWPMultiHeadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 5, kernel_size=3, padding=1, bias=False),
            _FixtureSoftplus(),
        )
        self.score_heads = nn.ModuleList([nn.Conv2d(5, 2, kernel_size=1) for _ in range(4)])
        self.activation_heads = nn.ModuleList([nn.Conv2d(5, 2, kernel_size=1) for _ in range(4)])
        self.reducers = nn.ModuleList([NGWPReducer(eps=1e-6) for _ in range(4)])

    def forward(self, x, mask: torch.Tensor | None = None):
        feat = self.backbone(x)
        scores = [head(feat) for head in self.score_heads]
        activation_masks = [torch.sigmoid(head(feat)) for head in self.activation_heads]
        return tuple(
            reducer(score, activation_mask, mask=mask)
            for reducer, score, activation_mask in zip(self.reducers, scores, activation_masks)
        )


class FusedAttentionGeMHeadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 5, kernel_size=3, padding=1, bias=False),
            _FixtureSoftplus(),
        )
        self.value_heads = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(5, 2, kernel_size=1, bias=True), _FixtureSoftplus()),
                nn.Sequential(nn.Conv2d(5, 2, kernel_size=1, bias=True), _FixtureSoftplus()),
                nn.Sequential(nn.Conv2d(5, 2, kernel_size=1, bias=True), _FixtureSoftplus()),
            ]
        )
        self.logit_heads = nn.ModuleList([nn.Conv2d(5, 1, kernel_size=1, bias=True) for _ in range(3)])
        self.reducer = FusedAttentionGeMReducer(r_init=2.5, eps=1e-6)

    def forward(self, x, mask: torch.Tensor | None = None):
        feat = self.backbone(x)
        values = [head(feat) for head in self.value_heads]
        logits = [head(feat) for head in self.logit_heads]
        return self.reducer(*values, *logits, mask=mask)


class ValueLogitsHeadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 6, kernel_size=3, padding=1, bias=False), nn.ReLU())
        self.value_head = nn.Conv2d(6, 3, kernel_size=1, bias=False)
        self.logit_head = nn.Conv2d(6, 3, kernel_size=1, bias=False)
        self.reducer = SoftmaxAttentionReducer()

    def forward(self, x, mask: torch.Tensor | None = None):
        feat = self.backbone(x)
        value = self.value_head(feat)
        logits = self.logit_head(feat)
        reduced = self.reducer(value, logits, mask=mask)
        return reduced, value, logits


def test_streaming_engine_forward_all_reducer_heads_parity():
    torch.manual_seed(7)
    model = AllReducerHeadsNet().double().cuda().eval()
    image = torch.randn(1, 3, 9, 11, device="cuda", dtype=torch.float64)

    with torch.no_grad():
        expected_sum, expected_mean = model(image)

    scnn = _make_streaming(model, tile_size=4)
    with torch.no_grad():
        streamed_sum, streamed_mean = scnn.forward(image)

    assert streamed_sum.shape == expected_sum.shape
    assert streamed_mean.shape == expected_mean.shape
    assert torch.allclose(streamed_sum, expected_sum, atol=1e-11, rtol=1e-9)
    assert torch.allclose(streamed_mean, expected_mean, atol=1e-11, rtol=1e-9)


def test_streaming_engine_forward_mixed_reducer_non_reducer_heads_parity():
    torch.manual_seed(11)
    model = MixedHeadsNet().double().cuda().eval()
    image = torch.randn(1, 3, 10, 12, device="cuda", dtype=torch.float64)

    with torch.no_grad():
        expected = model(image)

    scnn = _make_streaming(model, tile_size=5)
    with torch.no_grad():
        streamed = scnn.forward(image)

    assert streamed["raw"].shape == expected["raw"].shape
    assert streamed["reduced"].shape == expected["reduced"].shape
    assert torch.allclose(streamed["raw"], expected["raw"], atol=1e-11, rtol=1e-9)
    assert torch.allclose(streamed["reduced"], expected["reduced"], atol=1e-11, rtol=1e-9)


def test_streaming_engine_forward_border_tiles_parity_small_image_large_tile():
    torch.manual_seed(3)
    model = MixedHeadsNet().double().cuda().eval()
    image = torch.randn(1, 3, 3, 4, device="cuda", dtype=torch.float64)

    with torch.no_grad():
        expected = model(image)

    scnn = _make_streaming(model, tile_size=8)
    with torch.no_grad():
        streamed = scnn.forward(image)

    assert torch.allclose(streamed["raw"], expected["raw"], atol=1e-11, rtol=1e-9)
    assert torch.allclose(streamed["reduced"], expected["reduced"], atol=1e-11, rtol=1e-9)


def test_streaming_engine_backward_reducer_replay_consumed_debug_mode():
    torch.manual_seed(23)
    model = AllReducerHeadsNet().double().cuda().eval()
    image = torch.randn(1, 3, 9, 11, device="cuda", dtype=torch.float64)

    scnn = _make_streaming(model, tile_size=4)
    scnn.debug_reducer_replay = True

    with torch.no_grad():
        streamed_output = scnn.forward(image)

    grad = tuple(torch.ones_like(head) for head in streamed_output)
    # no exception means replay assignments were consumed and validated
    scnn.backward(image, grad)


def test_streaming_engine_backward_structure_mismatch_error():
    torch.manual_seed(29)
    model = MixedHeadsNet().double().cuda().eval()
    image = torch.randn(1, 3, 6, 7, device="cuda", dtype=torch.float64)

    scnn = _make_streaming(model, tile_size=4)
    with torch.no_grad():
        streamed = scnn.forward(image)

    wrong_grad = (torch.ones_like(streamed["raw"]), torch.ones_like(streamed["reduced"]))
    with pytest.raises(ValueError, match="Gradient output structure does not match"):
        scnn.backward(image, wrong_grad)


def test_streaming_engine_backward_reducer_head_gradient_shape_mismatch_error():
    torch.manual_seed(31)
    model = MixedHeadsNet().double().cuda().eval()
    image = torch.randn(1, 3, 8, 9, device="cuda", dtype=torch.float64)

    scnn = _make_streaming(model, tile_size=4)
    with torch.no_grad():
        streamed = scnn.forward(image)

    wrong_grad = {
        "raw": torch.ones_like(streamed["raw"]),
        "reduced": torch.ones((streamed["reduced"].shape[0], streamed["reduced"].shape[1], 2, 1), device=image.device, dtype=image.dtype),
    }
    with pytest.raises(ValueError, match="Reducer-backed head expects gradient"):
        scnn.backward(image, wrong_grad)


def test_streaming_engine_backward_requires_forward_for_reducer_heads():
    torch.manual_seed(41)
    model = AllReducerHeadsNet().double().cuda().eval()
    image = torch.randn(1, 3, 9, 11, device="cuda", dtype=torch.float64)

    scnn = _make_streaming(model, tile_size=4)

    with torch.no_grad():
        expected_output = model(image)

    grad = tuple(torch.ones_like(head) for head in expected_output)
    with pytest.raises(RuntimeError, match="requires prior streaming forward pass"):
        scnn.backward(image, grad)


@pytest.mark.parametrize(
    ("head_module_name", "expected_streaming_type"),
    [
        ("sum_head.1", ReducerAdapter),
        ("mean_head.1", ReducerAdapter),
    ],
)
def test_streaming_engine_converts_reducer_heads_to_streaming_types(head_module_name, expected_streaming_type):
    model = AllReducerHeadsNet().double().cuda().eval()
    scnn = _make_streaming(model, tile_size=4)
    assert isinstance(scnn.stream_module.get_submodule(head_module_name), expected_streaming_type)


@pytest.mark.parametrize("learnable_r", [False, True])
def test_streaming_engine_gem_conversion_forward_backward_parity(learnable_r):
    torch.manual_seed(53 if learnable_r else 47)
    model = GeMHeadNet(learnable_r=learnable_r).double().cuda().eval()
    reference = GeMHeadNet(learnable_r=learnable_r).double().cuda().eval()
    reference.load_state_dict(model.state_dict())

    image = (torch.rand(1, 3, 9, 11, device="cuda", dtype=torch.float64) + 0.05).requires_grad_(True)
    ref_image = image.detach().clone().requires_grad_(True)

    ref_out = reference(ref_image)
    ref_grad = torch.full_like(ref_out, 0.37)
    torch.autograd.backward(ref_out, ref_grad)

    scnn = _make_streaming(model, tile_size=4)
    assert isinstance(scnn.stream_module.get_submodule("gem_head.1"), ReducerAdapter)
    scnn_image = image.detach().clone()
    stream_out = scnn.forward(scnn_image)
    assert torch.allclose(stream_out, ref_out.detach(), atol=1e-11, rtol=1e-9)

    scnn.backward(scnn_image, ref_grad.detach().clone())

    stream_parameters = dict(scnn.stream_module.named_parameters())
    stream_grads = {name: p.grad for name, p in stream_parameters.items() if p.grad is not None}
    ref_grads = {name: p.grad for name, p in reference.named_parameters() if p.grad is not None}
    for name, ref_param_grad in ref_grads.items():
        assert name in stream_grads
        assert torch.allclose(stream_grads[name], ref_param_grad, atol=1e-11, rtol=1e-9), name

    # input-grad parity under real SCNN execution
    input_model = GeMHeadNet(learnable_r=learnable_r).double().cuda().eval()
    input_model.load_state_dict(reference.state_dict())
    input_scnn = _make_streaming(input_model, tile_size=4)
    assert input_scnn.gather_input_gradient
    scnn_image = image.detach().clone()
    _ = input_scnn.forward(scnn_image)
    input_scnn.backward(scnn_image, ref_grad.detach().clone())
    assert torch.allclose(input_scnn.saliency_map, ref_image.grad.cpu(), atol=1e-11, rtol=1e-9)

    if learnable_r:
        assert reference.gem_head[1].r.grad is not None
        assert "gem_head.1.r" in stream_parameters
        assert stream_grads["gem_head.1.r"] is not None
        assert torch.allclose(stream_grads["gem_head.1.r"], reference.gem_head[1].r.grad, atol=1e-11, rtol=1e-9)


def test_streaming_engine_shared_r_gem_reducers_forward_backward_parity():
    torch.manual_seed(59)
    model = SharedRGeMNet().double().cuda().eval()
    reference = SharedRGeMNet().double().cuda().eval()
    reference.load_state_dict(model.state_dict())

    assert model.red1.r is model.r
    assert model.red2.r is model.r
    assert model.red3.r is model.r
    assert model.red4.r is model.r

    image = (torch.rand(1, 3, 9, 11, device="cuda", dtype=torch.float64) + 0.05).requires_grad_(True)
    ref_image = image.detach().clone().requires_grad_(True)
    mask = torch.rand(9, 11, device="cuda", dtype=torch.float64) > 0.2

    ref_out = reference(ref_image, mask=mask)
    ref_grad = tuple(torch.full_like(out, 0.13 + 0.07 * idx) for idx, out in enumerate(ref_out))
    torch.autograd.backward(ref_out, ref_grad)

    scnn = _make_streaming(model, tile_size=4)
    stream = scnn.stream_module
    assert stream.r is not reference.r
    optimizer = torch.optim.SGD(stream.parameters(), lr=0.03125)
    original_r = stream.r.detach().clone()

    assert isinstance(stream.red1, ReducerAdapter)
    assert isinstance(stream.red2, ReducerAdapter)
    assert isinstance(stream.red3, ReducerAdapter)
    assert isinstance(stream.red4, ReducerAdapter)
    assert stream.red1.r is stream.red2.r
    assert stream.red1.r is stream.red3.r
    assert stream.red1.r is stream.red4.r

    r_param_ids = {
        id(module.r)
        for module in [stream.red1, stream.red2, stream.red3, stream.red4]
    }
    assert len(r_param_ids) == 1
    assert stream.red1.r is stream.r
    assert sum(parameter is stream.r for parameter in stream.parameters()) == 1

    scnn_image = image.detach().clone()
    stream_out = scnn.forward(scnn_image, mask=mask)
    for actual, expected in zip(stream_out, ref_out):
        assert torch.allclose(actual, expected.detach(), atol=1e-11, rtol=1e-9)

    scnn.backward(scnn_image, tuple(grad.detach().clone() for grad in ref_grad), mask=mask)
    assert stream.red1.r.grad is not None
    assert reference.r.grad is not None
    assert torch.allclose(stream.red1.r.grad, reference.r.grad, atol=1e-11, rtol=1e-9)

    input_scnn = _make_streaming(SharedRGeMNet().double().cuda().eval(), tile_size=4)
    input_scnn.stream_module.load_state_dict(reference.state_dict())
    assert input_scnn.gather_input_gradient
    scnn_image = image.detach().clone()
    input_stream_out = input_scnn.forward(scnn_image, mask=mask)
    for actual, expected in zip(input_stream_out, ref_out):
        assert torch.allclose(actual, expected.detach(), atol=1e-11, rtol=1e-9)
    input_scnn.backward(scnn_image, tuple(grad.detach().clone() for grad in ref_grad), mask=mask)
    assert torch.allclose(input_scnn.saliency_map, ref_image.grad.cpu(), atol=1e-11, rtol=1e-9)
    assert torch.allclose(input_scnn.stream_module.red1.r.grad, reference.r.grad, atol=1e-11, rtol=1e-9)
    optimizer.step()
    torch.testing.assert_close(stream.r.detach() - original_r, -0.03125 * reference.r.grad,
                               rtol=1e-9, atol=1e-11)


def test_streaming_engine_mixed_head_reducer_mapping_stable():
    torch.manual_seed(61)
    model = MixedHeadsNet().double().cuda().eval()
    image = torch.randn(1, 3, 13, 9, device="cuda", dtype=torch.float64)

    with torch.no_grad():
        expected = model(image)
    scnn = _make_streaming(model, tile_size=4)
    assert isinstance(scnn.stream_module.reducer_head[1], ReducerAdapter)
    with torch.no_grad():
        stream_first = scnn.forward(image)
        stream_second = scnn.forward(image)

    assert scnn._forward_state.reducer_head_map
    reducer_head_index = next(iter(scnn._forward_state.reducer_head_map.keys()))
    assert reducer_head_index == 1
    assert torch.allclose(stream_first["raw"], expected["raw"], atol=1e-11, rtol=1e-9)
    assert torch.allclose(stream_first["reduced"], expected["reduced"], atol=1e-11, rtol=1e-9)
    assert torch.allclose(stream_second["raw"], expected["raw"], atol=1e-11, rtol=1e-9)
    assert torch.allclose(stream_second["reduced"], expected["reduced"], atol=1e-11, rtol=1e-9)


def test_streaming_engine_multi_input_reducer_forward_odd_borders_with_mask_parity():
    torch.manual_seed(101)
    model = ValueLogitsHeadNet().double().cuda().eval()
    image = torch.randn(1, 3, 9, 13, device="cuda", dtype=torch.float64)
    mask = (torch.arange(9, device="cuda")[:, None] + torch.arange(13, device="cuda")[None, :]) % 3 != 0

    with torch.no_grad():
        expected, expected_values, expected_logits = model(image, mask=mask)

    scnn = _make_streaming(model, tile_size=4)
    with torch.no_grad():
        streamed, values, logits = scnn.forward(image, mask=mask)
    torch.testing.assert_close(values, expected_values, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(logits, expected_logits, rtol=1e-9, atol=1e-11)

    assert torch.allclose(streamed, expected, atol=1e-11, rtol=1e-9)


def test_streaming_engine_multi_input_reducer_backward_positional_input_parity_streaming_vs_nonstreaming():
    torch.manual_seed(103)
    model = ValueLogitsHeadNet().double().cuda().eval()
    reference = ValueLogitsHeadNet().double().cuda().eval()
    reference.load_state_dict(model.state_dict())
    image = torch.randn(1, 3, 11, 9, device="cuda", dtype=torch.float64)
    mask = (torch.rand(11, 9, device="cuda", dtype=torch.float64) > 0.25)

    ref_image = image.clone().requires_grad_(True)
    ref_reduced, ref_value, ref_logits = reference(ref_image, mask=mask)
    grad_reduced = torch.full_like(ref_reduced, 0.21)
    grad_value = torch.zeros_like(ref_value)
    grad_logits = torch.zeros_like(ref_logits)
    torch.autograd.backward((ref_reduced, ref_value, ref_logits), (grad_reduced, grad_value, grad_logits))
    ref_grads = {name: p.grad.detach().clone() for name, p in reference.named_parameters() if p.grad is not None}

    scnn = _make_streaming(model, tile_size=5)
    tiled = image.detach().clone().requires_grad_()
    stream_reduced, stream_value, stream_logits = scnn.forward(tiled, mask=mask)
    assert torch.allclose(stream_reduced, ref_reduced.detach(), atol=1e-11, rtol=1e-9)
    torch.testing.assert_close(stream_value, ref_value, atol=1e-11, rtol=1e-9)
    torch.testing.assert_close(stream_logits, ref_logits, atol=1e-11, rtol=1e-9)
    scnn.backward(tiled, (grad_reduced, grad_value, grad_logits), mask=mask)
    torch.testing.assert_close(tiled.grad, ref_image.grad, rtol=1e-9, atol=1e-11)

    stream_grads = {name: p.grad for name, p in scnn.stream_module.named_parameters() if p.grad is not None}
    for name, ref_grad in ref_grads.items():
        assert name in stream_grads
        assert torch.allclose(stream_grads[name], ref_grad, atol=1e-11, rtol=1e-9), name


def test_ngwp_passthrough_preserves_two_input_payload_order():
    scores = torch.randn(1, 2, 4, 5, device="cuda", dtype=torch.float64)
    activation_masks = torch.rand(1, 2, 4, 5, device="cuda", dtype=torch.float64)
    reducer = NGWPReducer().double().cuda()
    from lightstream.core.reducers.base import capture_spatial_inputs

    native_payload = capture_spatial_inputs((scores, activation_masks))
    streaming = ReducerAdapter(reducer)
    installed_payload = streaming(scores, activation_masks)

    for payload in (native_payload, installed_payload):
        assert len(payload) == 2
        assert torch.equal(payload[0], scores)
        assert torch.equal(payload[1], activation_masks)
        assert payload[0].data_ptr() == scores.data_ptr()
        assert payload[1].data_ptr() == activation_masks.data_ptr()
    assert streaming._last_inputs is installed_payload
    assert streaming._last_output is installed_payload[0]


def test_streaming_engine_four_ngwp_heads_regenerate_eight_tensor_tile_payload_and_forward_parity():
    torch.manual_seed(137)
    model = NGWPMultiHeadNet().double().cuda().eval()
    image = torch.randn(1, 3, 9, 11, device="cuda", dtype=torch.float64)
    mask = torch.rand(9, 11, device="cuda", dtype=torch.float64) > 0.2

    with torch.no_grad():
        expected = model(image, mask=mask)

    scnn = _make_streaming(model, tile_size=4)

    assert all(isinstance(reducer, ReducerAdapter) for reducer in scnn.stream_module.reducers)
    assert len(scnn.geometry.tile_output_shapes) == 8
    assert scnn.analytical_trace.head_groups == ((0, 1), (2, 3), (4, 5), (6, 7))

    with torch.no_grad():
        streamed = scnn.forward(image, mask=mask)

    assert len(streamed) == 4
    for actual, wanted in zip(streamed, expected):
        assert torch.allclose(actual, wanted, atol=1e-11, rtol=1e-9)


def test_streaming_engine_four_ngwp_heads_backward_replay_gradient_parity_for_both_inputs():
    torch.manual_seed(139)
    model = NGWPMultiHeadNet().double().cuda().eval()
    reference = NGWPMultiHeadNet().double().cuda().eval()
    reference.load_state_dict(model.state_dict())
    image = torch.randn(1, 3, 11, 9, device="cuda", dtype=torch.float64)
    mask = torch.rand(11, 9, device="cuda", dtype=torch.float64) > 0.25

    reference_outputs = reference(image.clone().requires_grad_(True), mask=mask)
    output_gradients = tuple(
        torch.full_like(output, 0.11 + 0.07 * index)
        for index, output in enumerate(reference_outputs)
    )
    torch.autograd.backward(reference_outputs, output_gradients)

    scnn = _make_streaming(model, tile_size=5)
    streamed_outputs = scnn.forward(image, mask=mask)
    for actual, wanted in zip(streamed_outputs, reference_outputs):
        assert torch.allclose(actual, wanted.detach(), atol=1e-11, rtol=1e-9)
    scnn.backward(image, output_gradients, mask=mask)

    reference_parameters = dict(reference.named_parameters())
    streaming_parameters = dict(scnn.stream_module.named_parameters())
    for family in ("score_heads", "activation_heads"):
        family_names = [name for name in reference_parameters if name.startswith(family)]
        assert family_names
        for name in family_names:
            assert reference_parameters[name].grad is not None
            assert streaming_parameters[name].grad is not None
            assert torch.allclose(
                streaming_parameters[name].grad,
                reference_parameters[name].grad,
                atol=1e-11,
                rtol=1e-9,
            ), name


def test_streaming_engine_single_input_reducers_compatibility_unchanged():
    torch.manual_seed(107)
    model = AllReducerHeadsNet().double().cuda().eval()
    image = torch.randn(1, 3, 7, 15, device="cuda", dtype=torch.float64)
    mask = (torch.rand(7, 15, device="cuda", dtype=torch.float64) > 0.4)

    with torch.no_grad():
        feat = model.backbone(image)
        expected_sum = model.sum_head[1](model.sum_head[0](feat), mask=mask)
        expected_mean = model.mean_head[1](model.mean_head[0](feat), mask=mask)

    scnn = _make_streaming(model, tile_size=4)
    with torch.no_grad():
        streamed_sum, streamed_mean = scnn.forward(image, mask=mask)

    assert torch.allclose(streamed_sum, expected_sum, atol=1e-11, rtol=1e-9)
    assert torch.allclose(streamed_mean, expected_mean, atol=1e-11, rtol=1e-9)


def test_streaming_engine_releases_slide_references_after_backward():
    scnn = _make_streaming(AllReducerHeadsNet().double().cuda().eval(), tile_size=4)
    image = torch.randn(1, 3, 9, 11, device="cuda", dtype=torch.float64)
    mask = torch.ones(9, 11, dtype=torch.bool, device="cuda")

    with torch.no_grad():
        output = scnn.forward(image, mask=mask)
    scnn.backward(image, tuple(torch.ones_like(head) for head in output), mask=mask)

    assert scnn._forward_state.active_reducer_mask is None
    assert scnn._forward_state.active_reducer_mask_image is None
    assert scnn._forward_state.active_source_image is None
    assert not scnn._forward_state.prepared_reducer_domain_masks
    assert all(reducer.state.output_size is None and reducer.state.statistics is None for reducer in scnn._streaming_reducers)


def test_streaming_engine_releases_slide_references_after_inference_forward():
    scnn = _make_streaming(AllReducerHeadsNet().double().cuda().eval(), tile_size=4)
    image = torch.randn(1, 3, 9, 11, device="cuda", dtype=torch.float64)
    mask = torch.ones(9, 11, dtype=torch.bool, device="cuda")

    with torch.inference_mode():
        scnn.forward(image, mask=mask)

    assert scnn._forward_state.active_reducer_mask is None
    assert scnn._forward_state.active_reducer_mask_image is None
    assert scnn._forward_state.active_source_image is None
    assert not scnn._forward_state.prepared_reducer_domain_masks
    assert all(reducer.state.output_size is None and reducer.state.statistics is None for reducer in scnn._streaming_reducers)


def test_streaming_engine_reuses_unchanged_input_transfer_for_backward(monkeypatch):
    scnn = _make_streaming(AllReducerHeadsNet().double().cuda().eval(), tile_size=4)
    scnn.copy_to_gpu = True
    # Only the source is staged on the host. Every convolution uses CUDA.
    image = torch.randn(1, 3, 9, 11, dtype=torch.float64, device="cpu")
    original_to = torch.Tensor.to
    transfers = []

    def tracked_to(tensor, *args, **kwargs):
        if tensor is image:
            transfers.append(1)
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", tracked_to)
    with torch.no_grad():
        output = scnn.forward(image)
    scnn.backward(image, tuple(torch.ones_like(head) for head in output))

    assert len(transfers) == 1


def test_streaming_engine_multi_input_reducer_failure_on_shape_mismatch():
    torch.manual_seed(109)
    model = ValueLogitsHeadNet().double().cuda().eval()
    image = torch.randn(1, 3, 9, 9, device="cuda", dtype=torch.float64)
    scnn = _make_streaming(model, tile_size=4)
    with torch.no_grad():
        _ = scnn.forward(image)

    assert scnn._forward_state.reducer_head_map[0] is scnn.stream_module.reducer
    scnn._forward_state.reducer_input_indices = {0: (0, 1)}
    bad_outputs = tuple(
        torch.randn(1, 3, height, 3, device="cuda", dtype=torch.float64)
        for height in (3, 2, 3)
    )
    with pytest.raises(RuntimeError, match="intersection"):
        scnn._assembly()._stitch_forward_outputs(
            [None] * 3, bad_outputs, 0, 0, Sides(False, False, False, False), None
        )


def test_streaming_engine_multi_input_reducer_failure_on_input_order_mismatch():
    torch.manual_seed(113)
    model = ValueLogitsHeadNet().double().cuda().eval()
    scnn = _make_streaming(model, tile_size=4)
    scnn._forward_state.output_heights = [9] * len(scnn.geometry.tile_output_shapes)
    scnn._forward_state.output_widths = [9] * len(scnn.geometry.tile_output_shapes)
    scnn._forward_state.reducer_head_map = {0: scnn.stream_module.reducer}
    scnn._forward_state.reducer_input_indices = {0: (0, 2, 1)}
    with pytest.raises(RuntimeError, match="input index order mismatch"):
        tile = torch.randn(1, 3, 3, 3, device="cuda", dtype=torch.float64)
        scnn._assembly()._stitch_forward_outputs(
            [None] * 3, (tile,) * 3, 0, 0, Sides(False, False, False, False), None
        )


def test_fused_attention_gem_adapter_captures_all_inputs():
    reducer = ReducerAdapter(FusedAttentionGeMReducer(value_weights=(0.2, 0.5, 0.3)).double().cuda())
    values = [torch.rand(1, 2, 4, 5, device="cuda", dtype=torch.float64) for _ in range(3)]
    logits = [torch.randn(1, 1, 4, 5, device="cuda", dtype=torch.float64) for _ in range(3)]
    payload = reducer(*values, *logits)
    assert len(payload) == 6
    assert reducer._last_inputs is payload
    assert reducer._last_output is payload[0]
    for actual, source in zip(payload, (*values, *logits)):
        assert actual.data_ptr() == source.data_ptr()
        torch.testing.assert_close(actual, source, rtol=0, atol=0)


def test_streaming_engine_fused_attention_gem_six_payloads_produce_one_public_head():
    torch.manual_seed(131)
    model = FusedAttentionGeMHeadNet().double().cuda().eval()
    image = torch.rand(1, 3, 9, 11, device="cuda", dtype=torch.float64) + 0.05
    mask = torch.rand(9, 11, device="cuda", dtype=torch.float64) > 0.2

    with torch.no_grad():
        expected = model(image, mask=mask)

    scnn = _make_streaming(model, tile_size=4)
    assert isinstance(scnn.stream_module.reducer, ReducerAdapter)
    assert len(scnn.geometry.tile_output_shapes) == 6
    assert scnn.analytical_trace.head_groups == (tuple(range(6)),)

    with torch.no_grad():
        streamed = scnn.forward(image, mask=mask)

    assert isinstance(streamed, torch.Tensor)
    assert streamed.shape == expected.shape == (1, 2, 1, 1)
    assert scnn._forward_state.reducer_input_indices == {0: tuple(range(6))}
    assert torch.allclose(streamed, expected, atol=1e-11, rtol=1e-9)

    # Every private value/logit branch must contribute to delayed replay.
    compare_tiles(model, image, (4, 6), mask=mask, registry=_fixture_registry(model))
