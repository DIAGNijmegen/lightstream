import copy
import math
import os
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lightstream.core.analytical_geometry.errors import (
    InvalidTileError, UnsupportedGeometryError, UnsupportedTileError,
)
from lightstream.core.analytical_geometry.forward import ForwardCall
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, Operand, OperandDependency, OperatorContext, SpatialOperand,
)
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.operators.spatial.attention import NeighborhoodAttentionGeometry
from lightstream.core.analytical_geometry.requirements import derive_requirements
from lightstream.core.analytical_geometry.spatial import Spatial, pair
from lightstream.core.defaults import production_registry
from lightstream.core.layers import (
    ChannelLayerNorm,
)
from lightstream.core.layers.streamingneighborhoodattention import (
    NeighborhoodAttention2D,
    StreamingNeighborhoodAttention2D,
)
from lightstream.core.scnn.scnn import StreamingCNN
from lightstream.core.scnn.utils import Box, Lost
from lightstream.models.nat import (
    ConvDownsampler,
    NCHWNAT,
)

SUPPORTED_NATTEN_VERSION = "0.17.5"
_REL_POS_BIAS_PARAMETER = "rpb"

# Full-frame and streamed NCHW execute the same operators.  Keep this comparison
# substantially tighter so layout tolerance cannot hide a streaming defect.
_SAME_LAYOUT_RTOL = 2e-4
_SAME_LAYOUT_ATOL = 2e-5


@pytest.fixture
def architecture_only(monkeypatch):
    """Use shape-only parameters and reject both model calls and backend creation."""
    from lightstream.models.nat import nchw

    def unexpected_execution(*args, **kwargs):
        pytest.fail("Architecture checks must never run a module or resolve attention")

    monkeypatch.setattr(nn.Module, "_call_impl", unexpected_execution)
    monkeypatch.setattr(nchw, "NCHWNATLayer", unexpected_execution)
    with torch.device("meta"):
        yield


@pytest.mark.cpu_safe
def test_named_nat_factory_rejects_nonzero_stochastic_rates(monkeypatch, architecture_only):
    from lightstream.models.nat import factories
    monkeypatch.setattr(factories, "prepare_streaming", lambda build, **kwargs: build())
    with pytest.raises(ValueError, match="stochastic"):
        factories.streaming_nat_tiny(tile_size=32, model_kwargs={"drop_rate": 0.1})


@pytest.mark.cpu_safe
def test_nchw_nat_constructor_defaults_stochastic_rates_to_zero(architecture_only):
    model = NCHWNAT(
        embed_dim=8,
        mlp_ratio=2,
        depths=[0, 0, 0, 0],
        num_heads=[1, 2, 4, 8],
    )

    assert len(model.levels) == 4
    assert all(not level.blocks for level in model.levels)
    assert all(weight.is_meta for weight in model.parameters())


@pytest.mark.cpu_safe
@pytest.mark.parametrize("setting", ["drop_rate", "attn_drop_rate", "drop_path_rate"])
def test_nchw_nat_rejects_nonzero_stochastic_rates(setting, architecture_only):
    with pytest.raises(ValueError, match=setting):
        NCHWNAT(
            embed_dim=8,
            mlp_ratio=2,
            depths=[0, 0, 0, 0],
            num_heads=[1, 2, 4, 8],
            **{setting: 0.1},
        )


def _assert_close_with_diagnostics(
    actual,
    expected,
    *,
    rtol,
    atol,
    quantity,
    parameter_name=None,
    cycle=None,
    streaming=None,
    coordinate_space=None,
):
    """Assert closeness and report useful CUDA parity diagnostics on failure."""
    try:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        return
    except AssertionError as error:
        original_error = str(error)
    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        raise AssertionError(f"{quantity}: {original_error}")
    if (actual.shape != expected.shape or actual.dtype != expected.dtype
            or actual.device != expected.device or actual.layout != expected.layout
            or actual.numel() == 0):
        raise AssertionError(f"{quantity}: {original_error}")

    actual_detached = actual.detach()
    expected_detached = expected.detach()
    absolute_difference = (actual_detached - expected_detached).abs()
    maximum_absolute_difference = absolute_difference.max().item()
    mismatch_count = (
        ~torch.isclose(actual_detached, expected_detached, rtol=rtol, atol=atol)
    ).sum().item()
    maximum_magnitude = torch.maximum(
        actual_detached.abs().max(), expected_detached.abs().max()
    ).item()

    # Relative errors at numerical zero are uninformative and can be enormous.
    # Use the assertion's absolute bound as the definition of "near zero".
    denominator = torch.maximum(actual_detached.abs(), expected_detached.abs())
    away_from_zero = denominator > max(atol, torch.finfo(denominator.dtype).eps)
    if away_from_zero.any():
        maximum_relative_difference = (
            (absolute_difference[away_from_zero] / denominator[away_from_zero])
            .max()
            .item()
        )
    else:
        maximum_relative_difference = 0.0

    context = [quantity]
    if parameter_name is not None:
        context.append(f"parameter={parameter_name!r}")
    if cycle is not None:
        context.append(f"cycle={cycle}")
    flat_index = int(absolute_difference.argmax().item())
    maximum_index = []
    for size in reversed(absolute_difference.shape):
        maximum_index.append(flat_index % size)
        flat_index //= size
    maximum_index.reverse()
    index = tuple(maximum_index)
    context.append(f"max_diff_index={index}")
    context.append(
        f"actual_at_max={actual_detached[index].item():.9g}, "
        f"expected_at_max={expected_detached[index].item():.9g}"
    )
    if streaming is not None and coordinate_space not in {"input", "output"}:
        raise ValueError(
            "coordinate_space must be 'input' or 'output' when streaming "
            "diagnostics are requested"
        )
    if streaming is not None and actual_detached.ndim >= 4:
        starts = [(int(y), int(x)) for y, x, _ in streaming._forward_state.tiles]
        context.append(f"input_tile_starts={starts}")

        valid_heights, valid_widths = streaming._compute_valid_output_sizes()
        step_y, step_x = streaming._compute_valid_input_step(
            valid_heights, valid_widths
        )
        rows = sorted({y for y, _ in starts})
        columns = sorted({x for _, x in starts})

        def boundary_kind(coordinate, boundaries, axis_starts, step):
            shifted_boundaries = set()
            for position, start in enumerate(axis_starts):
                if start != position * step:
                    shifted_boundaries.update(boundaries[position])
            boundaries = {value for pair in boundaries for value in pair}
            if coordinate not in boundaries:
                return "not-on-tile-boundary"
            return "shifted" if coordinate in shifted_boundaries else "regular"

        y, x = maximum_index[-2:]
        if coordinate_space == "input":
            input_y, input_x = maximum_index[-2:]
            y_boundaries = [
                (start, start + int(streaming.tile_shape[-2])) for start in rows
            ]
            x_boundaries = [
                (start, start + int(streaming.tile_shape[-1])) for start in columns
            ]
        else:
            stride = streaming.geometry.output_stride_per_output[0]
            stride_y, stride_x = int(stride[1]), int(stride[2])
            input_y, input_x = y * stride_y, x * stride_x
            y_boundaries = [
                (start // stride_y, start // stride_y + valid_heights[0])
                for start in rows
            ]
            x_boundaries = [
                (start // stride_x, start // stride_x + valid_widths[0])
                for start in columns
            ]

        context.append(f"max_diff_input_coordinate=(y={input_y}, x={input_x})")
        context.append(
            "tile_boundary="
            f"(y={boundary_kind(y, y_boundaries, rows, step_y)}, "
            f"x={boundary_kind(x, x_boundaries, columns, step_x)})"
        )
    convolution = getattr(torch.backends.cudnn, "conv", None)
    if hasattr(convolution, "fp32_precision"):
        precision = (
            f"matmul_fp32={torch.backends.cuda.matmul.fp32_precision}, "
            f"cudnn_conv_fp32={convolution.fp32_precision}"
        )
    else:
        precision = (
            f"float32_matmul_precision={torch.get_float32_matmul_precision()}, "
            f"cudnn_allow_tf32={torch.backends.cudnn.allow_tf32}"
        )
    message = (
        f"{', '.join(context)}; max_abs_diff={maximum_absolute_difference:.9g}; "
        f"max_rel_diff_away_from_zero={maximum_relative_difference:.9g}; "
        f"max_tensor_magnitude={maximum_magnitude:.9g}; "
        f"mismatched={mismatch_count}/{actual_detached.numel()}; "
        f"dtype={actual_detached.dtype}; "
        f"{precision}; "
        f"{original_error}"
    )
    raise AssertionError(message)


@pytest.mark.cpu_safe
def test_close_diagnostics_identify_parameter_cycle_and_error_scales():
    with pytest.raises(AssertionError) as error:
        _assert_close_with_diagnostics(
            torch.tensor([0.0, 2.0]),
            torch.tensor([0.0, 1.0]),
            rtol=0,
            atol=1e-6,
            quantity="accumulated parameter gradient",
            parameter_name="blocks.1.attn.qkv.weight",
            cycle=2,
        )

    message = str(error.value)
    assert "parameter='blocks.1.attn.qkv.weight'" in message
    assert "cycle=2" in message
    assert "max_abs_diff=1" in message
    assert "max_rel_diff_away_from_zero=0.5" in message
    assert "max_tensor_magnitude=2" in message
    assert "mismatched=1/2" in message
    assert "max_diff_index=(1,)" in message
    assert "actual_at_max=2, expected_at_max=1" in message


@pytest.mark.cpu_safe
def test_close_diagnostics_keep_image_gradients_in_input_coordinates():
    class FakeStreaming:
        tile_shape = (1, 3, 10, 10)
        geometry = SimpleNamespace(output_stride_per_output=[torch.tensor([1, 4, 4])])
        _forward_state = SimpleNamespace(
            tiles=[(y, x, None) for y in (0, 6, 8) for x in (0, 6, 8)]
        )

        @staticmethod
        def _compute_valid_output_sizes():
            return [2], [2]

        @staticmethod
        def _compute_valid_input_step(valid_heights, valid_widths):
            assert (valid_heights, valid_widths) == ([2], [2])
            return 6, 6

    actual = torch.zeros(1, 1, 19, 19)
    expected = actual.clone()
    expected[..., 18, 18] = 1

    with pytest.raises(AssertionError) as error:
        _assert_close_with_diagnostics(
            actual,
            expected,
            rtol=0,
            atol=0,
            quantity="streamed image gradient",
            streaming=FakeStreaming(),
            coordinate_space="input",
        )

    message = str(error.value)
    assert "max_diff_input_coordinate=(y=18, x=18)" in message
    assert "tile_boundary=(y=shifted, x=shifted)" in message


@pytest.mark.cpu_safe
def test_nchw_conv_downsampler_architecture(architecture_only):
    downsampler = ConvDownsampler(dim=5)

    assert downsampler.reduction.in_channels == 5
    assert downsampler.reduction.out_channels == 10
    assert downsampler.reduction.kernel_size == (3, 3)
    assert downsampler.reduction.stride == (2, 2)
    assert downsampler.reduction.padding == (1, 1)
    assert downsampler.reduction.bias is None
    assert isinstance(downsampler.norm, ChannelLayerNorm)
    assert downsampler.norm.num_channels == 10


@pytest.fixture(scope="session")
def natten_backend():
    """Load only the production NATTEN API for real-backend parity tests."""
    if not torch.cuda.is_available():
        pytest.fail("Real attention requires CUDA before backend import")
    try:
        import natten as backend
        import timm  # noqa: F401
    except ImportError:
        if os.environ.get("LIGHTSTREAM_REQUIRE_NATTEN") == "1":
            pytest.fail(
                "the production NAT job requires the real NATTEN backend; "
                "install the pinned 'nat' optional dependency"
            )
        pytest.skip("optional NATTEN and timm installation required")

    assert backend.__version__ == SUPPORTED_NATTEN_VERSION, (
        "real-NATTEN parity tests require the v0.17.5-blackwell build; "
        f"found NATTEN {backend.__version__!r}"
    )
    return backend


@pytest.fixture(autouse=True)
def _natten_diagnostic_ieee_fp32(request, monkeypatch):
    """Optionally compare real-NATTEN paths under a restored IEEE FP32 policy."""
    if (request.node.get_closest_marker("natten") is None
            or os.environ.get("LIGHTSTREAM_NATTEN_DIAGNOSTIC_IEEE") != "1"):
        yield
        return

    convolution = getattr(torch.backends.cudnn, "conv", None)
    with monkeypatch.context() as policy:
        if hasattr(convolution, "fp32_precision"):
            policy.setattr(convolution, "fp32_precision", "ieee")
            policy.setattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")
            yield
        else:
            precision = torch.get_float32_matmul_precision()
            policy.setattr(torch.backends.cudnn, "allow_tf32", False)
            try:
                torch.set_float32_matmul_precision("highest")
                yield
            finally:
                torch.set_float32_matmul_precision(precision)


@contextmanager
def _temporarily_disable_natten_tf32(backend):
    """Disable NATTEN GEMM TF32 and restore its previous setting on exit."""
    previous = backend.is_tf32_in_gemm_na_enabled()
    try:
        backend.use_tf32_in_gemm_na(False)
        if backend.is_tf32_in_gemm_na_enabled():
            raise AssertionError("NATTEN GEMM TF32 remained enabled")
        yield
    finally:
        backend.use_tf32_in_gemm_na(previous)


@pytest.fixture(autouse=True)
def _natten_diagnostic_disable_tf32(request):
    """Optionally scope NATTEN GEMM TF32 off to a real-backend parity test."""
    if (request.node.get_closest_marker("natten") is None
            or os.environ.get("LIGHTSTREAM_NATTEN_DISABLE_TF32") != "1"):
        yield
        return

    backend = request.getfixturevalue("natten_backend")
    previous = backend.is_tf32_in_gemm_na_enabled()
    with _temporarily_disable_natten_tf32(backend):
        print(f"NATTEN_TF32_DIAGNOSTIC: enabled=False, previous={previous}")
        yield


@pytest.mark.cpu_safe
@pytest.mark.parametrize("initial", [False, True])
def test_natten_tf32_diagnostic_restores_previous_setting(initial):
    class FakeBackend:
        def __init__(self, value):
            self.enabled = value

        def is_tf32_in_gemm_na_enabled(self):
            return self.enabled

        def use_tf32_in_gemm_na(self, value):
            self.enabled = value

    backend = FakeBackend(initial)
    with _temporarily_disable_natten_tf32(backend):
        assert backend.enabled is False
    assert backend.enabled is initial

    with pytest.raises(RuntimeError, match="diagnostic failure"):
        with _temporarily_disable_natten_tf32(backend):
            assert backend.enabled is False
            raise RuntimeError("diagnostic failure")
    assert backend.enabled is initial


@contextmanager
def _temporarily_set_natten_gemm(backend, enabled):
    """Select the NATTEN GEMM route and restore its previous setting on exit."""
    previous = backend.is_gemm_na_enabled()
    try:
        backend.use_gemm_na(enabled)
        if backend.is_gemm_na_enabled() != enabled:
            raise AssertionError("NATTEN GEMM route did not match the requested setting")
        yield
    finally:
        backend.use_gemm_na(previous)


@pytest.fixture(autouse=True)
def _natten_diagnostic_gemm_route(request):
    """Optionally scope the NATTEN GEMM route to a real-backend parity test."""
    route = os.environ.get("LIGHTSTREAM_NATTEN_GEMM_ROUTE")
    if request.node.get_closest_marker("natten") is None or route is None:
        yield
        return
    if route not in {"on", "off"}:
        pytest.fail("LIGHTSTREAM_NATTEN_GEMM_ROUTE must be on or off")

    backend = request.getfixturevalue("natten_backend")
    previous = backend.is_gemm_na_enabled()
    enabled = route == "on"
    with _temporarily_set_natten_gemm(backend, enabled):
        print(f"NATTEN_GEMM_DIAGNOSTIC: enabled={enabled}, previous={previous}")
        yield


@pytest.mark.cpu_safe
@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_natten_gemm_diagnostic_restores_previous_setting(initial, enabled):
    class FakeBackend:
        def __init__(self, value):
            self.enabled = value

        def is_gemm_na_enabled(self):
            return self.enabled

        def use_gemm_na(self, value):
            self.enabled = value

    backend = FakeBackend(initial)
    with _temporarily_set_natten_gemm(backend, enabled):
        assert backend.enabled is enabled
    assert backend.enabled is initial
    with pytest.raises(RuntimeError, match="diagnostic failure"):
        with _temporarily_set_natten_gemm(backend, enabled):
            assert backend.enabled is enabled
            raise RuntimeError("diagnostic failure")
    assert backend.enabled is initial


class _LocalNHWCBackend(nn.Module):
    """Small differentiable stand-in used to test the adapter without NATTEN."""

    def __init__(self, channels=4, kernel_size=3, dilation=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.scale = nn.Parameter(torch.linspace(0.7, 1.3, channels))

    def forward(self, value):
        radius = self.dilation * (self.kernel_size - 1) // 2
        nchw = value.permute(0, 3, 1, 2)
        weight = (
            torch.ones(
                nchw.shape[1],
                1,
                self.kernel_size,
                self.kernel_size,
                device=nchw.device,
                dtype=nchw.dtype,
            )
            / self.kernel_size**2
        )
        local = torch.nn.functional.conv2d(
            nchw,
            weight,
            stride=1,
            padding=radius,
            dilation=self.dilation,
            groups=nchw.shape[1],
        )
        return (local * self.scale[None, :, None, None]).permute(0, 2, 3, 1)


class _LinearNHWCBackend(nn.Module):
    """Exercise autocast-sensitive matrix multiplication in replay."""

    def __init__(self, channels=4):
        super().__init__()
        self.kernel_size = 3
        self.dilation = 1
        self.projection = nn.Linear(channels, channels)

    def forward(self, value):
        return self.projection(value)


@pytest.mark.cuda_integration
@pytest.mark.cuda
def test_streaming_attention_supports_explicit_cuda_bfloat16_autocast():
    if not torch.cuda.is_bf16_supported():
        pytest.fail("The attention autocast check requires CUDA BF16 support")
    backend = _LinearNHWCBackend().cuda()
    reference = copy.deepcopy(backend)
    attention = StreamingNeighborhoodAttention2D(attention=backend)
    attention.input_loc = Box(0, 0, 0, 0, None)
    input = torch.randn(1, 4, 5, 5, device="cuda", requires_grad=True)
    reference_input = input.detach().clone().requires_grad_(True)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        reference_output = reference(reference_input.permute(0, 2, 3, 1).contiguous())
    reference_output.sum().backward()

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = attention(input)
        assert output.dtype == torch.bfloat16

    # Backward deliberately starts after the explicit user autocast context.
    # The supported contract is a BF16 forward result with gradients returned
    # in the FP32 input and parameter dtypes; complete-model FP32 parity is
    # covered independently below.
    output.sum().backward()

    torch.testing.assert_close(input.grad, reference_input.grad, rtol=1e-5, atol=1e-6)
    for parameter, reference_parameter in zip(
        attention.attention.parameters(), reference.parameters()
    ):
        assert parameter.grad.dtype == parameter.dtype
        torch.testing.assert_close(
            parameter.grad, reference_parameter.grad, rtol=1e-5, atol=1e-6
        )


def _manual_halo_tiles(module, image, query_shape):
    """Run clipped halo tiles and retain every global query exactly once."""

    def _enlarge_axis(start, end, query_start, query_end, image_extent, minimum_extent):
        """Expand an interval to the backend's minimum supported axis extent."""
        if minimum_extent > image_extent:
            raise ValueError(
                f"minimum tile extent {minimum_extent} exceeds image extent {image_extent}"
            )

        missing = max(0, minimum_extent - (end - start))
        if start == 0:
            end += missing
        elif end == image_extent:
            start -= missing
        else:
            grow_end = min(missing, image_extent - end)
            end += grow_end
            start -= missing - grow_end

        assert 0 <= start <= query_start <= query_end <= end <= image_extent
        assert end - start >= minimum_extent
        return start, end

    support = module.directional_spatial_support
    rows = []
    for query_y in range(0, image.shape[-2], query_shape[0]):
        query_bottom = min(query_y + query_shape[0], image.shape[-2])
        columns = []
        for query_x in range(0, image.shape[-1], query_shape[1]):
            query_right = min(query_x + query_shape[1], image.shape[-1])
            halo_y = max(0, query_y - support.top)
            halo_x = max(0, query_x - support.left)
            halo_bottom = min(image.shape[-2], query_bottom + support.bottom)
            halo_right = min(image.shape[-1], query_right + support.right)
            halo_y, halo_bottom = _enlarge_axis(
                halo_y,
                halo_bottom,
                query_y,
                query_bottom,
                image.shape[-2],
                module.kernel_size[0] * module.dilation[0],
            )
            halo_x, halo_right = _enlarge_axis(
                halo_x,
                halo_right,
                query_x,
                query_right,
                image.shape[-1],
                module.kernel_size[1] * module.dilation[1],
            )
            tile = module(image[:, :, halo_y:halo_bottom, halo_x:halo_right])
            columns.append(
                tile[
                    :,
                    :,
                    query_y - halo_y : query_bottom - halo_y,
                    query_x - halo_x : query_right - halo_x,
                ]
            )
        rows.append(torch.cat(columns, dim=-1))
    return torch.cat(rows, dim=-2)


def _trace_tile_interval(start, end, extent, layers, axis):
    """Bound the input dependencies of an owned interval through all layers."""
    lower, upper = start, end
    alignment = 1
    minimum_extent = 1
    for layer in reversed(layers):
        kernel = layer.kernel_size[axis]
        dilation = layer.dilation[axis]
        alignment = math.lcm(alignment, dilation)
        minimum_extent = max(minimum_extent, kernel * dilation)
        keys = []
        for query in range(lower, upper):
            residue = query % dilation
            count = 1 + (extent - 1 - residue) // dilation
            first = min(max(query // dilation - kernel // 2, 0), count - kernel)
            if first < 0:
                raise ValueError("image cannot accommodate a diagnostic attention window")
            keys.extend((residue + dilation * first,
                         residue + dilation * (first + kernel - 1)))
        lower, upper = min(keys), max(keys) + 1
    lower -= lower % alignment
    if upper - lower < minimum_extent:
        upper = min(extent, lower + minimum_extent)
        if upper - lower < minimum_extent:
            lower = max(0, upper - minimum_extent)
            lower -= lower % alignment
    if upper - lower < minimum_extent:
        raise ValueError("diagnostic tile cannot satisfy NATTEN minimum extent")
    return lower, upper


@pytest.mark.cpu_safe
def test_trace_tile_interval_includes_composed_boundary_dependencies():
    layer = SimpleNamespace(kernel_size=(3, 3), dilation=(1, 1))
    assert _trace_tile_interval(15, 16, 16, [layer, layer], 0) == (12, 16)
    dilated = SimpleNamespace(kernel_size=(3, 3), dilation=(2, 2))
    lower, upper = _trace_tile_interval(15, 17, 18, [layer, dilated], 0)
    assert lower % 2 == 0
    assert lower <= 10 and upper == 18


class _ExplicitFP64Attention(nn.Module):
    """Independent dense FP64 reference for undilated neighborhood attention."""

    def __init__(self, module):
        super().__init__()
        if module.dilation != (1, 1) or module.kernel_size[0] != module.kernel_size[1]:
            raise ValueError("the explicit FP64 reference requires an undilated square kernel")
        self.attention = copy.deepcopy(module.attention).double()
        self.kernel_size = module.kernel_size
        self.dilation = module.dilation
        self.directional_spatial_support = module.directional_spatial_support

    def forward(self, image):
        value = image.permute(0, 2, 3, 1)
        batch, height, width, channels = value.shape
        kernel = self.kernel_size[0]
        heads = self.attention.num_heads
        head_dim = channels // heads
        projected = F.linear(value, self.attention.qkv.weight, self.attention.qkv.bias)
        query, key, values = projected.reshape(
            batch, height, width, 3, heads, head_dim
        ).unbind(dim=3)
        y = torch.arange(height, device=image.device)
        x = torch.arange(width, device=image.device)
        offsets = torch.arange(kernel, device=image.device)
        ky = (y - kernel // 2).clamp(0, height - kernel)[:, None] + offsets
        kx = (x - kernel // 2).clamp(0, width - kernel)[:, None] + offsets
        window_keys = key[:, ky[:, None, :, None], kx[None, :, None, :]]
        window_values = values[:, ky[:, None, :, None], kx[None, :, None, :]]
        scores = torch.einsum("byxhd,byxijhd->byxhij", query, window_keys)
        scores = scores * (head_dim ** -0.5)
        bias_y = ky - y[:, None] + kernel - 1
        bias_x = kx - x[:, None] + kernel - 1
        bias = self.attention.rpb[
            :, bias_y[:, None, :, None], bias_x[None, :, None, :]
        ].permute(1, 2, 0, 3, 4)
        probabilities = (scores + bias).flatten(-2).softmax(dim=-1).reshape_as(scores)
        result = torch.einsum("byxhij,byxijhd->byxhd", probabilities, window_values)
        result = F.linear(
            result.reshape(batch, height, width, channels),
            self.attention.proj.weight, self.attention.proj.bias,
        )
        return result.permute(0, 3, 1, 2).contiguous()


@pytest.mark.cuda
def test_explicit_fp64_attention_uses_shifted_boundary_windows():
    attention = nn.Module()
    attention.num_heads = 1
    attention.qkv = nn.Linear(1, 3, bias=False)
    attention.proj = nn.Linear(1, 1, bias=False)
    attention.rpb = nn.Parameter(torch.zeros(1, 5, 5))
    with torch.no_grad():
        attention.qkv.weight.copy_(torch.tensor([[0.0], [0.0], [1.0]]))
        attention.proj.weight.fill_(1.0)
    module = NeighborhoodAttention2D(attention=attention)
    reference = _ExplicitFP64Attention(module)
    image = torch.arange(12, dtype=torch.float64).reshape(1, 1, 3, 4).requires_grad_(True)
    output = reference(image)
    expected = torch.tensor([[[[5.0, 5.0, 6.0, 6.0]]]], dtype=torch.float64).expand_as(output)
    torch.testing.assert_close(output, expected, rtol=0, atol=1e-12)
    gradient, = torch.autograd.grad(output.sum(), image)
    expected_gradient = torch.tensor([[[[2, 4, 4, 2]]]], dtype=torch.float64).expand_as(image) / 3
    torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=1e-12)


def _trace_fp64_reference(module, image, upstream, query_shape):
    """Compare full and tiled NATTEN with independent full and tiled FP64 math."""
    models = {
        "natten_full": copy.deepcopy(module),
        "natten_tile": copy.deepcopy(module),
        "fp64_full": _ExplicitFP64Attention(module),
        "fp64_tile": _ExplicitFP64Attention(module),
    }
    results = {}
    for name, model in models.items():
        use_fp64 = name.startswith("fp64")
        value = image.detach().to(dtype=torch.float64 if use_fp64 else torch.float32).clone()
        value.requires_grad_(True)
        output = (_manual_halo_tiles(model, value, query_shape)
                  if name.endswith("tile") else model(value))
        parameters = dict(model.named_parameters())
        gradients = torch.autograd.grad(
            output, (value, *parameters.values()), upstream.to(dtype=value.dtype)
        )
        results[name] = {"output": output.detach(), "input": gradients[0].detach()}
        results[name].update({
            f"parameter.{key}": gradient.detach()
            for key, gradient in zip(parameters, gradients[1:])
        })

    for actual_name, expected_name in (
        ("fp64_tile", "fp64_full"),
        ("natten_full", "fp64_full"),
        ("natten_tile", "fp64_tile"),
    ):
        for quantity, actual in results[actual_name].items():
            expected = results[expected_name][quantity]
            actual = actual.double()
            difference = (actual - expected).abs()
            mismatched = (~torch.isclose(actual, expected, rtol=2e-4, atol=2e-5)).sum().item()
            flat_index = int(difference.argmax().item())
            index = []
            for size in reversed(difference.shape):
                index.append(flat_index % size)
                flat_index //= size
            print(
                f"NATTEN_FP64 {actual_name} vs {expected_name} {quantity}: "
                f"mismatched={mismatched}/{actual.numel()}, "
                f"max_abs={difference.max().item():.9g}, "
                f"max_index={tuple(reversed(index))}"
            )


def _trace_attention_tile_divergence(
    model, image, upstream, query_shape, streaming_tile_shape=None, registry=None
):
    """Report bounded full-frame versus independently differentiated tile traces.

    Intermediate values are compared only at owned queries, in image coordinates.
    Each full-frame VJP uses upstream gradients restricted to the same queries as
    its tile. This distinguishes local differences from gradient summation.
    """
    full_model = copy.deepcopy(model)
    tile_model = copy.deepcopy(model)
    full_layers = list(full_model) if isinstance(full_model, nn.Sequential) else [full_model]
    tile_layers = list(tile_model) if isinstance(tile_model, nn.Sequential) else [tile_model]
    full_records = {}
    tile_records = {}
    handles = []

    def install_hooks(layers, records):
        for layer_index, layer in enumerate(layers):
            def capture_proj_input(_module, inputs, key=(layer_index, "proj_input")):
                records[key] = inputs[0].detach()
            handles.append(layer.attention.proj.register_forward_pre_hook(capture_proj_input))
            for name, module in (
                ("qkv", layer.attention.qkv),
                ("proj", layer.attention.proj),
                ("output", layer),
            ):
                def capture(_module, _inputs, output, key=(layer_index, name)):
                    records[key] = output.detach()
                handles.append(module.register_forward_hook(capture))

    # Each entry summarizes all tiles, including the first tile that fails.
    summaries = {}

    def compare(label, actual, expected, tile_origin):
        difference = (actual.detach() - expected.detach()).abs()
        mismatch = ~torch.isclose(actual.detach(), expected.detach(), rtol=2e-4, atol=2e-5)
        count = int(mismatch.sum().item())
        flat = int(difference.argmax().item())
        index = []
        for size in reversed(difference.shape):
            index.append(flat % size)
            flat //= size
        index = tuple(reversed(index))
        maximum = float(difference.max().item())
        summary = summaries.setdefault(label, {
            "comparisons": 0, "mismatched": 0, "first": None, "maximum": -1.0,
            "max_tile": None, "max_index": None,
        })
        summary["comparisons"] += 1
        summary["mismatched"] += count
        if count and summary["first"] is None:
            summary["first"] = tile_origin
        if maximum > summary["maximum"]:
            summary["maximum"] = maximum
            summary["max_tile"] = tile_origin
            summary["max_index"] = index

    try:
        install_hooks(full_layers, full_records)
        install_hooks(tile_layers, tile_records)
        full_input = image.detach().clone().requires_grad_(True)
        full_output = full_model(full_input)
        full_parameters = dict(full_model.named_parameters())
        tile_parameters = dict(tile_model.named_parameters())
        assert full_parameters.keys() == tile_parameters.keys()
        accumulated = {name: torch.zeros_like(value) for name, value in full_parameters.items()}
        accumulated_input = torch.zeros_like(full_input)
        height, width = image.shape[-2:]
        for y in range(0, height, query_shape[0]):
            bottom = min(y + query_shape[0], height)
            y0, y1 = _trace_tile_interval(y, bottom, height, full_layers, 0)
            for x in range(0, width, query_shape[1]):
                right = min(x + query_shape[1], width)
                x0, x1 = _trace_tile_interval(x, right, width, full_layers, 1)
                origin = (y, x)
                tile_input = image[:, :, y0:y1, x0:x1].detach().clone().requires_grad_(True)
                tile_records.clear()
                tile_output = tile_model(tile_input)
                for layer_index in range(len(full_layers)):
                    for name in ("qkv", "proj_input", "proj", "output"):
                        full_value = full_records[(layer_index, name)]
                        tile_value = tile_records[(layer_index, name)]
                        if name == "output":
                            full_region = full_value[:, :, y:bottom, x:right]
                            tile_region = tile_value[:, :, y-y0:bottom-y0, x-x0:right-x0]
                        else:
                            full_region = full_value[:, y:bottom, x:right, :]
                            tile_region = tile_value[:, y-y0:bottom-y0, x-x0:right-x0, :]
                        compare(f"layer{layer_index}.{name}", tile_region, full_region, origin)

                restricted = torch.zeros_like(full_output)
                restricted[:, :, y:bottom, x:right] = upstream[:, :, y:bottom, x:right]
                full_gradients = torch.autograd.grad(
                    full_output, (full_input, *full_parameters.values()),
                    restricted, retain_graph=True,
                )
                tile_gradients = torch.autograd.grad(
                    tile_output[:, :, y-y0:bottom-y0, x-x0:right-x0],
                    (tile_input, *tile_parameters.values()),
                    upstream[:, :, y:bottom, x:right],
                )
                compare("input.vjp", tile_gradients[0], full_gradients[0][:, :, y0:y1, x0:x1], origin)
                accumulated_input[:, :, y0:y1, x0:x1] += tile_gradients[0]
                outside = full_gradients[0].clone()
                outside[:, :, y0:y1, x0:x1] = 0
                compare("input.outside_halo", outside, torch.zeros_like(outside), origin)
                for (name, _), full_gradient, tile_gradient in zip(
                    full_parameters.items(), full_gradients[1:], tile_gradients[1:]
                ):
                    compare(f"parameter.{name}.vjp", tile_gradient, full_gradient, origin)
                    accumulated[name] += tile_gradient

        dense_gradients = torch.autograd.grad(
            full_output, (full_input, *full_parameters.values()), upstream
        )
        compare("input.sum", accumulated_input, dense_gradients[0], "all")
        for (name, _), dense_gradient in zip(full_parameters.items(), dense_gradients[1:]):
            compare(f"parameter.{name}.sum", accumulated[name], dense_gradient, "all")
        if streaming_tile_shape is not None:
            streaming = StreamingCNN(
                copy.deepcopy(model), tile_shape=streaming_tile_shape,
                registry=registry, copy_to_gpu=True, statistics_on_cpu=False,
            )
            streaming_input = image.detach().clone().requires_grad_(True)
            streaming_output = streaming(streaming_input)
            compare("streaming.output", streaming_output, full_output.detach(), "all")
            streaming.backward(streaming_input, upstream)
            compare("streaming.input", streaming_input.grad, dense_gradients[0], "all")
            compare("streaming.input_vs_manual", streaming_input.grad, accumulated_input, "all")
            streaming_parameters = dict(streaming.stream_module.named_parameters())
            assert streaming_parameters.keys() == full_parameters.keys()
            for (name, _), dense_gradient in zip(full_parameters.items(), dense_gradients[1:]):
                compare(f"streaming.parameter.{name}", streaming_parameters[name].grad, dense_gradient, "all")
                compare(f"streaming_vs_manual.parameter.{name}", streaming_parameters[name].grad, accumulated[name], "all")
        print("NATTEN_TRACE: index is local to the compared tensor; tile is the owned query origin")
        for label, summary in summaries.items():
            print(f"NATTEN_TRACE {label}: {summary}")
    finally:
        for handle in handles:
            handle.remove()


def _assert_named_parameter_state_matches(actual, expected, attribute=None):
    actual_parameters = dict(actual.named_parameters())
    expected_parameters = dict(expected.named_parameters())
    assert actual_parameters.keys() == expected_parameters.keys()
    for name in expected_parameters:
        actual_value = actual_parameters[name]
        expected_value = expected_parameters[name]
        if attribute is not None:
            actual_value = getattr(actual_value, attribute)
            expected_value = getattr(expected_value, attribute)
        _assert_close_with_diagnostics(
            actual_value,
            expected_value,
            rtol=2e-4,
            atol=2e-5,
            quantity=f"named parameter {name!r} {attribute or 'value'} differs",
        )


def _region_masks(height, width, query_shape, radius):
    """Return masks that make tile-boundary and image-boundary failures legible."""
    y = torch.arange(height)[:, None]
    x = torch.arange(width)[None, :]
    horizontal = torch.zeros((height, width), dtype=torch.bool)
    vertical = torch.zeros_like(horizontal)
    for seam in range(query_shape[0], height, query_shape[0]):
        horizontal |= (y - seam).abs() <= radius
    for seam in range(query_shape[1], width, query_shape[1]):
        vertical |= (x - seam).abs() <= radius

    true_edge = (y == 0) | (y == height - 1) | (x == 0) | (x == width - 1)
    corner = ((y == 0) | (y == height - 1)) & ((x == 0) | (x == width - 1))
    return {
        "horizontal seams": horizontal,
        "vertical seams": vertical,
        "seam intersections": horizontal & vertical,
        "true edges": true_edge,
        "corners": corner,
    }


def _assert_spatial_regions_match(actual, expected, query_shape, radius, quantity):
    _assert_close_with_diagnostics(
        actual, expected, rtol=2e-4, atol=2e-5, quantity=f"complete {quantity}"
    )
    for region, mask in _region_masks(
        *expected.shape[-2:], query_shape, radius
    ).items():
        assert mask.any(), f"test geometry did not create {region}"
        _assert_close_with_diagnostics(
            actual[..., mask],
            expected[..., mask],
            rtol=2e-4,
            atol=2e-5,
            quantity=f"{quantity} differs at {region}",
        )


def _make_natten(natten_backend, channels, heads, kernel_size, dilation):
    # Spell out the production NAT configuration. Keep both attention-weight
    # and projection dropout disabled so tiled and untiled executions are
    # deterministic and directly comparable.
    attention = natten_backend.NeighborhoodAttention2D(
        dim=channels,
        num_heads=heads,
        kernel_size=kernel_size,
        dilation=dilation,
        rel_pos_bias=True,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    )
    attention_parameters = dict(attention.named_parameters())
    assert _REL_POS_BIAS_PARAMETER in attention_parameters
    assert attention.attn_drop.p == 0.0
    assert attention.proj_drop.p == 0.0
    return attention.float()


class _LinearMlp(nn.Module):
    """Original NHWC NAT MLP, with dropout deliberately omitted."""

    def __init__(self, channels, hidden_channels):
        super().__init__()
        self.fc1 = nn.Linear(channels, hidden_channels)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_channels, channels)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class _NHWCNATLayer(nn.Module):
    """Direct-layout oracle using only original NAT/PyTorch operations."""

    def __init__(self, attention, channels, hidden_channels, layer_scale=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)
        self.attn = attention
        self.norm2 = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = _LinearMlp(channels, hidden_channels)
        if layer_scale is not None:
            self.gamma1 = nn.Parameter(torch.full((channels,), layer_scale))
            self.gamma2 = nn.Parameter(torch.full((channels,), layer_scale))

    def forward(self, x):
        attention = self.attn(self.norm1(x))
        if hasattr(self, "gamma1"):
            attention = self.gamma1 * attention
        x = x + attention
        mlp = self.mlp(self.norm2(x))
        if hasattr(self, "gamma2"):
            mlp = self.gamma2 * mlp
        return x + mlp


def _dilated_dependency(length, kernel, before, after):
    """Bound all retained queries on their two interleaved residue grids."""
    if before < 0 or after < 0 or before + after >= length or length < 2 * kernel:
        raise ValueError("the fixture needs a full window and at least one query")
    first_key, last_key = length, -1
    # A translated tile relabels residues. Successive local queries may wrap
    # back to an earlier first key, so just considering the endpoints fails.
    for query in range(before, length - after):
        residue = query % 2
        count = 1 + (length - 1 - residue) // 2
        start = min(max(query // 2 - kernel // 2, 0), count - kernel)
        first = residue + 2 * start
        first_key = min(first_key, first)
        last_key = max(last_key, first + 2 * (kernel - 1))
    return first_key, length - 1 - last_key


class _ParityAttentionGeometry(NeighborhoodAttentionGeometry):
    """Test-only extension for the existing dilation-two backend controls."""

    version = 2

    def cache_fingerprint(self):
        return ("test-dilated-windows", self.version, 2, (3, 5, 7))

    @staticmethod
    def _parity_kernel(call, inputs):
        config = call.configuration
        dilation = pair(config.dilation)
        if dilation == (1, 1):
            return None
        kernel = pair(config.kernel_size)
        stride = pair(config.stride)
        if (dilation != (2, 2) or kernel not in ((3, 3), (5, 5), (7, 7))
                or stride != (1, 1) or len(inputs) != 1
                or any(type(axis) is not int for axis in (*kernel, *stride, *dilation))):
            raise UnsupportedGeometryError(call.target, call.call_id,
                                        "unsupported parity fixture", "use a covered square window")
        return kernel

    def tile_rule(self, call):
        """Keep the tap spacing separate from the replay origin period."""
        kernel = self._parity_kernel(call, call.input_ids)
        if kernel is None:
            return super().tile_rule(call)
        # Each residue needs k taps, but the query halo is only k - 1.
        return TileRule.neighborhood(kernel, dilation=2)

    def forward(self, context):
        kernel = self._parity_kernel(context, context.operands)
        if kernel is None:
            return super().forward(context)
        grid = context.operands[0].grid
        if grid.layout != "NCHW" or grid.stride != (1, 1):
            raise UnsupportedGeometryError(context.target, context.call_id,
                                           "unsupported parity grid", "use unit-stride NCHW")
        if min(grid.height, grid.width) < 2 * kernel[0]:
            raise UnsupportedTileError(context.target, context.call_id,
                                       "incomplete residue window", "increase both tile axes")
        radius = kernel[0] - 1
        lost = grid.lost
        borders = Lost(lost.top + radius, lost.left + radius,
                       lost.bottom + radius, lost.right + radius)
        return ForwardGeometry(replace(grid, lost=borders), size_metadata=kernel)

    def backward(self, context, forward, output_lost):
        if pair(context.configuration.dilation) == (1, 1):
            return super().backward(context, forward, output_lost)
        binding, = context.operands
        grid = binding.grid
        kernel = forward.size_metadata[0]
        top, bottom = _dilated_dependency(grid.height, kernel, output_lost.top, output_lost.bottom)
        left, right = _dilated_dependency(grid.width, kernel, output_lost.left, output_lost.right)
        lost = Lost(top, left, bottom, right)
        return BackwardGeometry((OperandDependency(binding.binding_id, lost),))


def _parity_registry():
    registry = production_registry()
    registry.register_streaming_layer(
        StreamingNeighborhoodAttention2D, geometry=_ParityAttentionGeometry(), leaf=True,
        module_configuration=lambda module: (module.kernel_size, module.dilation,
                                             module.stride, module.padding),
        replace=True,
    )
    return registry


def _check_parity_limits(context):
    """Check declared and concrete limits on both axes with metadata alone."""
    registration = _parity_registry().resolve_module(NeighborhoodAttention2D)
    provider = registration.geometry
    source, = context.operands
    call = ForwardCall(context.call_id, context.target, context.args, context.kwargs,
                       (source.binding_id,), context.configuration, registration)
    stock = NeighborhoodAttentionGeometry()
    with pytest.raises(UnsupportedGeometryError, match="dilation 1"):
        stock.tile_rule(call)
    unit = replace(call, configuration=SimpleNamespace(kernel_size=3, dilation=1, stride=1))
    assert provider.tile_rule(unit) == stock.tile_rule(unit)

    for kernel, minimum in ((3, 6), (5, 10), (7, 14)):
        config = SimpleNamespace(kernel_size=kernel, dilation=2, stride=1)
        bound = replace(call, configuration=config)
        limits = derive_requirements(
            (bound,), source.binding_id, (bound.call_id,), ("queries",), ((0,),),
        )
        # At 2k-1, the odd positions have only k-1 taps. At 2k there
        # are k taps per parity, leaving two usable queries at unit stride.
        assert limits.minimum_tile_size == (minimum, minimum)
        assert limits.required_input_alignment == limits.tile_multiple == (1, 1)
        limits.check((minimum, minimum))
        limits.check((minimum + 1, minimum + 1))
        grid = replace(source.grid, height=minimum, width=minimum)
        operands = (replace(source, grid=grid),)
        actual = provider.forward(replace(context, configuration=config, operands=operands))
        radius = kernel - 1
        assert actual.output.lost == Lost(radius, radius, radius, radius)
        for axis in (0, 1):
            shape = [minimum, minimum]
            shape[axis] -= 1
            with pytest.raises(InvalidTileError):
                limits.check(tuple(shape))
            small = replace(source.grid, height=shape[0], width=shape[1])
            operand = replace(source, grid=small)
            with pytest.raises(UnsupportedTileError):
                provider.forward(replace(context, configuration=config, operands=(operand,)))

    for kernel, dilation, stride in ((4, 2, 1), ((3, 5), 2, 1), (9, 2, 1),
                                     (3, (1, 2), 1), (3, 3, 1), (3, 2, 2)):
        config = SimpleNamespace(kernel_size=kernel, dilation=dilation, stride=stride)
        with pytest.raises(UnsupportedGeometryError):
            provider.tile_rule(replace(call, configuration=config))
        with pytest.raises(UnsupportedGeometryError):
            provider.forward(replace(context, configuration=config))


@pytest.mark.cpu_safe
def test_dilated_fixture_residue_envelope_and_shifted_final_crop(monkeypatch):
    """Hand-check a shifted crop and both residue grids using metadata alone."""
    def forbidden(self, input):
        pytest.fail("symbolic geometry must never execute attention")

    monkeypatch.setattr(NeighborhoodAttention2D, "forward", forbidden)
    monkeypatch.setattr(_LocalNHWCBackend, "forward", forbidden)
    config = SimpleNamespace(kernel_size=3, dilation=2, stride=(1, 1))
    grid = Spatial(9, 11, 4, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    call = OperatorContext("attention", "attention_1", (Operand("x"),), (),
                           (SpatialOperand("x", grid),), config)
    with pytest.raises(UnsupportedGeometryError, match="dilation 1"):
        NeighborhoodAttentionGeometry().forward(call)
    _check_parity_limits(call)
    provider = _ParityAttentionGeometry()
    result = provider.forward(call)
    assert result.output.lost == Lost(2, 2, 2, 2)
    assert provider.output_size(((18, 21),), result.size_metadata) == (18, 21)
    # First two queries touch {0, 2, 4} and {1, 3, 5}. With only one query
    # removed at each edge, both endpoints still contribute via interior queries.
    for queries, expected in (
        (Lost(0, 0, 7, 9), Lost(0, 0, 3, 5)),
        (Lost(7, 9, 0, 0), Lost(3, 5, 0, 0)),
        (Lost(1, 1, 1, 1), Lost(0, 0, 0, 0)),
    ):
        assert provider.backward(call, result, queries).dependencies[0].lost == expected

    layer = NeighborhoodAttention2D(attention=_LocalNHWCBackend(kernel_size=3, dilation=2))
    engine = StreamingCNN(layer, tile_shape=(1, 4, 9, 11), copy_to_gpu=False, registry=_parity_registry())
    assert isinstance(engine.stream_module, StreamingNeighborhoodAttention2D)
    assert engine.analytical_plan.geometry.minimum_tile_size == (6, 6)
    plan, heights, widths = engine._plan_image(SimpleNamespace(shape=(1, 4, 18, 21)))
    assert (heights, widths) == ([18], [21])
    assert (plan.valid_input_height, plan.valid_input_width) == (5, 7)
    y, x, sides = list(plan)[-1]
    assert (y, x) == (9, 10)
    assert sides.bottom and sides.right


@pytest.mark.cuda
def test_nchw_wrapper_and_manual_halo_oracle_match_values_gradients_and_step():
    torch.manual_seed(5)
    reference = NeighborhoodAttention2D(
        attention=_LocalNHWCBackend(kernel_size=5, dilation=2)
    )
    tiled = copy.deepcopy(reference)
    reference_image = torch.randn(2, 4, 17, 19, requires_grad=True)
    tiled_image = reference_image.detach().clone().requires_grad_(True)
    upstream = torch.randn_like(reference_image)

    reference_output = reference(reference_image)
    tiled_output = _manual_halo_tiles(tiled, tiled_image, query_shape=(6, 7))
    torch.testing.assert_close(tiled_output, reference_output)

    reference_output.backward(upstream)
    tiled_output.backward(upstream)
    torch.testing.assert_close(tiled_image.grad, reference_image.grad)
    reference_grads = dict(reference.named_parameters())
    tiled_grads = dict(tiled.named_parameters())
    assert reference_grads.keys() == tiled_grads.keys()
    for name in reference_grads:
        torch.testing.assert_close(tiled_grads[name].grad, reference_grads[name].grad)

    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.03)
    tiled_optimizer = torch.optim.SGD(tiled.parameters(), lr=0.03)
    reference_optimizer.step()
    tiled_optimizer.step()
    for name, parameter in reference.named_parameters():
        torch.testing.assert_close(dict(tiled.named_parameters())[name], parameter)


@pytest.mark.cuda
def test_streaming_metadata_conversion_cache_and_restoration():
    module = NeighborhoodAttention2D(attention=_LocalNHWCBackend(kernel_size=3))
    reference_module = copy.deepcopy(module)
    image = torch.randn(2, 4, 11, 13, requires_grad=True)
    streaming_image = image.detach().clone().requires_grad_(True)
    reference = reference_module(image)
    streaming = StreamingCNN(module, tile_shape=(2, 4, 7, 8), copy_to_gpu=True, statistics_on_cpu=False)

    assert isinstance(streaming.stream_module, StreamingNeighborhoodAttention2D)
    assert streaming.stream_module.stride == (1, 1)
    assert streaming.stream_module.directional_spatial_support == Lost(1, 1, 1, 1)
    cache = streaming.get_tile_cache()
    assert cache["plan"]
    assert streaming.geometry.tile_output_lost_all[0] == Lost(1, 1, 1, 1)
    streaming.load_tile_cache(cache)
    assert streaming.stream_module.directional_spatial_support == Lost(1, 1, 1, 1)

    # Replay must consume the image that owns the attention halo. Cache
    # installation is forbidden until that image finishes.
    torch.testing.assert_close(streaming(streaming_image), reference)
    with pytest.raises(RuntimeError, match="pending"):
        streaming.load_tile_cache(cache)

    upstream = torch.randn_like(reference)
    reference.backward(upstream)
    streaming.backward(streaming_image, upstream)
    torch.testing.assert_close(streaming_image.grad, image.grad)
    reference_parameters = dict(reference_module.named_parameters())
    streaming_parameters = dict(streaming.stream_module.named_parameters())
    assert reference_parameters.keys() == streaming_parameters.keys()
    for name, parameter in reference_parameters.items():
        torch.testing.assert_close(streaming_parameters[name].grad, parameter.grad)

    streaming.disable()
    assert type(streaming.stream_module) is NeighborhoodAttention2D


@pytest.mark.cuda
@pytest.mark.natten
def test_real_natten_nhwc_matches_untiled_nchw_wrapper(natten_backend):
    """The adapter must be only a layout conversion around NATTEN 0.17.5."""
    torch.manual_seed(101)
    direct = _make_natten(
        natten_backend, channels=8, heads=2, kernel_size=3, dilation=1
    )
    wrapped = NeighborhoodAttention2D(attention=copy.deepcopy(direct))
    direct_input = torch.randn(1, 11, 13, 8, dtype=torch.float32, requires_grad=True)
    wrapped_input = (
        direct_input.detach().permute(0, 3, 1, 2).contiguous().requires_grad_(True)
    )
    direct_upstream = torch.randn_like(direct_input)
    wrapped_upstream = direct_upstream.permute(0, 3, 1, 2).contiguous()

    direct_output = direct(direct_input)
    wrapped_output = wrapped(wrapped_input)
    torch.testing.assert_close(
        wrapped_output,
        direct_output.permute(0, 3, 1, 2),
        rtol=2e-4,
        atol=2e-5,
    )

    direct_output.backward(direct_upstream)
    wrapped_output.backward(wrapped_upstream)
    torch.testing.assert_close(
        wrapped_input.grad,
        direct_input.grad.permute(0, 3, 1, 2),
        rtol=2e-4,
        atol=2e-5,
    )
    _assert_named_parameter_state_matches(wrapped.attention, direct, attribute="grad")

    torch.optim.SGD(direct.parameters(), lr=0.025).step()
    torch.optim.SGD(wrapped.parameters(), lr=0.025).step()
    _assert_named_parameter_state_matches(wrapped.attention, direct)


@pytest.mark.cuda
@pytest.mark.natten
@pytest.mark.parametrize(
    ("kernel_size", "dilation", "heads", "batch", "image_shape", "query_shape"),
    [
        pytest.param(3, 1, 1, 1, (17, 19), (6, 7), id="baseline-k3-d1-h1-b1"),
        pytest.param(3, 2, 2, 2, (19, 22), (7, 8), id="k3-d2-h2-b2"),
        pytest.param(5, 1, 4, 1, (18, 23), (7, 9), id="k5-d1-h4-b1"),
        pytest.param(5, 2, 2, 2, (21, 25), (6, 7), id="k5-d2-h2-b2"),
        pytest.param(7, 1, 2, 2, (20, 24), (7, 10), id="k7-d1-h2-b2"),
        pytest.param(7, 2, 4, 1, (23, 27), (7, 8), id="k7-d2-h4-b1"),
    ],
)
def test_real_natten_full_manual_and_streaming_match_everywhere(
    natten_backend, kernel_size, dilation, heads, batch, image_shape, query_shape
):
    """Compare values, all gradients, and an SGD step across all execution paths."""
    torch.manual_seed(1000 + kernel_size * 10 + dilation + heads + batch)
    channels = 8
    base = NeighborhoodAttention2D(
        attention=_make_natten(natten_backend, channels, heads, kernel_size, dilation)
    )
    full_module = copy.deepcopy(base)
    manual_module = copy.deepcopy(base)
    streaming_source = copy.deepcopy(base)

    shared_input = torch.randn(
        batch, channels, *image_shape, dtype=torch.float32, requires_grad=True
    )
    full_input = shared_input.detach().clone().requires_grad_(True)
    manual_input = shared_input.detach().clone().requires_grad_(True)
    streaming_input = shared_input.detach().clone().requires_grad_(True)
    upstream = torch.randn(batch, channels, *image_shape, dtype=torch.float32)
    radius = dilation * (kernel_size - 1) // 2

    # A physical stream tile consists of its uniquely-owned query area plus
    # both halos.  Non-divisible image/query sizes exercise shifted final tiles.
    tile_hw = (query_shape[0] + 2 * radius, query_shape[1] + 2 * radius)
    assert image_shape[0] % query_shape[0] and image_shape[1] % query_shape[1]
    streaming = StreamingCNN(
        streaming_source,
        tile_shape=(batch, channels, *tile_hw),
        registry=_parity_registry() if dilation == 2 else None,
        copy_to_gpu=True, statistics_on_cpu=False,
    )

    if os.environ.get("LIGHTSTREAM_NATTEN_TRACE") == "1":
        _trace_attention_tile_divergence(
            base, shared_input, upstream, query_shape,
            streaming_tile_shape=(batch, channels, *tile_hw),
            registry=_parity_registry() if dilation == 2 else None,
        )
    if os.environ.get("LIGHTSTREAM_NATTEN_FP64_REFERENCE") == "1":
        if dilation != 1:
            pytest.fail("the explicit FP64 diagnostic currently supports dilation=1 only")
        _trace_fp64_reference(base, shared_input, upstream, query_shape)

    full_output = full_module(full_input)
    manual_output = _manual_halo_tiles(manual_module, manual_input, query_shape)
    streaming_output = streaming(streaming_input)
    _assert_spatial_regions_match(
        manual_output, full_output, query_shape, radius, "manual output"
    )
    _assert_spatial_regions_match(
        streaming_output, full_output, query_shape, radius, "StreamingCNN output"
    )

    full_output.backward(upstream)
    manual_output.backward(upstream)
    streaming.backward(streaming_input, upstream)
    for execution, module in (
        ("full-frame", full_module),
        ("manual-tiled", manual_module),
        ("StreamingCNN", streaming.stream_module),
    ):
        attention_parameters = dict(module.attention.named_parameters())
        assert _REL_POS_BIAS_PARAMETER in attention_parameters
        assert attention_parameters[_REL_POS_BIAS_PARAMETER].grad is not None, (
            f"{execution} relative-position-bias gradient is missing"
        )
    _assert_spatial_regions_match(
        manual_input.grad, full_input.grad, query_shape, radius, "manual input gradient"
    )
    _assert_spatial_regions_match(
        streaming_input.grad,
        full_input.grad,
        query_shape,
        radius,
        "StreamingCNN input gradient",
    )
    _assert_named_parameter_state_matches(manual_module, full_module, attribute="grad")
    _assert_named_parameter_state_matches(
        streaming.stream_module, full_module, attribute="grad"
    )

    for module in (full_module, manual_module, streaming.stream_module):
        torch.optim.SGD(module.parameters(), lr=0.025).step()
    _assert_named_parameter_state_matches(manual_module, full_module)
    _assert_named_parameter_state_matches(streaming.stream_module, full_module)


@pytest.mark.cuda
@pytest.mark.natten
@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param((3, 1), (3, 1), id="k3-d1-then-k3-d1"),
        pytest.param((7, 1), (7, 1), id="k7-d1-then-k7-d1"),
        pytest.param((3, 1), (3, 2), id="k3-d1-then-k3-d2"),
        pytest.param((7, 1), (7, 2), id="k7-d1-then-k7-d2"),
    ],
)
def test_two_real_natten_layers_match_and_reset_unique_queries(
    natten_backend, first, second
):
    """Two independent attention layers accumulate halos and reset replay state."""
    torch.manual_seed(7000 + first[0] * 100 + second[0] * 10 + second[1])
    batch, channels, heads = 1, 8, 2

    def make_layer(kernel_and_dilation):
        kernel_size, dilation = kernel_and_dilation
        return NeighborhoodAttention2D(
            attention=_make_natten(
                natten_backend,
                channels=channels,
                heads=heads,
                kernel_size=kernel_size,
                dilation=dilation,
            )
        )

    # Construct both wrappers separately: sharing a NATTEN module here would
    # conceal parameter-gradient and unique-query bookkeeping bugs.
    base = nn.Sequential(make_layer(first), make_layer(second))
    full_module = copy.deepcopy(base)
    streaming_source = copy.deepcopy(base)
    assert base[0].attention is not base[1].attention

    radii = tuple(
        dilation * (kernel_size - 1) // 2 for kernel_size, dilation in (first, second)
    )
    accumulated_radius = sum(radii)
    expected_lost = Lost(
        accumulated_radius,
        accumulated_radius,
        accumulated_radius,
        accumulated_radius,
    )

    # The physical tile leaves a 5x7 valid interior after both receptive
    # supports have accumulated.  Pick non-divisible full-image dimensions so
    # the last tile is shifted on both axes rather than landing on the grid.
    query_shape = (5, 7)
    tile_hw = tuple(size + 2 * accumulated_radius for size in query_shape)
    image_shape = [tile_hw[0] + query_shape[0] + 1, tile_hw[1] + query_shape[1] + 1]
    for axis, query_extent in enumerate(query_shape):
        while image_shape[axis] % query_extent == 0:
            image_shape[axis] += 1
    image_shape = tuple(image_shape)
    assert all(tile_hw[axis] - 2 * accumulated_radius > 0 for axis in range(2))
    assert all(image_shape[axis] % query_shape[axis] for axis in range(2))

    streaming = StreamingCNN(
        streaming_source,
        tile_shape=(batch, channels, *tile_hw),
        registry=_parity_registry() if second[1] == 2 else None,
        copy_to_gpu=True, statistics_on_cpu=False,
    )
    streamed_layers = list(streaming.stream_module)
    assert all(
        isinstance(layer, StreamingNeighborhoodAttention2D) for layer in streamed_layers
    )
    assert streamed_layers[0].attention is not streamed_layers[1].attention
    assert streamed_layers[0].seen_indices is not streamed_layers[1].seen_indices

    cache = streaming.get_tile_cache()
    assert cache["plan"]
    record = next(item for item in streaming.analytical_plan.geometry.calls if item.target == "1")
    assert record.output.lost == expected_lost

    full_optimizer = torch.optim.SGD(full_module.parameters(), lr=0.025)
    streaming_optimizer = torch.optim.SGD(
        streaming.stream_module.parameters(), lr=0.025
    )

    def run_cycle(cycle):
        full_optimizer.zero_grad(set_to_none=True)
        streaming_optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(8000 + cycle)
        full_input = torch.randn(
            batch, channels, *image_shape, dtype=torch.float32, requires_grad=True
        )
        streaming_input = full_input.detach().clone().requires_grad_(True)
        upstream = torch.randn_like(full_input)

        if cycle == 0 and os.environ.get("LIGHTSTREAM_NATTEN_TRACE") == "1":
            _trace_attention_tile_divergence(
                base, full_input, upstream, query_shape,
                streaming_tile_shape=(batch, channels, *tile_hw),
                registry=_parity_registry() if second[1] == 2 else None,
            )

        full_output = full_module(full_input)
        streaming_output = streaming(streaming_input)
        _assert_spatial_regions_match(
            streaming_output,
            full_output,
            query_shape,
            accumulated_radius,
            f"cycle {cycle} StreamingCNN output",
        )

        full_output.backward(upstream)
        streaming.backward(streaming_input, upstream)
        _assert_spatial_regions_match(
            streaming_input.grad,
            full_input.grad,
            query_shape,
            accumulated_radius,
            f"cycle {cycle} StreamingCNN input gradient",
        )
        _assert_named_parameter_state_matches(
            streaming.stream_module, full_module, attribute="grad"
        )

        # backward() must reset both independent de-duplication trackers.  The
        # next cycle then exercises the same StreamingCNN object from scratch.
        for layer in streamed_layers:
            assert layer.input_loc is None
            assert (layer.seen_indices.y, layer.seen_indices.height) == (0, 0)
            assert (layer.seen_indices.x, layer.seen_indices.width) == (0, 0)
            assert layer.seen_indices.sides is None

    run_cycle(0)
    full_optimizer.step()
    streaming_optimizer.step()
    _assert_named_parameter_state_matches(streaming.stream_module, full_module)
    run_cycle(1)


@pytest.mark.cuda
@pytest.mark.natten
@pytest.mark.parametrize(
    ("active_queries", "region"),
    [
        pytest.param(((0, 9),), "true edge", id="one-query-true-edge"),
        pytest.param(((0, 0),), "corner", id="one-query-corner"),
        pytest.param(((6, 3),), "horizontal seam", id="one-query-horizontal-seam"),
        pytest.param(((3, 7),), "vertical seam", id="one-query-vertical-seam"),
        pytest.param(((6, 7),), "seam intersection", id="one-query-seam-intersection"),
        pytest.param(
            ((16, 18),), "final shifted tile", id="one-query-final-shifted-tile"
        ),
        pytest.param(
            ((6, 7), (7, 7)),
            "adjacent tile rows",
            id="queries-in-adjacent-tile-rows",
        ),
        pytest.param(
            ((6, 7), (6, 8)),
            "adjacent tile columns",
            id="queries-in-adjacent-tile-columns",
        ),
    ],
)
def test_shifted_final_tiles_sparse_query_gradients_match_full_frame(
    natten_backend, active_queries, region
):
    """Sparse query gradients must be owned once, including shifted overlaps."""
    torch.manual_seed(2468)
    batch, channels = 1, 8
    image_shape = (17, 19)
    query_shape = (6, 7)
    kernel_size = 3
    radius = (kernel_size - 1) // 2
    tile_shape = (query_shape[0] + 2 * radius, query_shape[1] + 2 * radius)

    # Both axes require a shifted final tile.  Its start precedes the next
    # regular-grid start, so its valid queries overlap those of its predecessor.
    assert image_shape[0] % query_shape[0] != 0
    assert image_shape[1] % query_shape[1] != 0
    final_start = (image_shape[0] - tile_shape[0], image_shape[1] - tile_shape[1])
    previous_start = (query_shape[0], query_shape[1])
    assert final_start[0] < previous_start[0] + query_shape[0]
    assert final_start[1] < previous_start[1] + query_shape[1]

    base = NeighborhoodAttention2D(
        attention=_make_natten(
            natten_backend,
            channels=channels,
            heads=2,
            kernel_size=kernel_size,
            dilation=1,
        )
    )
    full_module = copy.deepcopy(base)
    streaming = StreamingCNN(
        copy.deepcopy(base),
        tile_shape=(batch, channels, *tile_shape),
        copy_to_gpu=True, statistics_on_cpu=False,
    )
    full_input = torch.randn(
        batch, channels, *image_shape, dtype=torch.float32, requires_grad=True
    )
    streaming_input = full_input.detach().clone().requires_grad_(True)
    upstream = torch.zeros_like(full_input)
    channel_weights = torch.linspace(-1.0, 1.0, channels)
    for query_index, (y, x) in enumerate(active_queries, start=1):
        upstream[0, :, y, x] = query_index * channel_weights
    assert torch.count_nonzero(upstream) == len(active_queries) * channels

    full_output = full_module(full_input)
    streaming(streaming_input)
    full_output.backward(upstream)
    streaming.backward(streaming_input, upstream)

    _assert_close_with_diagnostics(
        streaming_input.grad,
        full_input.grad,
        rtol=2e-4,
        atol=2e-5,
        quantity=f"input gradient differs for sparse queries at {region}",
    )
    full_parameters = dict(full_module.named_parameters())
    streaming_parameters = dict(streaming.stream_module.named_parameters())
    assert full_parameters.keys() == streaming_parameters.keys()
    relative_bias_name = f"attention.{_REL_POS_BIAS_PARAMETER}"
    assert relative_bias_name in full_parameters
    assert full_parameters[relative_bias_name].grad is not None
    assert streaming_parameters[relative_bias_name].grad is not None
    for name, full_parameter in full_parameters.items():
        streamed_gradient = streaming_parameters[name].grad
        assert full_parameter.grad is not None, (
            f"full-frame gradient missing for {name!r}"
        )
        assert streamed_gradient is not None, f"streamed gradient missing for {name!r}"
        _assert_close_with_diagnostics(
            streamed_gradient,
            full_parameter.grad,
            rtol=2e-4,
            atol=2e-5,
            quantity=f"attention parameter gradient {name!r} differs at {region}",
        )


@pytest.mark.cuda
def test_channel_layer_norm_affine_gradients_keep_attention_halo_contributions():
    """LayerNorm affine gradients include halo dependencies of owned queries."""
    torch.manual_seed(8642)
    batch, channels = 1, 4
    image_shape = (17, 19)
    query_shape = (6, 7)
    radius = 1
    tile_shape = tuple(query + 2 * radius for query in query_shape)

    assert all(image % query for image, query in zip(image_shape, query_shape))
    final_start = tuple(image - tile for image, tile in zip(image_shape, tile_shape))
    previous_start = query_shape
    assert all(
        final < previous + query
        for final, previous, query in zip(final_start, previous_start, query_shape)
    )
    base = nn.Sequential(
        ChannelLayerNorm(channels),
        NeighborhoodAttention2D(
            attention=_LocalNHWCBackend(channels=channels, kernel_size=3)
        ),
    )
    full_module = copy.deepcopy(base)
    streaming = StreamingCNN(
        copy.deepcopy(base),
        tile_shape=(batch, channels, *tile_shape),
        copy_to_gpu=False, statistics_on_cpu=False,
    )
    full_input = torch.randn(batch, channels, *image_shape, requires_grad=True)
    streaming_input = full_input.detach().clone().requires_grad_(True)
    upstream = torch.randn_like(full_input)

    full_module(full_input).backward(upstream)
    streaming(streaming_input)
    streaming.backward(streaming_input, upstream)

    streaming_norm = streaming.stream_module[0]
    for name in ("weight", "bias"):
        torch.testing.assert_close(
            getattr(streaming_norm.norm, name).grad,
            getattr(full_module[0].norm, name).grad,
            rtol=2e-4,
            atol=2e-5,
            msg=f"LayerNorm {name} gradient lost an attention halo contribution",
        )


@pytest.mark.cuda
@pytest.mark.natten
def test_nat_small_default_rates_have_no_drop_path(natten_backend):
    """The upstream NAT architecture defaults to deterministic stochastic rates."""
    from lightstream.models.nat.nat import NAT
    model = NAT(depths=[1, 1, 1, 1], num_heads=[3, 6, 12, 24], embed_dim=96,
                mlp_ratio=2, kernel_size=7, num_classes=1000, drop_rate=0.0,
                attn_drop_rate=0.0, drop_path_rate=0.0)
    assert not any(module.__class__.__name__ == "DropPath" for module in model.modules())
    assert all(module.p == 0 for module in model.modules() if isinstance(module, nn.Dropout))


@pytest.mark.cuda
@pytest.mark.natten
def test_first_nat_stage_shifted_tiles_preserve_downsampler_phase(natten_backend):
    """The first complete stage stays exact at the shifted stride-2 boundary.

    This uses the physical tile and image sizes from the four-stage integration
    test.  Keeping the tokenizer in the prefix is important: the downsampler's
    stride is cumulative with the tokenization stride, rather than relative to
    the stage input.
    """

    torch.manual_seed(45001)
    model = NCHWNAT(
        embed_dim=8,
        mlp_ratio=2,
        depths=[1, 1, 1, 1],
        num_heads=[1, 2, 4, 8],
        attention_backend="natten",
        drop_path_rate=0.0,
        kernel_size=3,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        layer_scale=None,
    ).float()
    prefix = nn.Sequential(
        copy.deepcopy(model.patch_embed), copy.deepcopy(model.levels[0])
    )
    full_prefix = copy.deepcopy(prefix)
    tile_shape = (1, 3, 257, 261)
    image_shape = (339, 351)
    streaming = StreamingCNN(prefix, tile_shape=tile_shape, copy_to_gpu=True, statistics_on_cpu=False)

    value = torch.randn(1, 3, *image_shape)
    expected = full_prefix(value)
    actual = streaming(value)
    starts = [(y, x) for y, x, _ in streaming._forward_state.tiles]
    rows = sorted({y for y, _ in starts})
    columns = sorted({x for _, x in starts})
    valid_heights, valid_widths = streaming._compute_valid_output_sizes()
    step_y, step_x = streaming._compute_valid_input_step(valid_heights, valid_widths)

    assert len(rows) >= 2 and len(columns) >= 2
    assert rows[-1] != (len(rows) - 1) * step_y
    assert columns[-1] != (len(columns) - 1) * step_x
    # Tokenizer stride 4 followed by the stage downsampler stride 2.
    assert streaming.geometry.output_stride.tolist() == [1, 8, 8]
    assert all(y % 8 == 0 and x % 8 == 0 for y, x in starts)
    _assert_close_with_diagnostics(
        actual,
        expected,
        rtol=_SAME_LAYOUT_RTOL,
        atol=_SAME_LAYOUT_ATOL,
        quantity="first NAT stage shifted-tile downsampler output",
        streaming=streaming,
        coordinate_space="output",
    )


@pytest.mark.cuda
@pytest.mark.parametrize("tile,height,width", [(8, 9, 13), (8, 17, 19), (12, 25, 29)])
def test_channel_norm_attention_halo_fp64_gradients(tile, height, width):
    """Compare all named gradients when owned queries need neighboring keys."""
    torch.manual_seed(8642)
    full = nn.Sequential(ChannelLayerNorm(4), NeighborhoodAttention2D(
        attention=_LocalNHWCBackend(channels=4, kernel_size=3))).double().cuda().eval()
    streamed_model = copy.deepcopy(full)
    engine = StreamingCNN(streamed_model, tile_shape=(1, 4, tile, tile), saliency=True,
                          copy_to_gpu=False, normalize_on_gpu=False, statistics_on_cpu=False)
    image = torch.randn(1, 4, height, width, device="cuda", dtype=torch.float64, requires_grad=True)
    tiled = image.detach().clone().requires_grad_()
    expected = full(image)
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    actual = engine(tiled)
    assert len(engine._forward_state.tiles) > 1
    engine.backward(tiled, upstream)
    torch.testing.assert_close(actual, expected.detach(), rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(tiled.grad, image.grad, rtol=1e-9, atol=1e-11)
    expected_params = dict(full.named_parameters())
    actual_params = dict(engine.stream_module.named_parameters())
    assert expected_params.keys() == actual_params.keys()
    for name in expected_params:
        assert expected_params[name].grad is not None and actual_params[name].grad is not None
        torch.testing.assert_close(actual_params[name].grad, expected_params[name].grad,
                                   rtol=1e-9, atol=1e-11, msg=name)
