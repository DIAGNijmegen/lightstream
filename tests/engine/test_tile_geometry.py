"""Preserve non-RGB, non-square strided convolution phase checks."""

from copy import deepcopy
import math

import pytest
import torch
from torch import nn

from lightstream.core.analytical_geometry.binding import bind_calls
from lightstream.core.analytical_geometry.cache import decode_analytical_cache, encode_analytical_cache
from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import production_registry
from lightstream.core.engine.streaming_engine import StreamingEngine
from lightstream.core.engine.preparation import configure_analytical


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def require_cuda():
    """Require CUDA before building the native and installed copies."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for strided convolution placement")


def _install(reference, channels, tile_hw):
    """Use the analytical installer directly for the historical non-RGB shapes.

    The high-level factory takes one integer for a square RGB tile. Here the
    original 8 by 9 control needs independent dimensions and two channels.
    """
    model = deepcopy(reference)
    trace = trace_calls(model, production_registry())
    calls = bind_calls(trace)
    cache = encode_analytical_cache(trace, calls, tile_hw, channels)
    bound = decode_analytical_cache(cache, trace, calls, tile_hw, channels)
    engine = StreamingEngine.__new__(StreamingEngine)
    engine._initialize_runtime(
        model, (1, channels, *tile_hw), deterministic=True, copy_to_gpu=False,
    )
    object.__setattr__(engine, "_analytical_reference", model)
    configure_analytical(engine, trace, bound, cache)
    engine._bind_lifecycle()
    return engine


@pytest.mark.parametrize(
    ("tile_hw", "image_hw"),
    [
        ((8, 8), (17, 17)),  # even setup tile, odd full image
        ((9, 9), (17, 17)),  # odd setup tile, odd full image
        ((8, 9), (17, 19)),  # independent height/width phases
    ],
)
def test_strided_conv_full_output_shape_and_tile_placement_preserve_phase(tile_hw, image_hw):
    torch.manual_seed(91)
    reference = nn.Conv2d(2, 3, kernel_size=3, stride=2, padding=1).double().cuda().eval()
    streaming = _install(reference, 2, tile_hw)
    image = torch.randn(1, 2, *image_hw, dtype=torch.float64, device="cuda")

    expected = reference(image)
    actual = streaming(image)

    assert actual.shape == expected.shape == (1, 3, math.ceil(image_hw[0] / 2), math.ceil(image_hw[1] / 2))
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)
    # Verify live assembly and placement over multiple tiles.
    assert len(streaming._forward_state.tiles) > 1


def test_multiple_strided_convs_propagate_full_output_size_layer_by_layer():
    torch.manual_seed(92)
    reference = nn.Sequential(
        nn.Conv2d(1, 2, kernel_size=3, stride=2, padding=1),
        nn.Conv2d(2, 2, kernel_size=3, stride=2, padding=1),
    ).double().cuda().eval()
    streaming = _install(reference, 1, (16, 16))
    image = torch.randn(1, 1, 33, 35, dtype=torch.float64, device="cuda")

    expected = reference(image)
    actual = streaming(image)

    assert actual.shape == expected.shape == (1, 2, 9, 9)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)
