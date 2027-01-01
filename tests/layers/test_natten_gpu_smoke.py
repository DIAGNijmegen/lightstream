"""Bounded real-backend parity through the direct engine API on CUDA."""

import copy
import os

import pytest
import torch
from torch import nn


@pytest.fixture
def _smoke_natten_gemm_route():
    """Optionally select and restore the process-wide route for this smoke."""
    route = os.environ.get("LIGHTSTREAM_NATTEN_GEMM_ROUTE")
    if route is None:
        yield
        return
    if route not in {"on", "off"}:
        pytest.fail("LIGHTSTREAM_NATTEN_GEMM_ROUTE must be on or off")
    if not torch.cuda.is_available():
        pytest.fail("Real attention requires CUDA before backend import")
    try:
        import natten
    except ImportError:
        if os.environ.get("LIGHTSTREAM_REQUIRE_NATTEN") == "1":
            pytest.fail("the production NAT job requires the real NATTEN backend")
        pytest.skip("optional NATTEN installation required")
    from tests.layers.test_streamingneighborhoodattention import _temporarily_set_natten_gemm

    previous = natten.is_gemm_na_enabled()
    enabled = route == "on"
    with _temporarily_set_natten_gemm(natten, enabled):
        print(f"NATTEN_GEMM_DIAGNOSTIC: enabled={enabled}, previous={previous}")
        yield


@pytest.mark.cuda
@pytest.mark.natten
@pytest.mark.cuda_integration
def test_direct_engine_real_natten_cuda_forward_backward(tmp_path, monkeypatch, _smoke_natten_gemm_route):
    required = os.environ.get("LIGHTSTREAM_REQUIRE_NATTEN") == "1"
    if required:
        import natten
    else:
        natten = pytest.importorskip("natten")

    from lightstream import prepare_streaming
    from lightstream.core.layers import NeighborhoodAttention2D
    from tests.layers.test_streamingneighborhoodattention import (
        SUPPORTED_NATTEN_VERSION,
        _assert_named_parameter_state_matches,
        _assert_spatial_regions_match,
        _make_natten,
    )

    # Full-image and tile-wise backward use different TF32 operation shapes.
    # Check FP32 parity without TF32 rounding; monkeypatch restores both flags.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    assert natten.__version__ == SUPPORTED_NATTEN_VERSION
    torch.manual_seed(101)
    reference = nn.Sequential(
        nn.Conv2d(3, 8, 1),
        NeighborhoodAttention2D(
            attention=_make_natten(natten, channels=8, heads=2, kernel_size=3, dilation=1)
        ),
    ).cuda().eval()
    source = copy.deepcopy(reference)
    options = dict(tile_size=11, tile_cache_path=tmp_path / "natten_geometry",
                   statistics_on_cpu=False,
                   normalize_on_gpu=False, copy_to_gpu=True, verbose=False)
    engine = prepare_streaming(source, **options)
    execute = engine
    backward = engine.backward
    parameters = engine.parameters
    assert engine.device.type == "cuda"
    assert all(parameter.is_cuda for parameter in parameters())
    assert engine.dtype == torch.float32

    # Assert at the real NATTEN boundary, rather than only testing GPU visibility.
    cuda_calls = []

    def record_cuda_call(module, args):
        assert args[0].is_cuda and args[0].dtype == torch.float32
        cuda_calls.append(True)

    handle = source[1].attention.register_forward_pre_hook(record_cuda_call)
    try:
        image = torch.randn(1, 3, 17, 19, device="cuda", requires_grad=True)
        streamed_image = image.detach().clone().requires_grad_(True)
        full_output = reference(image)
        tiled_output = execute(streamed_image)
        assert tiled_output.is_cuda
        _assert_spatial_regions_match(
            tiled_output, full_output, (9, 9), 1, "CUDA forward"
        )

        upstream = torch.randn_like(full_output)
        diagnostic = os.environ.get("LIGHTSTREAM_NATTEN_GRAD_DIAGNOSTIC") == "1"
        full_output.backward(upstream, retain_graph=diagnostic)
        # Record the output queries owned by each replay and its accumulated
        # input-gradient increment. This fixture has one contiguous spatial head.
        contributions = []
        if diagnostic:
            run_tile = engine._run_backward_tile

            def record_tile(context, y, x, sides):
                before = (torch.zeros_like(streamed_image) if streamed_image.grad is None
                          else streamed_image.grad.detach().clone())
                build_pair = context.heads._build_head_backward_pair
                query_boxes = []

                def record_pair(*args, **kwargs):
                    output, gradient = build_pair(*args, **kwargs)
                    # The paired gradient must be a view into the original
                    # upstream tensor; otherwise its location cannot be inferred.
                    assert gradient.untyped_storage().data_ptr() == upstream.untyped_storage().data_ptr()
                    assert gradient.stride() == upstream.stride()
                    offset = gradient.storage_offset() - upstream.storage_offset()
                    query_y, query_x = divmod(offset, upstream.stride(-2))
                    assert 0 <= query_y < upstream.shape[-2]
                    assert 0 <= query_x < upstream.shape[-1]
                    query_boxes.append((query_y, query_x, *gradient.shape[-2:]))
                    return output, gradient

                context.heads._build_head_backward_pair = record_pair
                try:
                    run_tile(context, y, x, sides)
                finally:
                    context.heads._build_head_backward_pair = build_pair
                after = (torch.zeros_like(streamed_image) if streamed_image.grad is None
                         else streamed_image.grad.detach())
                assert len(query_boxes) == 1
                contributions.append(((y, x), query_boxes[0], (after - before).clone()))

            engine._run_backward_tile = record_tile
        backward(streamed_image, upstream)
        if contributions:
            difference = (streamed_image.grad - image.grad).abs()
            flat_index = difference.flatten().argmax().item()
            location = tuple(int(index) for index in torch.unravel_index(
                torch.tensor(flat_index), difference.shape
            ))
            print(f"NATTEN gradient diagnostic: max difference at {location}: "
                  f"streamed={streamed_image.grad[location].item():.9g}, "
                  f"reference={image.grad[location].item():.9g}, "
                  f"abs={difference[location].item():.9g}")
            coverage = torch.zeros_like(upstream, dtype=torch.int32)
            for origin, (query_y, query_x, height, width), contribution in contributions:
                selection = (..., slice(query_y, query_y + height),
                             slice(query_x, query_x + width))
                coverage[selection] += 1
                masked_upstream = torch.zeros_like(upstream)
                masked_upstream[selection] = upstream[selection]
                reference_contribution, = torch.autograd.grad(
                    full_output, image, masked_upstream, retain_graph=True
                )
                tile_difference = (contribution - reference_contribution).abs()
                tile_flat_index = tile_difference.flatten().argmax().item()
                tile_location = tuple(int(index) for index in torch.unravel_index(
                    torch.tensor(tile_flat_index), tile_difference.shape
                ))
                print(f"  tile {origin}, queries {(query_y, query_x, height, width)}: "
                      f"max difference at {tile_location}: "
                      f"streamed={contribution[tile_location].item():.9g}, "
                      f"reference={reference_contribution[tile_location].item():.9g}, "
                      f"abs={tile_difference[tile_location].item():.9g}; "
                      f"at global max: streamed={contribution[location].item():.9g}, "
                      f"reference={reference_contribution[location].item():.9g}")
            assert torch.all(coverage == 1), "replay queries must cover the output exactly once"
        _assert_spatial_regions_match(
            streamed_image.grad, image.grad, (9, 9), 1, "CUDA input gradient"
        )
        _assert_named_parameter_state_matches(
            engine.stream_module, reference, attribute="grad"
        )
        assert cuda_calls, "the streaming path never executed the real CUDA backend"
        assert source[1].attention.rpb.grad is not None

        torch.optim.SGD(reference.parameters(), lr=0.025).step()
        torch.optim.SGD(parameters(), lr=0.025).step()
        _assert_named_parameter_state_matches(engine.stream_module, reference)
        torch.cuda.synchronize()
    finally:
        handle.remove()

