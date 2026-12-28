"""Bounded real-backend parity through the direct engine API on CUDA."""

import copy
import os

import pytest
import torch
from torch import nn


@pytest.mark.cuda
@pytest.mark.natten
@pytest.mark.cuda_integration
def test_direct_engine_real_natten_cuda_forward_backward(tmp_path):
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
                   add_keep_modules=[NeighborhoodAttention2D], statistics_on_cpu=False,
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
        full_output.backward(upstream)
        # Opt in to observing each replay's contribution to the input gradient.
        # The reference gradient is for all queries, not a per-tile oracle.
        contributions = []
        if os.environ.get("LIGHTSTREAM_NATTEN_GRAD_DIAGNOSTIC") == "1":
            run_tile = engine._run_backward_tile

            def record_tile(context, y, x, sides):
                before = (torch.zeros_like(streamed_image) if streamed_image.grad is None
                          else streamed_image.grad.detach().clone())
                run_tile(context, y, x, sides)
                after = (torch.zeros_like(streamed_image) if streamed_image.grad is None
                         else streamed_image.grad.detach())
                contributions.append(((y, x), (after - before).clone()))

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
            for origin, contribution in contributions:
                print(f"  tile {origin}: contribution at max={contribution[location].item():.9g}, "
                      f"tile max abs={contribution.abs().max().item():.9g}")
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

