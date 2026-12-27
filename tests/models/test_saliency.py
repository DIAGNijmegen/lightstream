"""Owner-only TestNet saliency diagnostics on shifted CUDA tiles."""

import pytest
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
from lightstream.core.defaults import production_registry
from lightstream.models.testnet.testnet import testnet as build_testnet


class _FixtureTanh(nn.Tanh):
    """Retain the native tanh forward and identify its stateless configuration."""

    def cache_fingerprint(self):
        return {"version": 1}


def _diagnostic_model(device, dtype):
    """Describe only the gated branch in this fixture's private registry."""
    with torch.device(device):
        model = build_testnet().to(device=device, dtype=dtype)
    gate = model[-1].att_net.tanh_branch
    assert type(gate[1]) is nn.Tanh
    gate[1] = _FixtureTanh()
    registry = production_registry()
    registry.register_module(_FixtureTanh, geometry=PointwiseGeometry(), leaf=True)
    assert production_registry().resolve_module(_FixtureTanh) is None
    return model, registry


@pytest.mark.cuda
@pytest.mark.cuda_integration
def test_testnet_raw_saliency_candidate_characterizes_later_stage_regressions(tmp_path):
    """Characterize the TestNet result before extending this to ResNet and SSHR."""
    if not torch.cuda.is_available():
        pytest.fail("The full TestNet saliency diagnostic requires CUDA")
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.float64
    rtol, atol = 1e-7, 1e-9

    # These are deliberately the dimensions used by compare_grad_testnet.py,
    # rather than a reduced unit-test proxy: shifted final tiles are part of
    # the diagnostic result being locked down here.
    tile_size = 960
    input_size = 3520
    image = torch.rand((1, 3, input_size, input_size), device=device, dtype=dtype)
    model, registry = _diagnostic_model(device, dtype)
    scnn = prepare_streaming(
        model,
        registry=registry,
        tile_size=tile_size,
        verbose=False,
        mean=[0, 0, 0],
        std=[1, 1, 1],
        normalize_on_gpu=False,
        statistics_on_cpu=False,
        saliency=True,
        diagnose_saliency_assembly=True,
        tile_cache_path=tmp_path / "testnet_saliency_tile_cache",
    ).to(device=device, dtype=dtype)
    scnn.device = device
    scnn.dtype = dtype
    scnn.mean = scnn.mean.to(device=device, dtype=dtype)
    scnn.std = scnn.std.to(device=device, dtype=dtype)
    for module in scnn.stream_module.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False

    streamed_output = scnn(image)
    if not isinstance(streamed_output, torch.Tensor):
        assert len(streamed_output) == 1
        streamed_output = streamed_output[0]
    streamed_output = streamed_output.detach().requires_grad_()
    target = torch.tensor(50.0, device=device, dtype=dtype)
    loss = nn.MSELoss()(torch.sigmoid(streamed_output.mean()), target)
    (output_gradient,) = torch.autograd.grad(loss, streamed_output)
    scnn.backward(image, output_gradient.detach())

    candidates = scnn.saliency_diagnostic_maps
    scnn.disable()
    reference_input = image.detach().clone().requires_grad_(True)
    reference_output = scnn.stream_module(reference_input)
    torch.autograd.backward(reference_output, output_gradient.detach())
    reference = reference_input.grad.detach().cpu()

    raw = candidates["raw"].to(dtype=dtype)
    cropped = candidates["grad_lost"].to(dtype=dtype)
    owned = candidates["ownership"].to(dtype=dtype)
    reference_support = reference.ne(0)

    raw_support = raw.ne(0)
    assert not (reference_support & ~raw_support).any()
    assert not (raw_support & ~reference_support).any()
    torch.testing.assert_close(raw, reference, rtol=rtol, atol=atol)

    # Cropping itself changes values beyond the float64 parity tolerance.
    cropped_error = (cropped - reference).abs()
    cropped_tolerance = atol + rtol * reference.abs()
    assert (cropped_error > cropped_tolerance).any()

    # Ownership selection is a separate, later diagnostic: it removes support
    # that was still present after the side-aware grad_lost crop. Avoid locking
    # down its current count, which can vary with supported PyTorch versions.
    cropped_support = cropped.ne(0)
    owned_support = owned.ne(0)
    additional_missing_support = reference_support & cropped_support & ~owned_support
    assert additional_missing_support.any()

