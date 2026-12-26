"""Check the independent CPU oracle and its failure diagnostics."""

import copy

import pytest
import torch
from torch import nn

from tests.helpers.equivalence import Result, _copy_models, assert_equivalent, run_pair


class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(3, 3, 3, padding=1).double()
        self.second = nn.Conv2d(3, 3, 3, padding=1).double()

    def forward(self, image):
        return self.second(torch.relu(self.first(image))) + image


def test_shifted_residual_matches_native():
    torch.manual_seed(42)
    model = ResidualCNN().eval()
    image = torch.randn(1, 3, 13, 17, dtype=torch.float64)
    upstream = torch.randn_like(image)
    tile_shape = (1, 3, 8, 8)
    reference, actual = run_pair(model, image, upstream, tile_shape=tile_shape, seed=43)
    assert reference.input_gradient is not None and torch.count_nonzero(reference.input_gradient)
    assert actual.input_gradient is not None and torch.count_nonzero(actual.input_gradient)
    assert all(gradient is not None and torch.count_nonzero(gradient) for gradient in reference.parameter_gradients.values())
    assert all(gradient is not None and torch.count_nonzero(gradient) for gradient in actual.parameter_gradients.values())
    # Double precision CPU reductions change summation order across tiles.
    assert_equivalent(reference, actual, rtol=1e-9, atol=1e-11, tile_shape=tile_shape)
    actual.parameter_gradients["first.weight"][0, 0, 0, 0] += 0.1
    with pytest.raises(AssertionError, match=r"parameter_gradients.first.weight.*\(0, 0, 0, 0\).*tile_shape"):
        assert_equivalent(reference, actual, rtol=1e-9, atol=1e-11, tile_shape=tile_shape)


@pytest.mark.cpu_safe
def test_diagnostics_detect_perturbation_and_preflight():
    tensor = torch.ones(1, 2, dtype=torch.float64)
    reference = Result((tensor.clone(),), tensor.clone(), {"conv.weight": tensor.clone()})
    actual = copy.deepcopy(reference)
    actual.parameter_gradients["conv.weight"][0, 1] += 0.1
    with pytest.raises(AssertionError, match=r"parameter_gradients.conv.weight.*\(0, 1\).*max abs=0.1.*tile_shape"):
        assert_equivalent(reference, actual, rtol=1e-9, atol=1e-11, tile_shape=(1, 3, 8, 8))
    actual = Result((tensor + 1,), tensor, {"conv.weight": None})
    with pytest.raises(AssertionError, match=r"parameter_gradients.conv.weight: structure differs"):
        assert_equivalent(reference, actual, rtol=1e-9, atol=1e-11, tile_shape=(1, 3, 8, 8))


@pytest.mark.parametrize(
    ("actual", "message"),
    [
        (Result([torch.ones(1)], torch.ones(1), {}), "output: structure differs"),
        (Result((torch.ones(2),), torch.ones(1), {}), "output\\[0\\]: shape differs"),
        (Result((torch.ones(1, dtype=torch.float64),), torch.ones(1), {}), "output\\[0\\]: dtype differs"),
        (Result((torch.ones(1),), None, {}), "input_gradient: structure differs"),
    ],
)
@pytest.mark.cpu_safe
def test_preflight_reports_structure_shape_dtype_and_missing(actual, message):
    reference = Result((torch.ones(1),), torch.ones(1), {})
    with pytest.raises(AssertionError, match=message):
        assert_equivalent(reference, actual, rtol=1e-9, atol=1e-11, tile_shape=(1, 3, 8, 8))


def test_model_copies_preserve_parameter_ties():
    model = ResidualCNN().eval()
    model.second.weight = model.first.weight
    first, second = _copy_models(model, training=False)
    assert first.first.weight is first.second.weight
    assert second.first.weight is second.second.weight
    assert first.first.weight is not second.first.weight
    assert first.first.weight is not model.first.weight


@pytest.mark.cpu_safe
def test_relative_tolerance_is_scaled_by_reference():
    reference = Result(torch.tensor([1.0]), None, {})
    actual = Result(torch.tensor([1.11]), None, {})
    with pytest.raises(AssertionError, match="output: mismatch"):
        assert_equivalent(reference, actual, rtol=0.1, atol=0, tile_shape=(1, 1, 1, 1))


def test_root_convolution_gradients():
    torch.manual_seed(12)
    model = nn.Conv2d(3, 3, 3, padding=1).double()
    image = torch.randn(1, 3, 13, 17, dtype=torch.float64)
    tile_shape = (1, 3, 8, 8)
    reference, actual = run_pair(model, image, torch.randn_like(image), tile_shape=tile_shape)
    assert all(gradient is not None for gradient in actual.parameter_gradients.values())
    assert_equivalent(reference, actual, rtol=1e-9, atol=1e-11, tile_shape=tile_shape)
