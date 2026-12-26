"""Check the independent CPU oracle and its failure diagnostics."""

import copy

import pytest
import torch
from torch import nn

from tests.helpers.equivalence import Result, assert_equivalent, run_pair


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
    # Double precision CPU reductions change summation order across tiles.
    assert_equivalent(reference, actual, rtol=1e-9, atol=1e-11, tile_shape=tile_shape)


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
def test_preflight_reports_structure_shape_dtype_and_missing(actual, message):
    reference = Result((torch.ones(1),), torch.ones(1), {})
    with pytest.raises(AssertionError, match=message):
        assert_equivalent(reference, actual, rtol=1e-9, atol=1e-11, tile_shape=(1, 3, 8, 8))


def test_model_copies_preserve_parameter_ties():
    model = ResidualCNN()
    model.second.weight = model.first.weight
    first, second = copy.deepcopy(model), copy.deepcopy(model)
    assert first.first.weight is first.second.weight
    assert second.first.weight is second.second.weight
    assert first.first.weight is not second.first.weight
    assert first.first.weight is not model.first.weight
