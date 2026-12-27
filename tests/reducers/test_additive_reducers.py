"""Reducer public contracts and tiled sufficient-statistic replay."""
from types import SimpleNamespace
import copy

import pytest
import torch

from lightstream.core.reducers import (AdditiveReducer, MeanReducer, GeMReducer,
                                       SoftmaxAttentionReducer, MSEReducer,
                                       AttentionKLDivergenceReducer)
from lightstream.core.reducers.adapter import ReducerAdapter
from tests.reducers._streaming import stream_head


pytestmark = pytest.mark.cuda


class WeightedMean(AdditiveReducer):
    def compute_tile_statistics(self, values, weights, *, valid_mask=None):
        if valid_mask is not None:
            weights = weights * valid_mask
        return (values * weights).sum((-2, -1), keepdim=True), weights.sum((-2, -1), keepdim=True)

    def compute_image_result(self, value_sum, weight_sum):
        return value_sum / weight_sum.clamp_min(1)


def test_custom_two_input_reducer_and_per_sample_masks():
    values = torch.arange(24., dtype=torch.float64).reshape(2, 1, 3, 4)
    weights = torch.ones_like(values)
    mask = torch.tensor([[[[1, 1, 0, 0]] * 3], [[[0, 0, 1, 1]] * 3]], dtype=torch.bool)
    reducer = WeightedMean()
    adapter = ReducerAdapter(reducer)
    adapter.start_stream(3, 4, 2, 1, values.device, values.dtype)
    sides = SimpleNamespace(top=True, bottom=True, left=True, right=True)
    for left, right in ((0, 2), (2, 4)):
        adapter.accumulate_stream_tile((values[..., left:right], weights[..., left:right]), 0, left,
                                       sides, (0, 3, left, right), mask[..., left:right])
    torch.testing.assert_close(adapter.finish_stream(), reducer(values, weights, mask=mask))


def test_learnable_gem_parameter_identity_and_replay():
    reducer = GeMReducer(learnable_r=True).double()
    parameter = reducer.r
    optimizer = torch.optim.SGD(reducer.parameters(), lr=0.1)
    adapter = ReducerAdapter(reducer)
    assert adapter.reducer.r is parameter
    assert optimizer.param_groups[0]["params"][0] is parameter
    x = torch.rand(2, 3, 4, 5, dtype=torch.float64).add_(0.1).requires_grad_()
    expected = reducer(x)
    expected.sum().backward()
    expected_input, expected_parameter = x.grad.clone(), parameter.grad.clone()
    parameter.grad = None
    adapter.start_stream(4, 5, 2, 3, x.device, x.dtype)
    sides = SimpleNamespace(top=True, bottom=True, left=True, right=True)
    adapter.accumulate_stream_tile(x.detach(), 0, 0, sides, (0, 4, 0, 5))
    torch.testing.assert_close(adapter.finish_stream(), expected)
    replay = x.detach().requires_grad_()
    output, gradient = adapter.build_backward_pair(replay, torch.ones_like(expected), input_y=0, input_x=0, sides=sides)
    output.backward(gradient)
    torch.testing.assert_close(replay.grad, expected_input)
    torch.testing.assert_close(parameter.grad, expected_parameter)


def test_extreme_softmax_logits_merge_stably():
    reducer = SoftmaxAttentionReducer().double()
    values = torch.tensor([[[[1., 2., 3., 4.]]]], dtype=torch.float64)
    logits = torch.tensor([[[[1000., 999., -1000., -999.]]]], dtype=torch.float64)
    adapter = ReducerAdapter(reducer)
    adapter.start_stream(1, 4, 1, 1, values.device, values.dtype)
    sides = SimpleNamespace(top=True, bottom=True, left=True, right=True)
    for left, right in ((0, 2), (2, 4)):
        adapter.accumulate_stream_tile((values[..., left:right], logits[..., left:right]), 0, left,
                                       sides, (0, 1, left, right))
    torch.testing.assert_close(adapter.finish_stream(), reducer(values, logits))


def test_softmax_mse_empty_sample_has_finite_zero_gradient():
    values = torch.randn(2, 2, 3, 4, requires_grad=True)
    mask = torch.ones(2, 1, 3, 4, dtype=torch.bool)
    mask[0] = False
    result = MSEReducer(use_softmax=True)(values, mask=mask)
    result.sum().backward()
    assert torch.isfinite(result).all() and torch.isfinite(values.grad).all()
    assert torch.count_nonzero(result[0]) == 0
    assert torch.count_nonzero(values.grad[0]) == 0


class IntegerCountReducer(AdditiveReducer):
    def __init__(self):
        super().__init__(accumulator_dtype=torch.float64)
        self.scale = torch.nn.Parameter(torch.tensor(1.7, dtype=torch.float64))

    def cache_fingerprint(self):
        """Version the weighted sum and integer count independently of learned scale."""
        return (
            "integer-count", 1, str(self.accumulator_dtype),
            self.mask_resize, self.mask_resize_mode,
        )

    def compute_tile_statistics(self, values, gates, *, valid_mask=None):
        weighted_values = torch.where(valid_mask, values * gates, 0)
        return weighted_values.sum((-2, -1), keepdim=True), valid_mask.sum((-2, -1), keepdim=True)

    def compute_image_result(self, value_sum, valid_count):
        return self.scale * value_sum / valid_count.clamp_min(1)


class IntegerCountHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.values = torch.nn.Conv2d(3, 2, 1, dtype=torch.float64)
        self.gates = torch.nn.Conv2d(3, 2, 1, dtype=torch.float64)
        self.reducer = IntegerCountReducer()

    def forward(self, image, mask=None):
        return self.reducer(self.values(image), self.gates(image), mask=mask)


def test_custom_integer_count_end_to_end_and_checkpoint_identity():
    torch.manual_seed(29)
    reference = IntegerCountHead()
    model = copy.deepcopy(reference)
    parameter = model.reducer.scale
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    original_keys = set(model.state_dict())
    image = torch.randn(2, 3, 5, 7, dtype=torch.float64)
    mask = torch.zeros(2, 1, 5, 7, dtype=torch.bool)
    mask[0, :, :, :4] = True
    mask[1, :, 1:, 3:] = True
    upstream = torch.randn(2, 2, 1, 1, dtype=torch.float64)
    expected = reference(image, mask=mask)
    expected.backward(upstream)

    streamed = stream_head(model, batch=2)
    assert model.reducer.reducer.scale is parameter
    assert any(item is parameter for group in optimizer.param_groups for item in group["params"])
    assert set(model.state_dict()) == original_keys
    actual = streamed(image, mask=mask)
    torch.testing.assert_close(actual, expected.detach(), rtol=1e-10, atol=1e-12)
    streamed.backward(image, upstream, mask=mask)
    for name, reference_parameter in reference.named_parameters():
        torch.testing.assert_close(dict(model.named_parameters())[name].grad, reference_parameter.grad,
                                   rtol=1e-9, atol=1e-11)


def test_kl_fully_masked_sample_has_finite_zero_gradient():
    student = torch.randn(2, 3, 3, 4, requires_grad=True)
    teacher = torch.randn_like(student, requires_grad=True)
    mask = torch.ones(2, 1, 3, 4, dtype=torch.bool)
    mask[0] = False
    result = AttentionKLDivergenceReducer()(student, teacher, mask=mask)
    result.sum().backward()
    assert torch.isfinite(result).all() and torch.isfinite(student.grad).all()
    assert torch.count_nonzero(result[0]) == 0
    assert torch.count_nonzero(student.grad[0]) == 0
    assert teacher.grad is None
