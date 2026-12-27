from __future__ import annotations
from lightstream.core.reducers import AttentionGeMReducer, FusedAttentionGeMReducer, GeMReducer

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn


from lightstream.core.reducers.adapter import ReducerAdapter
from tests.reducers._streaming import stream_head


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def require_cuda():
    """Reject missing CUDA before allocating an attention oracle or adapter."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for reducer reference and payload gradients")
    with torch.device("cuda"):
        yield




class _IndependentAttentionGeMHead(nn.Module):
    def __init__(self, stopgrad: bool):
        super().__init__()
        self.values = nn.Conv2d(3, 2, 1, dtype=torch.float64)
        self.attention = nn.Conv2d(3, 1, 1, dtype=torch.float64)
        with torch.no_grad():
            self.values.bias.fill_(1.0)
        self.reducer = AttentionGeMReducer(
            r_init=1.8, eps=1e-9, accumulator_dtype=torch.float64,
            uniform_attention_eps=0.2, stopgrad_attention=stopgrad,
        )

    def forward(self, features):
        return self.reducer(self.values(features), self.attention(features))


class AttentionGeMHeadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 5, kernel_size=3, padding=1, bias=False),
            nn.Softplus(),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(5, 2, kernel_size=1, bias=True),
            nn.Softplus(),
        )
        self.att_logits = nn.Conv2d(5, 1, kernel_size=1, bias=True)
        self.reducer = AttentionGeMReducer(r_init=2.0, eps=1e-6)

    def forward(self, x, mask: torch.Tensor | None = None):
        feat = self.backbone(x)
        value = self.value_head(feat)
        logits = self.att_logits(feat)
        reduced = self.reducer(value, logits, mask=mask)
        return reduced, value, logits

@pytest.mark.parametrize("stopgrad", [False, True])
def test_attention_gem_streamed_stopgrad_matches_full_model(stopgrad):
    torch.manual_seed(223)
    features = torch.randn(1, 3, 5, 7, dtype=torch.float64) * 0.05
    upstream = torch.randn(1, 2, 1, 1, dtype=torch.float64)
    reference = _IndependentAttentionGeMHead(stopgrad)
    streamed_model = copy.deepcopy(reference)
    full_features = features.clone().requires_grad_()
    torch.autograd.backward(reference(full_features), upstream)

    streamed = stream_head(streamed_model, batch=1)
    streamed_features = features.clone().requires_grad_()
    torch.testing.assert_close(streamed(streamed_features), reference(features))
    streamed.backward(streamed_features, upstream)
    torch.testing.assert_close(streamed_features.grad, full_features.grad, rtol=1e-9, atol=1e-11)
    for name, parameter in reference.named_parameters():
        actual = dict(streamed_model.named_parameters())[name].grad
        if stopgrad and name.startswith("attention."):
            assert actual is None and parameter.grad is None
        else:
            torch.testing.assert_close(actual, parameter.grad, rtol=1e-9, atol=1e-11)


def _attention_formula(x, logits, *, r, eps, uniform_attention_eps, mask=None):
    x_pow = x.clamp_min(eps).pow(torch.as_tensor(r, dtype=x.dtype, device=x.device))
    if mask is None:
        valid = torch.ones(x.shape[-2:], dtype=torch.bool, device=x.device)
    else:
        valid = mask.to(device=x.device, dtype=torch.bool)
    n_valid = int(valid.sum().item())
    assert n_valid == (x.shape[-2] * x.shape[-1] if mask is None else int(mask.sum().item()))

    logits_flat = logits.reshape(x.shape[0], 1, -1)
    valid_flat = valid.flatten()
    att = torch.zeros_like(logits_flat)
    att[..., valid_flat] = torch.softmax(logits_flat[..., valid_flat], dim=-1)
    mixed = (1.0 - uniform_attention_eps) * att
    mixed[..., valid_flat] = mixed[..., valid_flat] + uniform_attention_eps / n_valid
    return (mixed.reshape_as(logits) * x_pow).sum(dim=(-2, -1), keepdim=True).clamp_min(eps).pow(1.0 / r)


@pytest.mark.parametrize("stopgrad", [False, True])
@pytest.mark.parametrize("uniform_mix", [0.0, 0.25, 1.0])
def test_attention_gem_stopgrad_keeps_values_and_controls_attention(stopgrad, uniform_mix):
    torch.manual_seed(221)
    x = (torch.rand(1, 2, 3, 4, dtype=torch.float64) + 0.2).requires_grad_()
    logits = torch.randn(1, 1, 3, 4, dtype=torch.float64, requires_grad=True)
    reducer = AttentionGeMReducer(r_init=1.7, eps=1e-9, accumulator_dtype=torch.float64,
                                  uniform_attention_eps=uniform_mix, stopgrad_attention=stopgrad)
    output = reducer(x, logits)
    expected = _attention_formula(x.detach(), logits.detach(), r=reducer.current_r,
                                  eps=reducer.eps, uniform_attention_eps=uniform_mix)
    torch.testing.assert_close(output, expected)
    output.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    if stopgrad or uniform_mix == 1.0:
        assert logits.grad is None or torch.count_nonzero(logits.grad) == 0
    else:
        assert logits.grad is not None and logits.grad.abs().sum() > 0

    streaming = ReducerAdapter(reducer)
    assert streaming.reducer.stopgrad_attention is stopgrad
    assert streaming.to_reducer().stopgrad_attention is stopgrad


@pytest.mark.parametrize("stopgrad", [False, True])
@pytest.mark.parametrize("constant", [0.001, 0.125, 0.5])
def test_attention_gem_replay_respects_output_clamp(stopgrad, constant):
    eps = 0.015625
    x = torch.full((1, 1, 2, 3), constant, dtype=torch.float64, requires_grad=True)
    logits = torch.zeros(1, 1, 2, 3, dtype=torch.float64, requires_grad=True)
    reducer = AttentionGeMReducer(r_init=2.0, eps=eps, accumulator_dtype=torch.float64,
                                  stopgrad_attention=stopgrad)
    # With six normalized weights, two valid reduction orders can round to
    # opposite sides of the exact clamp threshold. A single valid location
    # makes the equality case exact in both full-frame and streaming math.
    valid = torch.ones(2, 3, dtype=torch.bool)
    if constant == 0.125:
        valid[0, 1:] = False
        valid[1] = False
    reducer(x, logits, mask=valid).sum().backward()
    streaming = ReducerAdapter(reducer)
    streaming.start_stream(2, 3, 1, 1, x.device, x.dtype)
    sides = SimpleNamespace(top=True, left=True, right=True, bottom=True)
    streaming.accumulate_stream_tile((x.detach(), logits.detach()), 0, 0, sides, (0, 2, 0, 3), valid)
    replay_x = x.detach().clone().requires_grad_()
    replay_logits = logits.detach().clone().requires_grad_()
    replay, gradient = streaming.build_backward_pair(
        (replay_x, replay_logits), torch.ones_like(streaming.finish_stream()),
        input_y=0, input_x=0, sides=sides, valid_mask=valid)
    replay.backward(gradient)
    torch.testing.assert_close(replay_x.grad, x.grad, rtol=1e-9, atol=1e-12)
    if stopgrad:
        assert logits.grad is None and replay_logits.grad is None
    elif logits.grad is not None:
        torch.testing.assert_close(replay_logits.grad, logits.grad, rtol=1e-9, atol=1e-12)


def test_attention_gem_same_tensor_as_values_and_attention_retains_value_gradient():
    x = torch.tensor([[[[0.5, 1.0], [1.5, 2.0]]]], dtype=torch.float64, requires_grad=True)
    reducer = AttentionGeMReducer(r_init=2.0, eps=1e-9, accumulator_dtype=torch.float64,
                                  stopgrad_attention=True)
    reducer(x, x).sum().backward()
    weights = torch.softmax(x.detach().flatten(2), dim=-1).view_as(x)
    mean_power = (weights * x.detach().square()).sum()
    expected = weights * x.detach() / mean_power.sqrt()
    torch.testing.assert_close(x.grad, expected, rtol=1e-10, atol=1e-12)


def _fused_formula(y1, y2, y3, logits, *, r, eps, value_weights, attention_weights, uniform_attention_eps, mask=None):
    fused_y = value_weights[0] * y1 + value_weights[1] * y2 + value_weights[2] * y3
    x_pow = fused_y.clamp_min(eps).pow(torch.as_tensor(r, dtype=fused_y.dtype, device=fused_y.device))
    if mask is None:
        valid = torch.ones(fused_y.shape[-2:], dtype=torch.bool, device=fused_y.device)
    else:
        valid = mask.to(device=fused_y.device, dtype=torch.bool)
    n_valid = int(valid.sum().item())
    assert n_valid == (fused_y.shape[-2] * fused_y.shape[-1] if mask is None else int(mask.sum().item()))

    valid_flat = valid.flatten()
    fused_attention = torch.zeros((fused_y.shape[0], 1, fused_y.shape[-2] * fused_y.shape[-1]), dtype=fused_y.dtype, device=fused_y.device)
    for branch_weight, branch_logits in zip(attention_weights, logits):
        branch_flat = branch_logits.reshape(fused_y.shape[0], 1, -1)
        branch_attention = torch.zeros_like(branch_flat)
        branch_attention[..., valid_flat] = torch.softmax(branch_flat[..., valid_flat], dim=-1)
        fused_attention = fused_attention + branch_weight * branch_attention

    mixed = (1.0 - uniform_attention_eps) * fused_attention
    mixed[..., valid_flat] = mixed[..., valid_flat] + uniform_attention_eps / n_valid
    return (mixed.reshape(fused_y.shape[0], 1, *fused_y.shape[-2:]) * x_pow).sum(dim=(-2, -1), keepdim=True).clamp_min(eps).pow(1.0 / r)


def _stream_attention(reducer, x, logits, mask):
    streaming = ReducerAdapter(reducer)
    streaming.start_stream(x.shape[-2], x.shape[-1], x.shape[0], x.shape[1], x.device, x.dtype)
    sides = SimpleNamespace(top=False, left=False, right=False, bottom=False)
    h_mid = x.shape[-2] // 2
    w_mid = x.shape[-1] // 2
    for y0, y1 in ((0, h_mid), (h_mid, x.shape[-2])):
        for x0, x1 in ((0, w_mid), (w_mid, x.shape[-1])):
            tile = (x[..., y0:y1, x0:x1], logits[..., y0:y1, x0:x1])
            user_mask = None if mask is None else mask[y0:y1, x0:x1]
            streaming.accumulate_stream_tile(tile, y0, x0, sides, (y0, y1, x0, x1), user_mask=user_mask)
    return streaming.finish_stream()


def _stream_fused(reducer, inputs, mask):
    y1, y2, y3, *logits = inputs
    streaming = ReducerAdapter(reducer)
    streaming.start_stream(y1.shape[-2], y1.shape[-1], y1.shape[0], y1.shape[1], y1.device, y1.dtype)
    sides = SimpleNamespace(top=False, left=False, right=False, bottom=False)
    h_mid = y1.shape[-2] // 2
    w_mid = y1.shape[-1] // 2
    for y0, y1_idx in ((0, h_mid), (h_mid, y1.shape[-2])):
        for x0, x1_idx in ((0, w_mid), (w_mid, y1.shape[-1])):
            sliced = [tensor[..., y0:y1_idx, x0:x1_idx] for tensor in inputs]
            payload = streaming(*sliced)
            user_mask = None if mask is None else mask[y0:y1_idx, x0:x1_idx]
            streaming.accumulate_stream_tile(payload, y0, x0, sides, (y0, y1_idx, x0, x1_idx), user_mask=user_mask)
    return streaming.finish_stream()


@pytest.mark.parametrize("mask", [None, [[True, False, True, True], [True, True, False, True], [False, True, True, True]]])
def test_attention_gem_uniform_mix_matches_direct_formula_masked_and_unmasked(mask):
    mask = None if mask is None else torch.tensor(mask)
    torch.manual_seed(201)
    x = torch.rand(2, 3, 3, 4, dtype=torch.float64) + 0.1
    logits = torch.randn(2, 1, 3, 4, dtype=torch.float64)
    reducer = AttentionGeMReducer(r_init=1.7, eps=1e-9, uniform_attention_eps=0.35)

    expected = _attention_formula(x, logits, r=reducer.current_r, eps=1e-9, uniform_attention_eps=0.35, mask=mask)

    assert torch.allclose(reducer(x, logits, mask=mask), expected, atol=1e-8, rtol=1e-8)
    assert torch.allclose(_stream_attention(reducer, x, logits, mask), expected, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("mask", [None, [[True, False, True, True], [True, True, False, True], [False, True, True, True]]])
def test_fused_attention_gem_uniform_mix_matches_direct_formula_after_branch_fusion_masked_and_unmasked(mask):
    mask = None if mask is None else torch.tensor(mask)
    torch.manual_seed(203)
    y1 = torch.rand(2, 3, 3, 4, dtype=torch.float64) + 0.1
    y2 = torch.rand(2, 3, 3, 4, dtype=torch.float64) + 0.1
    y3 = torch.rand(2, 3, 3, 4, dtype=torch.float64) + 0.1
    logits = tuple(torch.randn(2, 1, 3, 4, dtype=torch.float64) for _ in range(3))
    value_weights = (0.2, 0.5, 0.3)
    attention_weights = (0.25, 0.35, 0.4)
    reducer = FusedAttentionGeMReducer(
        r_init=1.8,
        eps=1e-9,
        value_weights=value_weights,
        attention_weights=attention_weights,
        uniform_attention_eps=0.3,
    )

    expected = _fused_formula(
        y1,
        y2,
        y3,
        logits,
        r=reducer.current_r,
        eps=1e-9,
        value_weights=reducer.value_weights,
        attention_weights=reducer.attention_weights,
        uniform_attention_eps=0.3,
        mask=mask,
    )

    assert torch.allclose(reducer(y1, y2, y3, *logits, mask=mask), expected, atol=1e-8, rtol=1e-8)
    assert torch.allclose(_stream_fused(reducer, (y1, y2, y3, *logits), mask), expected, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("mask", [None, [[True, True, False, True], [False, True, True, True], [True, False, True, True]]])
@pytest.mark.parametrize("stopgrad", [False, True])
def test_attention_gem_streaming_backward_replay_matches_nonstreaming_value_and_logits(mask, stopgrad):
    mask = None if mask is None else torch.tensor(mask)
    torch.manual_seed(205)
    x = (torch.rand(2, 3, 3, 4, dtype=torch.float64) + 0.1).requires_grad_(True)
    logits = torch.randn(2, 1, 3, 4, dtype=torch.float64, requires_grad=True)
    reducer = AttentionGeMReducer(r_init=1.6, eps=1e-9, uniform_attention_eps=0.2,
                                  stopgrad_attention=stopgrad)
    upstream = torch.randn(2, 3, 1, 1, dtype=torch.float64)

    torch.autograd.backward(reducer(x, logits, mask=mask), upstream)
    expected_x_grad = x.grad.detach().clone()
    expected_logits_grad = None if stopgrad else logits.grad.detach().clone()

    state_streaming = ReducerAdapter(reducer)
    valid_mask = torch.ones(x.shape[-2:], dtype=torch.bool) if mask is None else mask
    state_streaming.start_stream(x.shape[-2], x.shape[-1], x.shape[0], x.shape[1], x.device, x.dtype)
    sides = SimpleNamespace(top=True, left=True, right=True, bottom=True)
    state_streaming.accumulate_stream_tile((x.detach(), logits.detach()), 0, 0, sides, (0, x.shape[-2], 0, x.shape[-1]), valid_mask)

    replay_x = x.detach().clone().requires_grad_(True)
    replay_logits = logits.detach().clone().requires_grad_(True)
    replay, gradient = state_streaming.build_backward_pair(
        (replay_x, replay_logits), upstream, input_y=0, input_x=0, sides=sides, valid_mask=valid_mask)
    torch.autograd.backward(replay, gradient)

    assert torch.allclose(replay_x.grad, expected_x_grad, atol=1e-9, rtol=1e-8)
    if stopgrad:
        assert replay_logits.grad is None
    else:
        assert torch.allclose(replay_logits.grad, expected_logits_grad, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize("mask", [None, [[True, True, False, True], [False, True, True, True], [True, False, True, True]]])
def test_fused_attention_gem_streaming_backward_replay_matches_nonstreaming_values_and_logits(mask):
    mask = None if mask is None else torch.tensor(mask)
    torch.manual_seed(207)
    value_weights = (0.2, 0.5, 0.3)
    attention_weights = (0.25, 0.35, 0.4)
    reducer = FusedAttentionGeMReducer(
        r_init=1.6,
        eps=1e-9,
        value_weights=value_weights,
        attention_weights=attention_weights,
        uniform_attention_eps=0.2,
    )
    values = [(torch.rand(2, 3, 3, 4, dtype=torch.float64) + 0.1).requires_grad_(True) for _ in range(3)]
    logits = [torch.randn(2, 1, 3, 4, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    upstream = torch.randn(2, 3, 1, 1, dtype=torch.float64)

    torch.autograd.backward(reducer(*values, *logits, mask=mask), upstream)
    expected_value_grads = [value.grad.detach().clone() for value in values]
    expected_logit_grads = [logit.grad.detach().clone() for logit in logits]

    state_streaming = ReducerAdapter(reducer)
    valid_mask = torch.ones(values[0].shape[-2:], dtype=torch.bool) if mask is None else mask
    with torch.no_grad():
        state_payload = state_streaming(*(tensor.detach() for tensor in (*values, *logits)))
    state_streaming.start_stream(values[0].shape[-2], values[0].shape[-1], values[0].shape[0], values[0].shape[1], values[0].device, values[0].dtype)
    sides = SimpleNamespace(top=True, left=True, right=True, bottom=True)
    state_streaming.accumulate_stream_tile(state_payload, 0, 0, sides, (0, values[0].shape[-2], 0, values[0].shape[-1]), valid_mask)

    replay_values = [value.detach().clone().requires_grad_(True) for value in values]
    replay_logits = [logit.detach().clone().requires_grad_(True) for logit in logits]
    replay_payload = state_streaming(*replay_values, *replay_logits)
    replay, gradient = state_streaming.build_backward_pair(
        replay_payload, upstream, input_y=0, input_x=0, sides=sides, valid_mask=valid_mask)
    torch.autograd.backward(replay, gradient)

    for actual, expected in zip(replay_values, expected_value_grads):
        assert torch.allclose(actual.grad, expected, atol=1e-9, rtol=1e-8)
    for actual, expected in zip(replay_logits, expected_logit_grads):
        assert torch.allclose(actual.grad, expected, atol=1e-9, rtol=1e-8)
@pytest.mark.parametrize(
    "reducer_cls",
    [
        AttentionGeMReducer,

        FusedAttentionGeMReducer,

    ],
)
@pytest.mark.parametrize("bad_eps", [-0.01, 1.01, float("inf"), float("nan")])
def test_attention_gem_uniform_attention_eps_validation(reducer_cls, bad_eps):
    with pytest.raises(ValueError, match="uniform_attention_eps"):
        reducer_cls(uniform_attention_eps=bad_eps)

def test_attention_gem_uniform_attention_eps_conversion_round_trip_preserves_value():
    reducer = AttentionGeMReducer(r_init=2.25, eps=1e-5, uniform_attention_eps=0.125)

    streaming = ReducerAdapter(reducer)
    round_tripped = streaming.to_reducer()

    assert isinstance(streaming, ReducerAdapter)
    assert streaming.reducer.uniform_attention_eps == pytest.approx(0.125)
    assert round_tripped.uniform_attention_eps == pytest.approx(0.125)
    assert reducer.uniform_attention_eps == pytest.approx(0.125)

def test_fused_attention_gem_uniform_attention_eps_conversion_round_trip_preserves_value():
    reducer = FusedAttentionGeMReducer(
        r_init=2.25,
        eps=1e-5,
        value_weights=(0.2, 0.5, 0.3),
        attention_weights=(0.1, 0.7, 0.2),
        uniform_attention_eps=0.125,
    )

    streaming = ReducerAdapter(reducer)
    round_tripped = streaming.to_reducer()

    assert isinstance(streaming, ReducerAdapter)
    assert streaming.reducer.uniform_attention_eps == pytest.approx(0.125)
    assert round_tripped.uniform_attention_eps == pytest.approx(0.125)
    assert reducer.uniform_attention_eps == pytest.approx(0.125)

def test_attention_gem_uniform_attention_eps_default_matches_explicit_zero():
    torch.manual_seed(133)
    x = torch.rand(2, 3, 4, 5) + 0.05
    logits = torch.randn(2, 1, 4, 5)
    y1 = torch.rand(2, 3, 4, 5) + 0.05
    y2 = torch.rand(2, 3, 4, 5) + 0.05
    y3 = torch.rand(2, 3, 4, 5) + 0.05
    logits_triplet = [torch.randn(2, 1, 4, 5) for _ in range(3)]

    default_attention = AttentionGeMReducer(r_init=2.0, eps=1e-6)
    zero_attention = AttentionGeMReducer(r_init=2.0, eps=1e-6, uniform_attention_eps=0.0)
    default_fused = FusedAttentionGeMReducer(r_init=2.0, eps=1e-6)
    zero_fused = FusedAttentionGeMReducer(r_init=2.0, eps=1e-6, uniform_attention_eps=0.0)

    assert default_attention.uniform_attention_eps == 0.0
    assert default_fused.uniform_attention_eps == 0.0
    assert torch.allclose(default_attention(x, logits), zero_attention(x, logits), atol=0, rtol=0)
    assert torch.allclose(
        default_fused(y1, y2, y3, *logits_triplet),
        zero_fused(y1, y2, y3, *logits_triplet),
        atol=0,
        rtol=0,
    )

def test_gem_reducer_learnable_r_constructor_registers_parameter():
    reducer = GeMReducer(r_init=2.75, learnable_r=True)

    assert isinstance(reducer.r, torch.nn.Parameter)
    assert reducer.learnable_r is True
    assert torch.allclose(reducer.r.detach(), torch.tensor(2.75))
    assert dict(reducer.named_parameters())["r"] is reducer.r

def test_gem_reducer_legacy_r_constructor_registers_learnable_parameter():
    reducer = GeMReducer(r=3.25, r_init=1.5, learnable_r=True)

    assert isinstance(reducer.r, torch.nn.Parameter)
    assert reducer.learnable_r is True
    assert torch.allclose(reducer.r.detach(), torch.tensor(3.25))
    assert dict(reducer.named_parameters())["r"] is reducer.r

def test_gem_reducer_accepts_shared_r_parameter():
    shared_r = torch.nn.Parameter(torch.tensor(3.5))

    first = GeMReducer(r_parameter=shared_r)
    second = GeMReducer(r_parameter=shared_r, r_init=1.0, learnable_r=False, r=2.0)

    assert first.r is shared_r
    assert second.r is shared_r
    assert first.learnable_r is True
    assert second.learnable_r is True
    assert dict(first.named_parameters())["r"] is shared_r
    assert dict(second.named_parameters())["r"] is shared_r

def test_streaming_gem_reducer_accepts_shared_r_parameter_with_separate_state():
    shared_r = torch.nn.Parameter(torch.tensor(3.5))
    first = ReducerAdapter(GeMReducer(r_parameter=shared_r))
    second = ReducerAdapter(GeMReducer(r_parameter=shared_r))
    assert first.reducer.r is shared_r and second.reducer.r is shared_r
    first_state, second_state = first.new_run_state(), second.new_run_state()
    assert first_state is not second_state

def test_gem_reducer_adapter_preserves_learnable_parameter_identity():
    reducer = GeMReducer(r_init=2.75, learnable_r=True)
    adapter = ReducerAdapter(reducer)
    assert adapter.reducer is reducer
    assert adapter.reducer.r is reducer.r

def test_attention_gem_streaming_passthrough_logit_bias_gradient_uniform_shift_parity():
    torch.manual_seed(123)
    reference = AttentionGeMHeadNet().eval()
    streaming_probe = AttentionGeMHeadNet().eval()
    streaming_probe.load_state_dict(reference.state_dict())
    image = torch.randn(1, 3, 11, 13)
    mask = torch.rand(11, 13) > 0.2

    ref_reduced, ref_value, ref_logits = reference(image.clone().requires_grad_(True), mask=mask)
    torch.autograd.backward(
        (ref_reduced, ref_value, ref_logits),
        (torch.ones_like(ref_reduced), torch.zeros_like(ref_value), torch.zeros_like(ref_logits)),
    )
    ref_bias_grad = reference.att_logits.bias.grad.detach().clone()

    from lightstream.core.reducers.adapter import ReducerAdapter
    streaming_probe.reducer = ReducerAdapter(streaming_probe.reducer)
    (stream_value, stream_logits), public_value, public_logits = streaming_probe(image.clone().requires_grad_(True), mask=mask)
    torch.autograd.backward(
        (stream_value, stream_logits, public_value, public_logits),
        (
            torch.ones_like(stream_value),
            torch.zeros_like(stream_logits),
            torch.zeros_like(public_value),
            torch.zeros_like(public_logits),
        ),
    )
    stream_bias_grad = streaming_probe.att_logits.bias.grad.detach().clone()

    assert streaming_probe.reducer._last_inputs[0] is stream_value
    assert streaming_probe.reducer._last_inputs[1] is stream_logits
    assert streaming_probe.reducer._last_output is stream_value
    assert torch.allclose(stream_bias_grad, ref_bias_grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(ref_bias_grad, torch.zeros_like(ref_bias_grad), atol=1e-6, rtol=0)
    assert torch.allclose(stream_bias_grad, torch.zeros_like(stream_bias_grad), atol=1e-6, rtol=0)
