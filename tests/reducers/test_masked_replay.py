"""Independent full-image FP64 oracles for masked reducer forward and replay."""

import copy

import pytest
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.reducers import (
    FusedAttentionGeMReducer,
    MSEReducer,
    NGWPReducer,
    SoftmaxAttentionReducer,
)
from lightstream.core.reducers.adapter import ReducerAdapter
from tests.helpers.equivalence import Result, assert_equivalent


pytestmark = pytest.mark.cuda

# Dyadic, asymmetric coefficients survive the reducer's FP32 buffer creation
# exactly. Permuting either set of three operands changes the reference.
VALUE_WEIGHTS = (0.125, 0.375, 0.5)
ATTENTION_WEIGHTS = (0.5, 0.125, 0.375)


class SharedHeads(nn.Module):
    """Share a stride-two encoder across both public pools and every producer."""

    def __init__(self, family):
        super().__init__()
        self.family = family
        self.encoder = nn.Conv2d(3, 5, 2, stride=2, bias=False)
        if family == "fused":
            self.values = nn.ModuleList(nn.Conv2d(5, 2, 1) for _ in range(3))
            self.logits = nn.ModuleList(nn.Conv2d(5, 1, 1, bias=False) for _ in range(3))
            self.pool = FusedAttentionGeMReducer(
                r_init=2, value_weights=VALUE_WEIGHTS, attention_weights=ATTENTION_WEIGHTS,
                uniform_attention_eps=0.25, mask_resize=True,
            )
        else:
            self.values = nn.Conv2d(5, 2, 1)
            self.gates = nn.Sequential(nn.Conv2d(5, 2, 1), nn.Sigmoid())
            self.weighted = NGWPReducer(eps=0.5, mask_resize=True)
            self.variance = MSEReducer(mask_resize=True)

    def operands(self, image):
        features = self.encoder(image)
        if self.family == "fused":
            values = tuple(torch.sigmoid(layer(features)) for layer in self.values)
            return (*values, *(layer(features) for layer in self.logits))
        return self.values(features), self.gates(features)

    def forward(self, image, mask=None):
        inputs = self.operands(image)
        if self.family == "fused":
            return self.pool(*inputs, mask=mask)
        values, gates = inputs
        return self.weighted(values, gates, mask=mask), self.variance(values, mask=mask)


class ValueLogitsHead(nn.Module):
    """Expose the same two maps both as dense outputs and as pooling inputs."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1, bias=False), nn.ReLU())
        self.value = nn.Conv2d(6, 3, 1, bias=False)
        self.logits = nn.Conv2d(6, 3, 1, bias=False)
        self.pool = SoftmaxAttentionReducer()

    def operands(self, image):
        features = self.encoder(image)
        return self.value(features), self.logits(features)

    def forward(self, image, mask=None):
        value, logits = self.operands(image)
        return self.pool(value, logits, mask=mask), value, logits


def _mask(domain, image, grid):
    """Select reducer pixels independently of the engine's full-mask resize."""
    height, width = grid
    if domain == "none":
        return None, torch.ones(grid, dtype=torch.bool)
    if domain == "empty":
        empty = torch.zeros(grid, dtype=torch.bool)
        return empty, empty
    rows, cols = image.shape[-2:] if domain == "image" else grid
    source = (torch.arange(rows)[:, None] + 2 * torch.arange(cols)[None, :]) % 5 > 1
    # Nearest maps target coordinate i to floor(i * source / target).
    y = torch.arange(height) * rows // height
    x = torch.arange(width) * cols // width
    return source, source[y[:, None], x[None, :]]


def _direct(family, operands, valid):
    """Reduce only selected sites, without a reducer, mask helper or tile plan."""
    selected = [tensor[..., valid] for tensor in operands]
    if family == "attention":
        values, logits = selected
        probability = logits.mean(dim=1, keepdim=True).softmax(-1)
        pooled = (values * probability).sum(-1)
        return pooled[..., None, None], *operands
    if family == "shared":
        values, gates = selected
        weighted = (values * gates).sum(-1) / (0.5 + gates.sum(-1))
        variance = values.var(-1, correction=0) if values.size(-1) else values.sum(-1)
        return weighted[..., None, None], variance[..., None, None]

    # Pool squared fused values against three distinct spatial distributions.
    values = sum(w * v for w, v in zip(VALUE_WEIGHTS, selected[:3]))
    weights = sum(w * a.softmax(-1) for w, a in zip(ATTENTION_WEIGHTS, selected[3:]))
    weights = 0.75 * weights + 0.25 / max(1, values.size(-1))
    pooled = (weights * values.clamp_min(1e-6).square()).sum(-1)
    return pooled.clamp_min(1e-6).sqrt()[..., None, None]


def _snapshot(model, image, output):
    named = {name: parameter.grad for name, parameter in model.named_parameters()}
    assert image.grad is not None
    assert all(gradient is not None for gradient in named.values())
    return Result(output, image.grad, named)


def test_fused_payload_preserves_all_six_positions():
    """Keep operand order and identity while pooling one public prediction."""
    pool = ReducerAdapter(FusedAttentionGeMReducer(value_weights=VALUE_WEIGHTS).double())
    values = tuple(torch.rand(1, 2, 4, 5, dtype=torch.float64) for _ in range(3))
    logits = tuple(torch.randn(1, 1, 4, 5, dtype=torch.float64) for _ in range(3))
    payload = pool(*values, *logits)
    assert len(payload) == 6
    assert pool._last_inputs is payload
    assert pool._last_output is payload[0]
    for actual, source in zip(payload, (*values, *logits)):
        assert actual.data_ptr() == source.data_ptr()
        torch.testing.assert_close(actual, source, rtol=0, atol=0)


def _check_heads(family, engine, actual):
    """Distinguish public tensors from the hidden ordered spatial operands."""
    state = engine._forward_state
    if family == "fused":
        assert isinstance(engine.stream_module.pool, ReducerAdapter)
        assert len(engine.geometry.tile_output_shapes) == 6
        assert engine.analytical_trace.head_groups == (tuple(range(6)),)
        assert state.reducer_input_indices == {0: tuple(range(6))}
        assert isinstance(actual, torch.Tensor)
    elif family == "shared":
        assert state.reducer_input_indices == {0: (0, 1), 2: (2,)}
        assert isinstance(actual, tuple) and len(actual) == 2
    else:
        assert state.reducer_input_indices == {0: (0, 1)}
        assert isinstance(actual, tuple) and len(actual) == 3


def _check_grid(state, shape, size):
    """Compare every input origin with the hand-planned stride-two grid."""
    # A complete 2x2 window is needed for each sample. For a 9x11 image
    # and size 4, the last nominal offsets (5, 7) align to (6, 8).
    # The rows overlap, but the columns are disjoint even on the output grid.
    grids = {
        ((8, 8), 8): ((0,), (0,)),
        ((9, 11), 4): ((0, 4, 6), (0, 4, 8)),
        ((9, 11), 8): ((0, 2), (0, 4)),
        ((16, 16), 8): ((0, 8), (0, 8)),
        ((17, 19), 8): ((0, 8, 10), (0, 8, 12)),
        ((17, 19), 12): ((0, 6), (0, 8)),
        ((21, 27), 8): ((0, 8, 14), (0, 8, 16, 20)),
        ((21, 27), 12): ((0, 10), (0, 12, 16)),
    }
    rows, columns = grids[tuple(shape), size]
    assert [(y, x) for y, x, _ in state.tiles] == [(y, x) for y in rows for x in columns]


def _compare(reference, family, image, domain, sizes):
    """Use one uninstalled autograd graph and identical upstreams per tile size."""
    source = image.clone().requires_grad_()
    operands = reference.operands(source)
    mask, valid = _mask(domain, image, operands[0].shape[-2:])
    expected = _direct(family, operands, valid)
    if family == "attention":
        # Isolate both positional derivatives even though the maps are public.
        upstream = (torch.full_like(expected[0], 0.21), torch.zeros_like(expected[1]),
                    torch.zeros_like(expected[2]))
    elif family == "shared":
        upstream = tuple(torch.randn_like(head) for head in expected)
    else:
        upstream = torch.randn_like(expected)
    torch.autograd.backward(expected, upstream)
    wanted = _snapshot(reference, source, expected)

    for size in sizes:
        tiled = image.clone().requires_grad_()
        installed = copy.deepcopy(reference)
        installed.zero_grad(set_to_none=True)
        engine = prepare_streaming(
            installed, tile_size=size, copy_to_gpu=False, normalize_on_gpu=False, verbose=False,
        )
        engine.debug_reducer_replay = True
        with torch.no_grad():
            actual = engine(tiled, mask=mask)
        state = engine._forward_state
        _check_heads(family, engine, actual)
        if family != "attention":
            _check_grid(state, image.shape[-2:], size)
        engine.backward(tiled, upstream, mask=mask)
        assert state.phase == "idle" and not state.reducer_states
        assert not state.prepared_reducer_domain_masks
        observed = _snapshot(engine.stream_module, tiled, actual)
        # Permit only FP64 reordering of sums and centered second moments.
        assert_equivalent(wanted, observed, rtol=1e-9, atol=1e-11,
                          tile_shape=(*image.shape[:2], size, size))
        if domain == "empty":
            # Fused GeM has an epsilon floor. No pixel may contribute to it.
            for grad in (observed.input_gradient, *observed.parameter_gradients.values()):
                assert torch.count_nonzero(grad) == 0


@pytest.mark.parametrize("family", ["fused", "shared"])
@pytest.mark.parametrize("domain", ["none", "image", "output", "empty"])
@pytest.mark.parametrize("height,width,sizes", [
    (8, 8, (8,)), (9, 11, (4, 8)), (16, 16, (8,)),
    (17, 19, (8, 12)), (21, 27, (8, 12)),
])
def test_shared_reducer_domains(family, domain, height, width, sizes):
    """Replay shifted and disjoint grids against the same whole-image formulas."""
    torch.manual_seed(131)
    image = torch.randn(1, 3, height, width, dtype=torch.float64)
    _compare(SharedHeads(family).double().eval(), family, image, domain, sizes)


@pytest.mark.parametrize("height,width,size", [(9, 13, 4), (11, 9, 5)])
def test_positional_attention_replay(height, width, size):
    """Check masked odd borders and producer gradients through both arguments."""
    torch.manual_seed(103)
    image = torch.randn(1, 3, height, width, dtype=torch.float64)
    _compare(ValueLogitsHead().double().eval(), "attention", image, "output", (size,))
