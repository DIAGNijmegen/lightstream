"""Frozen BatchNorm preparation and lifecycle contracts."""

import pytest
import torch
from torch import nn

from lightstream.streaming import prepare_streaming


@pytest.mark.parametrize("affine", [True, False])
def test_frozen_batch_norm_lifecycle_and_cache(affine):
    norm = nn.BatchNorm2d(3, affine=affine)
    model = nn.Sequential(nn.Conv2d(3, 3, 1), norm)
    parameter = norm.weight
    if affine:
        parameter.grad = torch.ones_like(parameter)
    engine = prepare_streaming(model, tile_size=8, normalize_on_gpu=False)
    cache = engine.get_tile_cache()
    assert not norm.training
    if affine:
        assert norm.weight is parameter and not parameter.requires_grad and parameter.grad is None
    engine.enable()  # An already enabled engine retains its original restoration flags.
    parent = nn.Sequential(engine)
    with pytest.warns(UserWarning, match="BatchNorm"):
        parent.train()
    parent.eval()
    parent.train()
    assert not norm.training
    engine.disable()
    assert norm.training
    if affine:
        assert parameter.requires_grad and parameter.grad is None
    second = prepare_streaming(model, tile_size=8, tile_cache=cache,
                               cache_only=True, normalize_on_gpu=False)
    assert not norm.training
    second.disable()


def test_invalid_statistics_and_failed_preparation_restore_flags():
    invalid = nn.Sequential(nn.BatchNorm2d(3, track_running_stats=False))
    with pytest.raises(ValueError, match="tracked running"):
        prepare_streaming(invalid, tile_size=8)
    norm = nn.BatchNorm2d(3)
    gradient = torch.ones_like(norm.weight)
    norm.weight.grad = gradient
    model = nn.Sequential(norm, nn.Conv2d(3, 3, 1))
    with pytest.raises(ValueError):
        prepare_streaming(model, tile_size=8, cache_only=True)
    assert norm.training and norm.weight.requires_grad
    assert norm.weight.grad is gradient


def test_direct_mode_and_gradient_mutations_are_guarded():
    norm = nn.BatchNorm2d(3)
    engine = prepare_streaming(nn.Sequential(norm), tile_size=8)
    norm.train()
    with pytest.raises(RuntimeError, match="Frozen BatchNorm"):
        engine(None)
    norm.eval()
    norm.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="Frozen BatchNorm"):
        engine.backward(None, None)
    norm.weight.requires_grad_(False)
    engine.disable()


def test_frozen_optimizer_does_not_apply_stale_gradient():
    norm = nn.BatchNorm2d(3)
    model = nn.Sequential(nn.Conv2d(3, 3, 1), norm)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.1)
    norm.weight.grad = torch.ones_like(norm.weight)
    before = norm.weight.detach().clone()
    engine = prepare_streaming(model, tile_size=8)
    optimizer.step()
    torch.testing.assert_close(norm.weight, before, rtol=0, atol=0)
    engine.disable()


def test_factory_buffers_and_callback_failure():
    norm = nn.BatchNorm2d(3)
    mean, variance = norm.running_mean.clone(), norm.running_var.clone()
    model = nn.Sequential(nn.Conv2d(3, 3, 1), norm)
    engine = prepare_streaming(lambda: model, tile_size=8)
    torch.testing.assert_close(norm.running_mean, mean, rtol=0, atol=0)
    torch.testing.assert_close(norm.running_var, variance, rtol=0, atol=0)
    engine.disable()

    def fail(_model):
        raise RuntimeError("callback failure")

    with pytest.raises(RuntimeError, match="callback failure"):
        prepare_streaming(model, tile_size=8, before_streaming_init_callbacks=[fail])
    assert norm.training and norm.weight.requires_grad


def test_missing_buffer_is_rejected_before_freezing():
    norm = nn.BatchNorm2d(3)
    norm.running_mean = None
    with pytest.raises(ValueError, match="running_mean"):
        prepare_streaming(nn.Sequential(norm), tile_size=8)
    assert norm.training and norm.weight.requires_grad
