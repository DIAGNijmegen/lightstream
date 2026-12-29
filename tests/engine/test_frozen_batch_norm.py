"""Frozen BatchNorm preparation and lifecycle contracts."""

import pytest
import torch
from torch import nn

from lightstream.streaming import prepare_streaming


@pytest.mark.cpu_safe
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


@pytest.mark.cpu_safe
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


@pytest.mark.cpu_safe
def test_direct_mode_and_gradient_mutations_are_guarded():
    norm = nn.BatchNorm2d(3)
    engine = prepare_streaming(nn.Sequential(norm), tile_size=8)
    norm.train()
    with pytest.raises(RuntimeError, match="Frozen BatchNorm"):
        engine._batch_norm_policy.guard()
    norm.eval()
    norm.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="Frozen BatchNorm"):
        engine._batch_norm_policy.guard()
    norm.weight.requires_grad_(False)
    engine.disable()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_frozen_optimizer_does_not_apply_stale_gradient():
    norm = nn.BatchNorm2d(3).cuda()
    model = nn.Sequential(nn.Conv2d(3, 3, 1).cuda(), norm)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.1)
    norm.weight.grad = torch.ones_like(norm.weight)
    before = norm.weight.detach().clone()
    engine = prepare_streaming(model, tile_size=8)
    optimizer.step()
    torch.testing.assert_close(norm.weight, before, rtol=0, atol=0)
    engine.disable()


@pytest.mark.cpu_safe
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


@pytest.mark.cpu_safe
def test_missing_buffer_is_rejected_before_freezing():
    norm = nn.BatchNorm2d(3)
    norm.running_mean = None
    with pytest.raises(ValueError, match="running_mean"):
        prepare_streaming(nn.Sequential(norm), tile_size=8)
    assert norm.training and norm.weight.requires_grad


@pytest.mark.cpu_safe
@pytest.mark.parametrize("name,value", [("running_mean", float("nan")),
                                        ("running_mean", float("inf")),
                                        ("running_var", float("nan")),
                                        ("running_var", float("inf")),
                                        ("running_var", -1.0)])
def test_invalid_statistics_do_not_change_flags_or_gradients(name, value):
    norm = nn.BatchNorm2d(3)
    gradient = torch.ones_like(norm.weight)
    norm.weight.grad = gradient
    getattr(norm, name)[0] = value
    with pytest.raises(ValueError, match="finite"):
        prepare_streaming(nn.Sequential(norm), tile_size=8)
    assert norm.training and norm.weight.requires_grad and norm.weight.grad is gradient


@pytest.mark.cpu_safe
@pytest.mark.parametrize("name,replace", [("running_mean", False), ("running_var", False),
                                          ("running_mean", True), ("running_var", True)])
def test_buffer_changes_are_guarded_before_replay(name, replace):
    norm = nn.BatchNorm2d(3)
    engine = prepare_streaming(nn.Sequential(norm), tile_size=8)
    buffer = getattr(norm, name)
    if replace:
        setattr(norm, name, buffer.clone())
    else:
        buffer.add_(1)
    with pytest.raises(RuntimeError, match="Frozen BatchNorm"):
        engine._batch_norm_policy.guard(allow_buffer_change=True)
    engine.disable()


@pytest.mark.cpu_safe
def test_shared_affine_parameter_is_rejected_before_freezing():
    norm = nn.BatchNorm2d(3)
    upstream = nn.Conv2d(3, 3, 1, bias=False)
    upstream.weight = norm.weight
    gradient = torch.ones_like(norm.weight)
    norm.weight.grad = gradient
    with pytest.raises(ValueError, match="shared"):
        prepare_streaming(nn.Sequential(upstream, norm), tile_size=8)
    assert norm.training and norm.weight.requires_grad and norm.weight.grad is gradient


@pytest.mark.cpu_safe
def test_committed_policy_releases_stale_gradients_and_allows_engine_move():
    norm = nn.BatchNorm2d(3)
    norm.weight.grad = torch.ones_like(norm.weight)
    engine = prepare_streaming(nn.Sequential(norm), tile_size=8)
    assert not engine._batch_norm_policy.gradients
    engine.double()
    engine._batch_norm_policy.guard()
    engine.disable()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("replace", [False, True])
def test_buffer_changes_between_forward_and_replay_are_rejected(replace):
    norm = nn.BatchNorm2d(3).cuda()
    model = nn.Sequential(nn.Conv2d(3, 3, 1).cuda(), norm)
    engine = prepare_streaming(model, tile_size=8, normalize_on_gpu=False)
    image = torch.randn(1, 3, 13, 15, device="cuda")
    output = engine(image)
    if replace:
        norm.running_var = norm.running_var.clone()
    else:
        norm.running_var.add_(1)
    with pytest.raises(RuntimeError, match="Frozen BatchNorm"):
        engine.backward(image, torch.ones_like(output))
    engine.release_slide_state()
    engine.disable()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_direct_mode_and_gradient_mutations_rejected_by_public_calls():
    norm = nn.BatchNorm2d(3).cuda()
    model = nn.Sequential(nn.Conv2d(3, 3, 1).cuda(), norm)
    engine = prepare_streaming(model, tile_size=8, normalize_on_gpu=False)
    image = torch.randn(1, 3, 13, 15, device="cuda")
    norm.train()
    with pytest.raises(RuntimeError, match="Frozen BatchNorm"):
        engine(image)
    norm.eval()
    output = engine(image)
    norm.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="Frozen BatchNorm"):
        engine.backward(image, torch.ones_like(output))
    norm.weight.requires_grad_(False)
    engine.release_slide_state()
    engine.disable()


@pytest.mark.cpu_safe
def test_underlying_model_dtype_move_before_image_rebinds_buffers():
    norm = nn.BatchNorm2d(3)
    model = nn.Sequential(norm)
    engine = prepare_streaming(model, tile_size=8)
    model.double()
    engine._batch_norm_policy.guard(allow_buffer_change=True)
    assert norm.running_mean.dtype == torch.float64
    engine.disable()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_prepared_engine_can_move_to_cuda_before_image():
    norm = nn.BatchNorm2d(3)
    model = nn.Sequential(nn.Conv2d(3, 3, 1), norm)
    engine = prepare_streaming(model, tile_size=8, normalize_on_gpu=False).cuda()
    image = torch.randn(1, 3, 13, 15, device="cuda")
    output = engine(image)
    assert output.device == image.device and engine.device == image.device
    engine.backward(image, torch.ones_like(output))
    engine.disable()


@pytest.mark.cpu_safe
def test_failed_reenable_restores_stale_gradient(monkeypatch):
    norm = nn.BatchNorm2d(3)
    engine = prepare_streaming(nn.Sequential(norm), tile_size=8)
    engine.disable()
    gradient = torch.ones_like(norm.weight)
    norm.weight.grad = gradient

    def fail():
        raise RuntimeError("binding failure")

    monkeypatch.setattr(engine, "_bind_lifecycle", fail)
    with pytest.raises(RuntimeError, match="binding failure"):
        engine.enable()
    assert norm.training and norm.weight.requires_grad and norm.weight.grad is gradient


@pytest.mark.cpu_safe
def test_cast_with_changed_statistics_is_not_a_valid_direct_move():
    norm = nn.BatchNorm2d(3)
    engine = prepare_streaming(nn.Sequential(norm), tile_size=8)
    norm.running_mean = torch.full_like(norm.running_mean, 42, dtype=torch.float64)
    norm.running_var = norm.running_var.double()
    with pytest.raises(RuntimeError, match="Frozen BatchNorm"):
        engine._batch_norm_policy.guard(allow_buffer_change=True)
    engine.disable()


@pytest.mark.cpu_safe
def test_engine_apply_rejects_transformed_statistics():
    norm = nn.BatchNorm2d(3)
    engine = prepare_streaming(nn.Sequential(norm), tile_size=8)
    with pytest.raises(RuntimeError, match="statistics changed"):
        engine._apply(lambda tensor: tensor + 1)
    engine.disable()
