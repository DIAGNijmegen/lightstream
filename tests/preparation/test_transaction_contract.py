"""Model-free transaction checks; no module forward is executed."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lightstream.core.engine.preparation import InstallationTransaction
from lightstream.core.layers.layer_scale import LayerScale, StreamingLayerScale





def call(name, target, layer=StreamingLayerScale):
    return SimpleNamespace(call_id=name, target=target, kind="call_module",
                           registration=SimpleNamespace(streaming_layer=layer))


def trace(*calls):
    return SimpleNamespace(calls=calls, graph=None)


@pytest.mark.cpu_safe
def test_aliases_parameters_optimizer_and_reinstallation():
    model = nn.Module()
    model.nested = nn.Module()
    original = LayerScale((1, 2, 1, 1))
    original.eval()
    model.nested.first = original
    model.second = original
    optimizer = torch.optim.SGD(original.parameters(), lr=0.1)
    binding = object()
    tx = InstallationTransaction(model, trace(call("a", "nested.first")), {"a": binding})
    assert tx.install() is model
    assert model.nested.first is model.second
    assert model.second.weight is original.weight is optimizer.param_groups[0]["params"][0]
    assert not model.second.training
    assert tx.restore() is model
    assert model.nested.first is model.second is original
    tx.install()
    assert model.nested.first is model.second
    tx.restore()


@pytest.mark.cpu_safe
def test_conflicting_alias_bindings_rejected_before_mutation():
    model = nn.Module()
    model.a = model.b = LayerScale(2)
    original = model.a
    tx = InstallationTransaction(model, trace(call("a", "a"), call("b", "b")),
                                 {"a": object(), "b": object()})
    with pytest.raises(ValueError, match="Conflicting"):
        tx.install()
    assert model.a is model.b is original


@pytest.mark.cpu_safe
def test_second_constructor_failure_preserves_registrations():
    class Failure:
        @classmethod
        def from_reference(cls, module, geometry):
            raise RuntimeError("injected second failure")

    model = nn.Module()
    model.a, model.b = LayerScale(2), LayerScale(2)
    a, b = model.a, model.b
    tx = InstallationTransaction(model, trace(call("a", "a"), call("b", "b", Failure)),
                                 {"a": object(), "b": object()})
    with pytest.raises(RuntimeError, match="injected second failure"):
        tx.install()
    assert model.a is a and model.b is b


@pytest.mark.cpu_safe
def test_synthetic_root_uses_model_identity_even_with_root_child():
    model = LayerScale(2)
    model.root = nn.Identity()
    graph = nn.Module()
    graph.root = model
    resolved = SimpleNamespace(calls=(call("root_call", "root"),), graph=graph)
    tx = InstallationTransaction(model, resolved, {"root_call": object()})
    installed = tx.install()
    assert isinstance(installed, StreamingLayerScale)
    assert tx.restore() is model
    assert isinstance(model.root, nn.Identity)


@pytest.mark.cpu_safe
def test_compatible_repeated_alias_and_identity_noop():
    class Identity:
        @classmethod
        def from_reference(cls, module, geometry):
            return module

    model = nn.Module()
    model.a = model.b = nn.Identity()
    original = model.a
    binding = object()
    tx = InstallationTransaction(model, trace(call("a", "a", Identity), call("b", "b", Identity)),
                                 {"a": binding, "b": binding})
    tx.install()
    tx.restore()
    assert model.a is model.b is original


@pytest.mark.cpu_safe
def test_constructor_failure_recovers_other_module_registration_and_mode():
    model = nn.Module()
    model.a, model.b = LayerScale(2), LayerScale(2)
    a, b = model.a, model.b
    class Failure:
        @classmethod
        def from_reference(cls, module, geometry):
            model.a = nn.Identity()
            model.training = False
            raise RuntimeError("primary")
    tx = InstallationTransaction(model, trace(call("a", "a"), call("b", "b", Failure)),
                                 {"a": object(), "b": object()})
    with pytest.raises(RuntimeError, match="primary"):
        tx.install()
    assert model.a is a and model.b is b and model.training


@pytest.mark.cpu_safe
def test_restore_failure_recovers_registrations_and_releases_transaction():
    class Broken(nn.Module):
        @classmethod
        def from_reference(cls, module, geometry):
            return cls()
        def to_reference(self):
            raise RuntimeError("restore failure")
    model = nn.Module()
    model.a = LayerScale(2)
    original = model.a
    tx = InstallationTransaction(model, trace(call("a", "a", Broken)), {"a": object()})
    tx.install()
    with pytest.raises(RuntimeError, match="restore failure"):
        tx.restore()
    assert model.a is original
    with pytest.raises(RuntimeError, match="not installed"):
        tx.restore()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("height,width", [(13, 15), (17, 19), (25, 27)])
def test_cuda_fp64_optimizer_retains_parameter(height, width):
    model = nn.Module()
    model.scale = LayerScale((1, 2, 1, 1), 0.5).double().cuda()
    original = model.scale
    weight = original.weight
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    tx = InstallationTransaction(model, trace(call("a", "scale")), {"a": object()})
    tx.install()
    x = torch.ones(1, 2, height, width, device="cuda", dtype=torch.float64)
    model.scale(x).sum().backward()
    gradient = weight.grad
    torch.testing.assert_close(gradient, torch.full_like(weight, height * width), rtol=1e-9, atol=1e-11)
    optimizer.step()
    torch.testing.assert_close(weight, torch.full_like(weight, 0.5 - 0.1 * height * width), rtol=1e-9, atol=1e-11)
    assert tx.restore().scale is original and original.weight is weight and original.weight.grad is gradient


@pytest.mark.cpu_safe
def test_restore_recovers_missing_registration():
    model = nn.Module()
    model.a = LayerScale(2)
    original = model.a
    tx = InstallationTransaction(model, trace(call("a", "a")), {"a": object()})
    tx.install()
    del model.a
    assert tx.restore().a is original


@pytest.mark.cpu_safe
def test_stale_trace_identity_is_rejected_before_mutation():
    model = nn.Module()
    model.a = LayerScale(2)
    graph = nn.Module()
    graph.a = model.a
    stale = model.a
    model.a = LayerScale(2)
    tx = InstallationTransaction(model, SimpleNamespace(calls=(call("a", "a"),), graph=graph), {"a": object()})
    with pytest.raises(ValueError, match="Stale traced module identity"):
        tx.install()
    assert model.a is not stale


@pytest.mark.cpu_safe
def test_failed_install_restores_aliases_tied_parameters_hooks_and_optimizer():
    """A later conversion failure must not break external bindings."""
    class Failure:
        @classmethod
        def from_reference(cls, module, geometry):
            raise RuntimeError("injected second failure")

    model = nn.Module()
    model.first = LayerScale(2).double().eval()
    model.alias = model.first
    model.second = LayerScale(2).double()
    model.second.weight = model.first.weight
    first, second = model.first, model.second
    weight = first.weight
    weight.grad = torch.ones_like(weight)
    gradient = weight.grad
    optimizer = torch.optim.SGD([weight], lr=0.1)
    handle = first.register_forward_hook(lambda module, args, output: None)
    hooks = first._forward_hooks
    tx = InstallationTransaction(
        model, trace(call("a", "first"), call("b", "second", Failure)),
        {"a": object(), "b": object()},
    )
    with pytest.raises(RuntimeError, match="injected second failure"):
        tx.install()
    assert model.first is model.alias is first and model.second is second
    assert first.weight is second.weight is weight
    assert weight.grad is gradient and optimizer.param_groups[0]["params"][0] is weight
    assert weight.dtype == torch.float64 and not first.training and second.training
    assert first._forward_hooks is hooks and len(hooks) == 1
    handle.remove()
    assert not hooks
