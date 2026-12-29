from types import SimpleNamespace
import copy
import subprocess
import sys

import pytest
import torch
from torch import nn
from torch.fx import Proxy

from lightstream import prepare_streaming
from lightstream._tile_cache_store import TileCacheStore
from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
from lightstream.core.constructor import StreamingConstructor
from lightstream.core.defaults import production_registry


def _tiny_model(dtype=torch.float32):
    torch.manual_seed(7)
    return nn.Sequential(nn.Conv2d(3, 2, 3, padding=1)).to(dtype=dtype)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_normalized_tiled_forward_backward_preserves_input(dtype, tmp_path):
    model = _tiny_model(dtype)
    reference = copy.deepcopy(model)
    # Use the same stored precision as the public RGB options.
    mean = torch.tensor((0.3, 0.4, 0.5), device="cuda").view(3, 1, 1)
    std = torch.tensor((0.7, 0.8, 0.9), device="cuda").view(3, 1, 1)
    engine = prepare_streaming(model, tile_size=8, tile_cache_path=tmp_path / f"cache-{dtype}.pt",
                               mean=mean.clone(), std=std.clone(), verbose=False)
    image = torch.rand((1, 3, 16, 16), dtype=dtype, device="cuda")
    unchanged = image.clone()
    with torch.no_grad():
        output = engine(image)
    torch.testing.assert_close(image, unchanged, rtol=0, atol=0)
    assert output.shape == (1, 2, 16, 16) and output.dtype == dtype
    expected = reference((unchanged / 255.0 - mean.to(dtype)) / std.to(dtype))
    # FP32 retains the original bounds. FP64 only changes reduction order.
    tolerance = (2e-5, 2e-6) if dtype == torch.float32 else (1e-9, 1e-11)
    torch.testing.assert_close(output, expected, rtol=tolerance[0], atol=tolerance[1])
    grad = torch.randn_like(output)
    engine.backward(image, grad.clone())
    torch.testing.assert_close(image, unchanged, rtol=0, atol=0)
    expected.backward(grad)
    tolerance = (3e-5, 3e-6) if dtype == torch.float32 else (1e-9, 1e-11)
    for name, parameter in reference.named_parameters():
        observed = dict(model.named_parameters())[name].grad
        assert observed is not None and parameter.grad is not None
        torch.testing.assert_close(observed, parameter.grad, rtol=tolerance[0], atol=tolerance[1])


class SymbolicOnly(nn.Module):
    """Expose a transparent root with an explicitly registered private leaf."""

    def __init__(self):
        super().__init__()
        self.activation = nn.Identity()
        self.traces = 0

    def forward(self, image):
        if not isinstance(image, Proxy):
            raise AssertionError("real image probe during public setup")
        self.traces += 1
        return self.activation(image)


class PrivatePointwise(PointwiseGeometry):
    """Track propagation separately from resolving a fresh size provider."""

    version = 1

    def __init__(self, revision):
        super().__init__()
        self.revision = revision
        self.calls = 0

    def cache_fingerprint(self):
        return ("private-pointwise", self.revision)

    def forward(self, context):
        self.calls += 1
        return super().forward(context)


def _registry(revision):
    registry = production_registry()
    provider = PrivatePointwise(revision)
    registry.register_module(nn.Identity, geometry=provider, leaf=True,
                             module_configuration=lambda module: (), replace=True)
    return registry, provider


@pytest.fixture
def forbid_probes(monkeypatch):
    """Fail before any retired measurement, sampling or convolution forward."""
    from lightstream.core.engine.streaming_engine import StreamingEngine
    from lightstream.core.layers import StreamingConv2d

    def forbidden(*args, **kwargs):
        pytest.fail("real forward or measured setup during analytical preparation")

    assert not hasattr(StreamingEngine, "_measure_geometry")
    assert not hasattr(StreamingEngine, "_capture_public_output_spec")
    monkeypatch.setattr(nn.Conv2d, "forward", forbidden)
    monkeypatch.setattr(StreamingConv2d, "forward", forbidden)
    monkeypatch.setattr(nn.Identity, "forward", forbidden)


@pytest.mark.cpu_safe
def test_private_registry_cold_warm_stale_and_strict_constructor(tmp_path, forbid_probes):
    """Verify fresh local bindings, no warm generation and strict disk rejection."""
    path = tmp_path / "private.json"
    registry, provider = _registry(1)
    cold = prepare_streaming(lambda: SymbolicOnly(), tile_size=8, tile_cache_path=path, registry=registry)
    assert provider.calls > 0 and cold.analytical_plan.providers == (provider,)
    assert cold.geometry.tile_output_shapes == [(1, 3, 8, 8)]
    saved = cold.get_tile_cache()
    snapshot = path.read_bytes()
    registry, provider = _registry(1)
    warm_model = SymbolicOnly()
    warm = prepare_streaming(warm_model, tile_size=8, tile_cache_path=path, registry=registry,
                             cache_only=True)
    assert warm_model.traces > 0
    assert warm.analytical_plan.providers == (provider,)
    assert warm.get_tile_cache() == saved
    constructor = StreamingConstructor(SymbolicOnly(), 8, registry=registry,
                                       tile_cache=saved, cache_only=True)
    installed = constructor.prepare_streaming_model()
    assert installed.analytical_plan.providers == (provider,)
    assert installed.get_tile_cache() == saved
    assert provider.calls == 0
    assert path.read_bytes() == snapshot

    with pytest.raises(ValueError, match="cache required"):
        prepare_streaming(SymbolicOnly(), tile_size=8, tile_cache_path=tmp_path / "missing.json",
                          cache_only=True, registry=registry)
    with pytest.raises(ValueError, match="either"):
        prepare_streaming(SymbolicOnly(), tile_size=8, tile_cache_path=path,
                          tile_cache=saved, registry=registry)
    assert provider.calls == 0 and path.read_bytes() == snapshot

    changed, fresh = _registry(2)
    with pytest.raises(ValueError, match="fingerprint"):
        prepare_streaming(SymbolicOnly(), tile_size=8, tile_cache_path=path,
                          registry=changed, cache_only=True)
    with pytest.raises(ValueError, match="fingerprint"):
        StreamingConstructor(SymbolicOnly(), 8, registry=changed,
                             tile_cache=saved, cache_only=True).prepare_streaming_model()
    assert fresh.calls == 0 and path.read_bytes() == snapshot
    rebuilt = prepare_streaming(SymbolicOnly(), tile_size=8, tile_cache_path=path, registry=changed)
    assert fresh.calls > 0 and rebuilt.analytical_plan.providers == (fresh,)
    assert rebuilt.get_tile_cache()["fingerprint"] != saved["fingerprint"]
    assert path.read_bytes() != snapshot
    with pytest.raises(ValueError, match="fingerprint"):
        prepare_streaming(SymbolicOnly(), tile_size=8, tile_cache=saved, cache_only=True)


@pytest.mark.cpu_safe
def test_supplied_geometry_cache_and_direct_engine_checkpoint(tmp_path, forbid_probes):
    """Warm preparations must load strict checkpoints and reuse supplied plan data."""
    path = tmp_path / "saved.pt"
    generated = []
    options = dict(tile_size=8, mean=(0, 0, 0), std=(1, 1, 1), verbose=False,
                   before_streaming_init_callbacks=[lambda model: generated.append(True)])
    engine = prepare_streaming(_tiny_model(), tile_cache_path=path, **options)
    state = copy.deepcopy(engine.state_dict())
    restored = prepare_streaming(_tiny_model(), tile_cache_path=path, cache_only=True, **options)
    restored.load_state_dict(state, strict=True)
    cache = TileCacheStore(path, {}).load_analytical()
    assert cache == engine.get_tile_cache()
    original = copy.deepcopy(cache)
    supplied = prepare_streaming(_tiny_model(), tile_cache=cache, cache_only=True, **options)
    assert cache == original
    assert supplied.get_tile_cache() == cache and generated == [True]
    assert supplied.analytical_plan.output_sizes((16, 16)) == ((16, 16),)
    assert supplied.geometry.tile_output_shapes[0][1] == 2


@pytest.mark.cpu_safe
def test_invalid_supplied_cache_regenerates_analytically(forbid_probes):
    """An obsolete cache is rejected in strict mode and regenerated once otherwise."""
    generated = []
    legacy = {"engine_cache_version": 2, "net_stats": {}}
    snapshot = copy.deepcopy(legacy)
    options = dict(tile_size=8, tile_cache=legacy, mean=(0, 0, 0), std=(1, 1, 1),
                   verbose=False, before_streaming_init_callbacks=[lambda model: generated.append(True)])
    with pytest.raises(ValueError, match="Retired measured cache in cache-only mode"):
        prepare_streaming(_tiny_model(), cache_only=True, **options)
    assert generated == []
    engine = prepare_streaming(_tiny_model(), **options)
    assert generated == [True] and legacy == snapshot
    assert engine.get_tile_cache() != legacy
    assert engine.analytical_plan.output_sizes((8, 8)) == ((8, 8),)
    assert engine.geometry.tile_output_shapes[0][1] == 2


@pytest.mark.cuda
@pytest.mark.parametrize("extent", [8, 16])
def test_prepared_cache_cuda_output_shape(tmp_path, extent):
    """Retain real output checks for stale and supplied caches on CUDA only."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for cache prediction")
    options = dict(tile_size=8, normalize_on_gpu=False, verbose=False)
    if extent == 16:
        path = tmp_path / "saved.json"
        saved = prepare_streaming(_tiny_model(torch.float64).cuda(), tile_cache_path=path, **options)
        cache = saved.get_tile_cache()
    else:
        cache = {"engine_cache_version": 2, "net_stats": {}}
    engine = prepare_streaming(_tiny_model(torch.float64).cuda(), tile_cache=cache,
                               cache_only=extent == 16, **options)
    assert engine.device.type == "cuda"
    image = torch.rand((1, 3, extent, extent), device="cuda", dtype=torch.float64)
    with torch.inference_mode():
        assert engine(image).shape == (1, 2, extent, extent)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype,precision", [(torch.float32, "32-true"), (torch.float64, "64-true")])
def test_lightning_precision_hook_keeps_engine_dtype(dtype, precision, tmp_path):
    from lightstream.pl import LightningStreamingModule
    adapter = LightningStreamingModule(engine_factory=lambda: prepare_streaming(
        _tiny_model(dtype), tile_size=8, tile_cache_path=tmp_path / f"dtype-{precision}.pt",
        mean=(0, 0, 0), std=(1, 1, 1), verbose=False))
    adapter.setup("predict")
    adapter.cuda()
    adapter._trainer = SimpleNamespace(precision=precision)
    adapter.on_predict_start()
    assert adapter.stream_network.device.type == "cuda"
    assert adapter.stream_network.mean.is_cuda and adapter.stream_network.std.is_cuda
    assert adapter.stream_network.dtype == dtype
    engine = adapter.stream_network
    adapter.setup("validate")
    assert adapter.stream_network is engine


@pytest.mark.cpu_safe
def test_named_factory_lightning_strict_failure_then_retry(tmp_path, monkeypatch, forbid_probes):
    """Keep the real public factory and setup path, replacing only the weight builder."""
    from lightstream.models import streaming_resnet18
    from lightstream.models.resnet import factories
    from lightstream.pl import LightningStreamingModule

    builds = []

    def symbolic_backbone(**kwargs):
        assert kwargs["weights"] is None
        builds.append(kwargs)
        return SimpleNamespace(
            conv1=SymbolicOnly(), bn1=nn.Identity(), relu=nn.Identity(), maxpool=nn.Identity(),
            layer1=nn.Identity(), layer2=nn.Identity(), layer3=nn.Identity(), layer4=nn.Identity(),
        )

    monkeypatch.setattr(factories, "resnet18", symbolic_backbone)
    path = tmp_path / "factory.json"
    registry, cold = _registry(1)
    options = dict(tile_size=8, tile_cache_path=path, verbose=False)
    first = streaming_resnet18(registry=registry, **options)
    assert cold.calls > 0
    original = path.read_bytes()
    incompatible, stale = _registry(2)
    current, fresh = _registry(1)
    choices = iter((incompatible, current))
    adapter = LightningStreamingModule(engine_factory=lambda: streaming_resnet18(
        registry=next(choices), cache_only=True, **options,
    ))
    assert len(builds) == 1
    with pytest.raises(ValueError, match="fingerprint"):
        adapter.setup("fit")
    assert adapter.tile_size is None and stale.calls == 0
    with pytest.raises(RuntimeError, match="setup"):
        _ = adapter.stream_network
    adapter.setup("fit")
    adapter.setup("test")
    assert len(builds) == 3 and adapter.tile_size == 8
    assert fresh.calls == 0 and path.read_bytes() == original
    engine = adapter.stream_network
    assert engine.get_tile_cache() == first.get_tile_cache()
    assert all(provider is fresh for provider in engine.analytical_plan.providers)
    assert len(engine.analytical_plan.providers) == 8


@pytest.mark.cpu_safe
def test_streaming_and_lightning_imports_are_lazy_and_legacy_api_is_gone():
    script = r"""
import sys
import lightstream
assert "lightning" not in sys.modules
from lightstream import prepare_streaming
assert "lightning" not in sys.modules
assert not hasattr(lightstream, "StreamingModule")
assert not hasattr(lightstream, "ImageNetClassifier")
from lightstream.pl import StreamingClassifier, LightningStreamingModule
assert lightstream.StreamingClassifier is StreamingClassifier
assert lightstream.LightningStreamingModule is LightningStreamingModule
assert callable(StreamingClassifier) and callable(LightningStreamingModule)
assert not hasattr(__import__("lightstream.pl", fromlist=["ImageNetClassifier"]), "ImageNetClassifier")
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)
