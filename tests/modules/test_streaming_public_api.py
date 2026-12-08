from types import SimpleNamespace
import copy
import subprocess
import sys

import pytest
import torch
from torch import nn

from lightstream import prepare_streaming


def _tiny_model(dtype=torch.float32):
    torch.manual_seed(7)
    return nn.Sequential(nn.Conv2d(3, 2, 3, padding=1)).to(dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_normalized_tiled_forward_backward_preserves_input(dtype, tmp_path):
    model = _tiny_model(dtype)
    reference = copy.deepcopy(model)
    mean = torch.tensor((0.3, 0.4, 0.5), dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor((0.7, 0.8, 0.9), dtype=dtype).view(1, 3, 1, 1)
    engine = prepare_streaming(model, tile_size=8, tile_cache_path=tmp_path / f"cache-{dtype}.pt",
                               mean=tuple(mean.flatten().tolist()), std=tuple(std.flatten().tolist()),
                               verbose=False)
    image = torch.rand((1, 3, 16, 16), dtype=dtype)
    unchanged = image.clone()
    output = engine(image)
    torch.testing.assert_close(image, unchanged, rtol=0, atol=0)
    assert output.shape == (1, 2, 16, 16) and output.dtype == dtype
    expected = reference((image / 255.0 - engine.mean.to(dtype)) / engine.std.to(dtype))
    torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-6)
    grad = torch.randn_like(output)
    engine.backward(image, grad)
    torch.testing.assert_close(image, unchanged, rtol=0, atol=0)
    (reference((image / 255.0 - engine.mean.to(dtype)) / engine.std.to(dtype)) * grad).sum().backward()
    torch.testing.assert_close(model[0].weight.grad, reference[0].weight.grad, rtol=3e-5, atol=3e-6)


def test_supplied_geometry_cache_and_direct_engine_checkpoint(tmp_path, monkeypatch):
    from lightstream.core.engine.model_configuration import ModelConfigurationMixin
    path = tmp_path / "saved.pt"
    engine = prepare_streaming(_tiny_model(), tile_size=8, tile_cache_path=path,
                               mean=(0, 0, 0), std=(1, 1, 1), verbose=False)
    state = copy.deepcopy(engine.state_dict())
    restored = prepare_streaming(_tiny_model(), tile_size=8, tile_cache_path=path,
                                 mean=(0, 0, 0), std=(1, 1, 1), verbose=False)
    restored.load_state_dict(state, strict=True)
    cache = torch.load(path, map_location="cpu", weights_only=False)
    cache.pop("tile_cache_metadata")
    measured = []
    original = ModelConfigurationMixin._measure_geometry
    def count_measure(instance):
        measured.append(True)
        return original(instance)
    monkeypatch.setattr(ModelConfigurationMixin, "_measure_geometry", count_measure)
    supplied = prepare_streaming(_tiny_model(), tile_size=8, tile_cache=cache,
                                 mean=(0, 0, 0), std=(1, 1, 1), verbose=False)
    assert supplied(torch.rand((1, 3, 16, 16))).shape == (1, 2, 16, 16)
    assert measured == []


def test_invalid_supplied_cache_remeasures_geometry(monkeypatch):
    from lightstream.core.engine.model_configuration import ModelConfigurationMixin
    measured = []
    original = ModelConfigurationMixin._measure_geometry
    def count_measure(instance):
        measured.append(True)
        return original(instance)
    monkeypatch.setattr(ModelConfigurationMixin, "_measure_geometry", count_measure)
    engine = prepare_streaming(_tiny_model(), tile_size=8,
                               tile_cache={"engine_cache_version": 2, "net_stats": {}},
                               mean=(0, 0, 0), std=(1, 1, 1), verbose=False)
    assert engine(torch.rand((1, 3, 8, 8))).shape == (1, 2, 8, 8)
    assert measured == [True]


@pytest.mark.parametrize("dtype,precision", [(torch.float32, "32-true"), (torch.float64, "64-true")])
def test_lightning_precision_hook_keeps_engine_dtype(dtype, precision, tmp_path):
    from lightstream.pl import LightningStreamingModule
    adapter = LightningStreamingModule(engine_factory=lambda: prepare_streaming(
        _tiny_model(dtype), tile_size=8, tile_cache_path=tmp_path / f"dtype-{precision}.pt",
        mean=(0, 0, 0), std=(1, 1, 1), verbose=False))
    adapter.setup("predict")
    adapter._trainer = SimpleNamespace(precision=precision)
    adapter._prepare_start_for_streaming()
    assert adapter.stream_network.dtype == dtype
    engine = adapter.stream_network
    adapter.setup("validate")
    assert adapter.stream_network is engine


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
assert callable(StreamingClassifier) and callable(LightningStreamingModule)
assert not hasattr(__import__("lightstream.pl", fromlist=["ImageNetClassifier"]), "ImageNetClassifier")
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)
