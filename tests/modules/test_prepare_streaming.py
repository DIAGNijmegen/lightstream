"""Direct engine preparation, factory recipes and cache compatibility."""
import copy

import pytest
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.engine.streaming_engine import StreamingEngine


@pytest.fixture(autouse=True)
def require_device(request):
    """Stop real-model selectors before constructing a network on a CPU-only host."""
    if request.node.get_closest_marker("cuda") and not torch.cuda.is_available():
        pytest.fail("CUDA is required for public engine and factory checks")


def backbone(kernel=3):
    return nn.Sequential(nn.Conv2d(3, 2, kernel, padding=kernel // 2))


@pytest.mark.cuda
def test_direct_engine_forward_backward_matches_reference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(7)
    model = backbone().double().cuda().eval()
    reference = copy.deepcopy(model)
    engine = prepare_streaming(model, tile_size=8, verbose=False,
                               normalize_on_gpu=False)
    assert isinstance(engine, StreamingEngine)
    assert not list(tmp_path.iterdir())
    image = torch.rand(1, 3, 16, 16, device="cuda", dtype=torch.float64)
    with torch.no_grad():
        result = engine(image)
    expected = reference(image)
    torch.testing.assert_close(result, expected, rtol=1e-9, atol=1e-11)
    gradient = torch.rand_like(result)
    engine.backward(image, gradient.clone())
    expected.backward(gradient)
    for name, parameter in reference.named_parameters():
        observed = dict(model.named_parameters())[name].grad
        assert observed is not None and parameter.grad is not None
        torch.testing.assert_close(observed, parameter.grad, rtol=1e-9, atol=1e-11)


@pytest.mark.cpu_safe
def test_geometry_fingerprint_regenerates_changed_kernel(tmp_path, monkeypatch):
    """Only a genuinely new window should request analytical generation."""
    from lightstream._tile_cache_store import TileCacheStore

    def forbidden(*args, **kwargs):
        raise AssertionError("tensor probe during geometry preparation")

    assert not hasattr(StreamingEngine, "_measure_geometry")
    assert not hasattr(StreamingEngine, "_capture_public_output_spec")
    monkeypatch.setattr(nn.Conv2d, "forward", forbidden)
    path = tmp_path / "geometry.pt"
    generated = []

    def prepare(kernel):
        return prepare_streaming(
            backbone(kernel), tile_size=8, tile_cache_path=path, verbose=False,
            before_streaming_init_callbacks=[lambda model: generated.append(model[0].kernel_size)],
        )

    cold = prepare(3)
    assert generated == [(3, 3)]
    before = path.read_bytes()
    warm = prepare(3)
    assert warm.analytical_cache == cold.analytical_cache
    assert path.read_bytes() == before and generated == [(3, 3)]
    stale = prepare(1)
    assert generated == [(3, 3), (1, 1)]
    assert stale.analytical_cache["fingerprint"] != cold.analytical_cache["fingerprint"]
    assert stale.analytical_plan.geometry.safe_step == (8, 8)
    assert cold.analytical_plan.geometry.safe_step == (6, 6)
    assert TileCacheStore(path, {}).load_analytical() == stale.get_tile_cache()


@pytest.mark.cuda
def test_direct_engine_checkpoint_and_lightning_engine_factory(tmp_path):
    from lightstream.pl import LightningStreamingModule
    engine = prepare_streaming(backbone().double().cuda().eval(), tile_size=8, tile_cache_path=tmp_path / "a.pt", verbose=False)
    state = engine.state_dict()
    restored = prepare_streaming(backbone().double().cuda().eval(), tile_size=8, tile_cache_path=tmp_path / "a.pt", verbose=False)
    restored.load_state_dict(state, strict=True)
    for key, tensor in restored.state_dict().items():
        torch.testing.assert_close(tensor, state[key], rtol=0, atol=0)
    adapter = LightningStreamingModule(engine_factory=lambda: prepare_streaming(
        backbone().double().cuda().eval(), tile_size=8, verbose=False))
    assert adapter.tile_size is None
    with pytest.raises(RuntimeError, match="setup"):
        _ = adapter.stream_network
    adapter.setup("fit")
    engine = adapter.stream_network
    assert engine.device.type == "cuda"
    adapter.setup("validate")
    assert adapter.stream_network is engine
    assert adapter.tile_size == 8


@pytest.mark.parametrize("variant", ["18", "34", "50"])
@pytest.mark.cpu_safe
def test_resnet_factory_forwards_weights_options_and_keeps_batch_norm(monkeypatch, variant):
    from lightstream.models.resnet import factories
    captured = {}
    def builder(**kwargs):
        captured["kwargs"] = kwargs
        return object()
    monkeypatch.setattr(factories, "resnet" + variant, builder)
    monkeypatch.setattr(factories, "split_resnet", lambda model: model)
    def prepare(factory, **options):
        captured["model"] = factory()
        captured["options"] = options
        return "engine"
    monkeypatch.setattr(factories, "prepare_streaming", prepare)
    weights = getattr(factories, "ResNet" + variant + "_Weights").DEFAULT
    factory = getattr(factories, "streaming_resnet" + variant)
    result = factory(tile_size=32, weights=weights, progress=False,
                     model_kwargs={"num_classes": 2}, add_keep_modules=None)
    assert result == "engine"
    assert captured["kwargs"] == {"weights": weights, "progress": False, "num_classes": 2}
    assert nn.BatchNorm2d in captured["options"]["add_keep_modules"]


@pytest.mark.cpu_safe
def test_gamma_factory_keeps_family_and_user_callbacks(monkeypatch):
    from lightstream.models.inceptionnext import factories
    captured = {}
    def prepare(build, **options):
        assert callable(build)
        captured.update(options)
        return "deferred"

    monkeypatch.setattr(factories, "prepare_streaming", prepare)
    callback = lambda model: None
    factories.streaming_inceptionnext_atto(tile_size=16, before_streaming_init_callbacks=[callback])
    assert captured["before_streaming_init_callbacks"] == [factories._set_layer_gamma, callback]


@pytest.mark.cpu_safe
def test_nat_factory_accepts_zero_rates_and_in_memory_cache(monkeypatch):
    """Check option forwarding against a stub builder without loading the attention backend."""
    from lightstream.models.nat import factories
    captured = {}
    def prepare(build, **options):
        captured.update(options)
        return build()
    def builder(**kwargs):
        captured["kwargs"] = kwargs
        return object()
    monkeypatch.setattr(factories, "prepare_streaming", prepare)
    monkeypatch.setattr(factories.models, "nchw_nat_nano", builder)
    cache = {"example": True}
    factories.streaming_nat_nano(tile_size=16, tile_cache=cache,
                                  model_kwargs={"drop_rate": 0, "attn_drop_rate": 0, "drop_path_rate": 0})
    assert captured["kwargs"] == {"pretrained": False}
    assert captured["tile_cache"] is cache
    with pytest.raises(ValueError, match="stochastic"):
        factories.streaming_nat_nano(tile_size=16, model_kwargs={"drop_rate": 0.1})


@pytest.mark.cuda
def test_custom_family_factories_use_existing_recipes(monkeypatch):
    from lightstream.models.segment import factories as wss_factories
    from lightstream.models.sshr import factories as sshr_factories
    from lightstream.models.testnet import factories as testnet_factories
    import lightstream.models.segment.model as segment
    import lightstream.models.sshr.model as sshr
    captures = []
    def fake_prepare(build, tile_size, **options):
        model = build()
        captures.append((model, tile_size, options))
        return model
    def wss(**kwargs):
        model = nn.Identity()
        model.recipe = kwargs
        return model
    def sshr_builder(**kwargs):
        model = nn.Identity()
        model.recipe = kwargs
        return model
    for factories in (wss_factories, sshr_factories, testnet_factories):
        monkeypatch.setattr(factories, "prepare_streaming", fake_prepare)
    monkeypatch.setattr(segment, "WSS", wss)
    monkeypatch.setattr(sshr, "SSHR", sshr_builder)
    wss_model = wss_factories.streaming_wss(encoder="resnet18", tile_size=16, weights=None)
    sshr_model = sshr_factories.streaming_sshr(encoder="resnet34", tile_size=24, weights=None)
    assert wss_model.recipe["encoder"] == "resnet18"
    assert sshr_model.recipe["encoder"] == "resnet34"
    assert all(nn.BatchNorm2d in options["add_keep_modules"] for _, _, options in captures)
    assert testnet_factories.streaming_testnet(tile_size=32) is not None
    assert testnet_factories.streaming_testnet_segment(tile_size=32) is not None


@pytest.mark.cpu_safe
def test_every_named_factory_is_lazy_and_exposed_from_family():
    import lightstream.models as models
    import importlib
    for name in models.__all__:
        factory = getattr(models, name)
        assert callable(factory), name
        if name.startswith("streaming_resnet"):
            family = "resnet"
        elif name.startswith("streaming_convnext_"):
            family = "convnext"
        elif name.startswith("streaming_inceptionnext_"):
            family = "inceptionnext"
        elif name.startswith("streaming_nat_"):
            family = "nat"
        elif name.startswith("streaming_testnet"):
            family = "testnet"
        elif name == "streaming_wss":
            family = "segment"
        else:
            family = "sshr"
        assert getattr(importlib.import_module("lightstream.models." + family), name) is factory


@pytest.mark.cpu_safe
def test_plot_does_not_mutate_constant_negative_image():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lightstream.visualization import plot
    image = torch.full((3, 4, 4), -2.0)
    original = image.clone()
    figures = set(plt.get_fignums())
    try:
        plot([image])
        torch.testing.assert_close(image, original)
    finally:
        for number in set(plt.get_fignums()) - figures:
            plt.close(number)


@pytest.mark.cuda
def test_cache_miss_runs_callbacks_and_restores_weights_then_hit_skips_callbacks(tmp_path):
    class GammaModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 2, 1)
            self.gamma = nn.Parameter(torch.tensor(0.25))
        def forward(self, image):
            return self.conv(image) * self.gamma

    from lightstream.models.inceptionnext.factories import _set_layer_gamma
    events = []
    def before(model):
        events.append("before")
        _set_layer_gamma(model)
        assert model.gamma.item() == 1.0
    def after(model):
        events.append("after")
        assert model.gamma.item() == 0.25
    path = tmp_path / "callback-cache.pt"
    model = GammaModel()
    original = {key: value.clone() for key, value in model.state_dict().items()}
    prepare_streaming(model, tile_size=8, tile_cache_path=path, verbose=False,
                      before_streaming_init_callbacks=[before],
                      after_streaming_init_callbacks=[after])
    assert events == ["before", "after"]
    for key, value in original.items():
        torch.testing.assert_close(model.state_dict()[key], value)
    events.clear()
    prepare_streaming(GammaModel(), tile_size=8, tile_cache_path=path, verbose=False,
                      before_streaming_init_callbacks=[before],
                      after_streaming_init_callbacks=[after])
    assert events == []


@pytest.mark.parametrize("family", ["resnet", "convnext", "inceptionnext"])
@pytest.mark.cuda
def test_standard_factory_extracts_complete_spatial_backbone(monkeypatch, family):
    import importlib
    factories = importlib.import_module(f"lightstream.models.{family}.factories")
    captured = {}
    def prepare(build, **options):
        captured["backbone"] = build()
        return captured["backbone"]
    monkeypatch.setattr(factories, "prepare_streaming", prepare)
    if family == "resnet":
        from torchvision.models import resnet18
        model = resnet18(weights=None)
        monkeypatch.setattr(factories, "resnet18", lambda **kwargs: model)
        factory = factories.streaming_resnet18
    else:
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.stem = nn.Identity()
                self.stages = nn.Sequential(*[nn.Identity() for _ in range(4)])
                self.head = nn.Linear(1, 1)
        model = Toy()
        name = family + "_atto"
        monkeypatch.setattr(factories.models, name, lambda **kwargs: model)
        factory = getattr(factories, "streaming_" + name)
    result = factory(tile_size=32)
    if family == "resnet":
        assert len(result) == 8 and result[-1] is model.layer4
        assert model.fc not in list(result.modules())
    else:
        assert len(result[1]) == 4 and result[1][-1] is model.stages[-1]
        assert model.head not in list(result.modules())


@pytest.mark.cuda
def test_wss_has_three_encoder_stages_and_returns_four_outputs():
    from lightstream.models.segment.model import WSS
    model = WSS("resnet18", weights=None).double().cuda().eval()
    with torch.no_grad():
        image = torch.randn(1, 3, 64, 64, device="cuda", dtype=torch.float64)
        outputs = model(image)
        assert len(model.backbone(image)) == 3
    assert len(outputs) == 4


@pytest.mark.cuda
def test_sshr_encoder_retains_four_stages():
    from lightstream.models.sshr.model import SSHR
    model = SSHR("resnet18", weights=None).double().cuda().eval()
    with torch.no_grad():
        features = model.encoder(torch.randn(1, 3, 64, 64, device="cuda", dtype=torch.float64))
    assert len(features) == 4
