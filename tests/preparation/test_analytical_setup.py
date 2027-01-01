"""Symbolic preparation orchestration without model forward execution."""

import pytest
from torch import nn

from lightstream._streaming_setup import _prepare_analytical
from lightstream.core.engine.streaming_engine import StreamingEngine

pytestmark = pytest.mark.cpu_safe


class SymbolicOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Identity()

    def forward(self, image):
        from torch.fx import Proxy
        if not isinstance(image, Proxy):
            raise AssertionError("tensor forward forbidden")
        return self.layer(image)


def test_cold_warm_and_stale_callbacks_without_tensor_forward(monkeypatch, tmp_path):
    events = []
    class Engine:
        def __init__(self, trace, bound, cache):
            self.analytical_trace = trace
            self.analytical_plan = bound
            self.analytical_cache = cache
        def restore_analytical(self):
            events.append("restore")
    def install(cls, model, tile, trace, bound, cache, **options):
        events.append("install")
        return Engine(trace, bound, cache)
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    model = SymbolicOnly()
    options = {"before_streaming_init_callbacks": [lambda model: events.append("before")],
               "after_streaming_init_callbacks": [lambda model: events.append("after")]}
    path = tmp_path / "plan.json"
    first = _prepare_analytical(model, 4, path, constructor_options=options)
    assert events == ["before", "after", "install"]
    events.clear()
    second = _prepare_analytical(model, 4, path, constructor_options=options)
    assert events == ["install"]
    assert second.analytical_plan.geometry == first.analytical_plan.geometry
    events.clear()
    _prepare_analytical(model, 5, path, constructor_options=options)
    assert events == ["before", "after", "install"]


def test_strict_missing_and_exclusive_inputs_fail(tmp_path):
    model = SymbolicOnly()
    with pytest.raises(ValueError, match="cache required"):
        _prepare_analytical(model, 4, cache_only=True)
    with pytest.raises(ValueError, match="either"):
        _prepare_analytical(model, 4, tmp_path / "plan", supplied_cache={})


def test_before_callback_graph_change_restores_registration():
    model = SymbolicOnly()
    original = model.layer
    def change(module):
        module.layer = nn.ReLU()
    with pytest.raises(ValueError, match="callbacks changed"):
        _prepare_analytical(model, 4, constructor_options={"before_streaming_init_callbacks": [change]})
    assert model.layer is original

def test_warm_hit_skips_generation_and_callbacks(monkeypatch, tmp_path):
    from lightstream.core.analytical_geometry import cache as cache_module
    class Engine:
        def restore_analytical(self):
            pass
    def install(cls, model, tile, trace, bound, cache, **options):
        return Engine()
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    model = SymbolicOnly()
    path = tmp_path / "plan.json"
    _prepare_analytical(model, 4, path)
    def forbidden(*args, **kwargs):
        raise AssertionError("warm hit regenerated geometry")
    monkeypatch.setattr(cache_module, "encode_analytical_cache", forbidden)
    _prepare_analytical(model, 4, path, constructor_options={
        "before_streaming_init_callbacks": [forbidden],
        "after_streaming_init_callbacks": [forbidden],
    })


def test_install_failure_does_not_publish_or_retry(monkeypatch, tmp_path):
    model = SymbolicOnly()
    original = model.layer
    calls = []
    def fail(cls, model, tile, trace, bound, cache, **options):
        calls.append("install")
        raise RuntimeError("installation failed")
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(fail), raising=False)
    path = tmp_path / "plan.json"
    with pytest.raises(RuntimeError, match="installation failed"):
        _prepare_analytical(model, 4, path)
    assert calls == ["install"] and model.layer is original and not path.exists()


def test_unsupported_trace_fails_without_install(monkeypatch):
    model = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)))
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected installation")
    monkeypatch.setattr(StreamingEngine, "from_analytical", forbidden, raising=False)
    with pytest.raises(ValueError, match="Unsupported FX node"):
        _prepare_analytical(model, 4)


def test_callback_state_restored_before_after_and_on_callback_failure(monkeypatch):
    import torch
    model = SymbolicOnly()
    model.register_buffer("marker", torch.tensor([3.0]))
    observed = []
    class Engine:
        def restore_analytical(self):
            pass
    def install(cls, model, tile, trace, bound, cache, **options):
        return Engine()
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    def before(module):
        module.marker.fill_(9)
    def after(module):
        observed.append(module.marker.item())
    _prepare_analytical(model, 4, constructor_options={
        "before_streaming_init_callbacks": [before], "after_streaming_init_callbacks": [after]})
    assert observed == [3.0]
    def fail(module):
        module.marker.fill_(8)
        raise RuntimeError("callback failure")
    with pytest.raises(RuntimeError, match="callback failure"):
        _prepare_analytical(model, 4, constructor_options={"before_streaming_init_callbacks": [fail]})
    assert model.marker.item() == 3.0


def test_publish_failure_restores_engine_and_never_retries(monkeypatch, tmp_path):
    from lightstream._tile_cache_store import TileCacheStore
    events = []
    class Engine:
        def restore_analytical(self):
            events.append("restore")
    def install(cls, model, tile, trace, bound, cache, **options):
        events.append("install")
        return Engine()
    def fail(self, cache):
        raise OSError("publication failed")
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    monkeypatch.setattr(TileCacheStore, "save_analytical", fail)
    with pytest.raises(OSError, match="publication failed"):
        _prepare_analytical(SymbolicOnly(), 4, tmp_path / "plan")
    assert events == ["install", "restore"]


def test_explicit_registry_and_retired_keep_options(monkeypatch):
    from lightstream.core.defaults import production_registry
    class Engine:
        def restore_analytical(self):
            pass
    def install(cls, model, tile, trace, bound, cache, **options):
        return Engine()
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    assert isinstance(_prepare_analytical(SymbolicOnly(), 4, registry=production_registry()), Engine)
    from lightstream.core.constructor import StreamingConstructor
    for value in (None, [], [nn.Identity]):
        with pytest.raises(ValueError, match="add_keep_modules has been retired"):
            _prepare_analytical(SymbolicOnly(), 4, constructor_options={"add_keep_modules": value})
    with pytest.raises(TypeError, match="add_keep_modules"):
        StreamingConstructor(SymbolicOnly(), 4, add_keep_modules=[])
    with pytest.raises(TypeError, match="positional"):
        StreamingConstructor(SymbolicOnly(), 4, True, False, False, False, False,
                             True, True, None, None, None, [nn.Identity])
    assert not hasattr(StreamingConstructor, "add_modules_to_keep")


def test_public_and_constructor_private_registry_delegate(monkeypatch):
    from lightstream.core.constructor import StreamingConstructor
    from lightstream.core.defaults import production_registry
    from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
    from lightstream.streaming import prepare_streaming

    class CustomProvider(PointwiseGeometry):
        version = 1
        def cache_fingerprint(self):
            return ("private",)

    registry = production_registry()
    registry.register_module(nn.Identity, geometry=CustomProvider(), leaf=True,
                             module_configuration=lambda module: (), replace=True)
    captured = []
    class Engine:
        def restore_analytical(self):
            pass
    def install(cls, model, tile, trace, bound, cache, **options):
        captured.append(trace.calls[0].registration.geometry)
        return Engine()
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    constructor = StreamingConstructor(SymbolicOnly(), 4, registry=registry)
    assert isinstance(constructor.create_streaming_model(), Engine)
    assert isinstance(constructor.prepare_streaming_model(), Engine)
    assert isinstance(captured[0], CustomProvider)
    assert isinstance(prepare_streaming(SymbolicOnly(), tile_size=4, registry=registry), Engine)
    assert all(isinstance(provider, CustomProvider) for provider in captured)


def test_before_callback_failure_restores_mode_registration_and_hooks():
    model = SymbolicOnly()
    child = model.layer
    handle = child.register_forward_hook(lambda module, args, output: None)
    original_hooks = child._forward_hooks
    def change(module):
        module.eval()
        module.layer = nn.ReLU()
        child.register_forward_hook(lambda module, args, output: None)
        raise RuntimeError("callback failure")
    with pytest.raises(RuntimeError, match="callback failure"):
        _prepare_analytical(model, 4, constructor_options={"before_streaming_init_callbacks": [change]})
    assert model.training and model.layer is child and child.training
    assert child._forward_hooks is original_hooks and len(child._forward_hooks) == 1
    handle.remove()


def test_private_registry_change_rejects_stale_supplied_cache_without_mutation(monkeypatch):
    import copy
    from lightstream.core.defaults import production_registry
    from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry

    class CustomProvider(PointwiseGeometry):
        version = 1
        def __init__(self, value):
            super().__init__()
            self.value = value
        def cache_fingerprint(self):
            return (self.value,)

    def registry(value):
        result = production_registry()
        result.register_module(nn.Identity, geometry=CustomProvider(value), leaf=True,
                               module_configuration=lambda module: (), replace=True)
        return result
    class Engine:
        def __init__(self, cache):
            self.analytical_cache = cache
        def restore_analytical(self):
            pass
    def install(cls, model, tile, trace, bound, cache, **options):
        return Engine(cache)
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    model = SymbolicOnly()
    saved = _prepare_analytical(model, 4, registry=registry("one")).analytical_cache
    original = copy.deepcopy(saved)
    with pytest.raises(ValueError, match="fingerprint"):
        _prepare_analytical(model, 4, supplied_cache=saved, registry=registry("two"), cache_only=True)
    assert saved == original


def test_callback_free_cold_keeps_parameter_version_and_storage(monkeypatch):
    import torch
    class Engine:
        def restore_analytical(self):
            pass
    def install(cls, model, tile, trace, bound, cache, **options):
        return Engine()
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    model = SymbolicOnly()
    model.register_parameter("extra", nn.Parameter(torch.ones(1)))
    parameter = model.extra
    version, storage = parameter._version, parameter.untyped_storage().data_ptr()
    _prepare_analytical(model, 4)
    assert model.extra is parameter and parameter._version == version
    assert parameter.untyped_storage().data_ptr() == storage


@pytest.mark.parametrize("fail", [False, True])
def test_before_callback_restores_dtype_grad_storage_and_flags(monkeypatch, fail):
    import torch
    class Engine:
        def restore_analytical(self):
            pass
    def install(cls, model, tile, trace, bound, cache, **options):
        return Engine()
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    model = SymbolicOnly()
    model.register_parameter("extra", nn.Parameter(torch.ones(2)))
    parameter = model.extra
    gradient = torch.ones_like(parameter)
    parameter.grad = gradient
    storage = parameter.untyped_storage().data_ptr()
    gradient_storage = gradient.untyped_storage().data_ptr()
    observed = []
    def before(module):
        module.requires_grad_(False)
        module.double()
        if fail:
            raise RuntimeError("before failed")
    def after(module):
        observed.append((module.extra.dtype, module.extra.requires_grad, module.extra.grad is gradient))
    options = {"before_streaming_init_callbacks": [before], "after_streaming_init_callbacks": [after]}
    if fail:
        with pytest.raises(RuntimeError, match="before failed"):
            _prepare_analytical(model, 4, constructor_options=options)
    else:
        _prepare_analytical(model, 4, constructor_options=options)
        assert observed == [(torch.float32, True, True)]
    assert model.extra is parameter and parameter.dtype == torch.float32 and parameter.requires_grad
    assert parameter.grad is gradient
    assert parameter.untyped_storage().data_ptr() == storage
    assert gradient.untyped_storage().data_ptr() == gradient_storage


def test_constructor_registry_and_placement_do_not_move_model(monkeypatch, capsys):
    from lightstream.core.constructor import StreamingConstructor
    from lightstream.core.defaults import production_registry
    from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry

    registry = production_registry()
    provider = PointwiseGeometry()
    registry.register_module(nn.Identity, geometry=provider, leaf=True, replace=True)
    model = SymbolicOnly()
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected device move")
    monkeypatch.setattr(model, "to", forbidden)
    captured = []
    verbose_options = []
    class Engine:
        def __init__(self, bound):
            self.analytical_plan = bound
        def restore_analytical(self):
            pass
    def install(cls, model, tile, trace, bound, cache, **options):
        captured.append(trace.calls[0].registration)
        verbose_options.append(options["verbose"])
        return Engine(bound)
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install), raising=False)
    constructor = StreamingConstructor(model, 4, registry=registry)
    assert isinstance(constructor.prepare_streaming_model(), Engine)
    assert capsys.readouterr().out.count("Analytical tile plan: generated.") == 1
    quiet = StreamingConstructor(SymbolicOnly(), 4, registry=registry, verbose=False)
    assert isinstance(quiet.prepare_streaming_model(), Engine)
    assert capsys.readouterr().out == ""
    assert verbose_options == [True, False]
    assert captured[0].leaf and captured[0].geometry is provider
    assert registry.resolve_module(nn.Identity).leaf
    with pytest.raises(ValueError, match="CUDA-placed model"):
        StreamingConstructor(model, 4, statistics_on_cpu=False, registry=registry).prepare_streaming_model()


def test_distributed_policy_mismatch_fails_before_preparation(monkeypatch):
    import torch
    from lightstream import _streaming_setup
    distributed = torch.distributed
    monkeypatch.setattr(distributed, "is_available", lambda: True)
    monkeypatch.setattr(distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(distributed, "get_rank", lambda: 0)
    def gather(output, local):
        descriptor, error = local
        output[:] = [local, ((True,) + descriptor[1:], error)]
    monkeypatch.setattr(distributed, "all_gather_object", gather)
    def forbidden(*args, **kwargs):
        raise AssertionError("preparation must not start")
    monkeypatch.setattr(_streaming_setup, "_prepare_analytical", forbidden)
    with pytest.raises(RuntimeError, match="cache policy/source/tile/path or supplied plan differs"):
        _streaming_setup.prepare(SymbolicOnly(), 4, None, None, {"cache_only": False})


def test_rank_failure_formatter_handles_broken_message():
    from lightstream._streaming_setup import _rank_error
    class BrokenError(Exception):
        def __str__(self):
            raise RuntimeError("broken message")
    assert _rank_error(1, "preparation", BrokenError()) == (
        "Rank 1 preparation: BrokenError: <message unavailable>"
    )


@pytest.mark.parametrize("strict", [False, True])
def test_distributed_retired_tensor_cache_preflight(monkeypatch, strict):
    import torch
    from lightstream import _streaming_setup
    distributed = torch.distributed
    monkeypatch.setattr(distributed, "is_available", lambda: True)
    monkeypatch.setattr(distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(distributed, "get_rank", lambda: 0)
    records = []
    def gather(output, local):
        records.append(local)
        output[:] = [local, local]
    monkeypatch.setattr(distributed, "all_gather_object", gather)
    monkeypatch.setattr(distributed, "broadcast_object_list", lambda message, src: None)
    supplied = {"engine_cache_version": 1, "old_tensor": torch.tensor([2, 3])}
    original_tensor = supplied["old_tensor"]
    events = []
    commits = []
    class Policy:
        def commit(self):
            commits.append((list(events), len(records)))
    class Engine:
        _batch_norm_policy = Policy()
        analytical_cache = {"schema": 1}
        _analytical_cache_generated = True
        def restore_analytical(self):
            events.append("restore")
    def prepare(model, tile, cache_path, cache, **kwargs):
        assert cache is supplied
        events.append("prepare")
        return Engine()
    monkeypatch.setattr(_streaming_setup, "_prepare_analytical", prepare)
    if strict:
        with pytest.raises(RuntimeError, match="retired measured cache.*cache-only"):
            _streaming_setup.prepare(SymbolicOnly(), 4, None, supplied, {"cache_only": True})
        assert events == []
        assert commits == []
    else:
        assert isinstance(_streaming_setup.prepare(SymbolicOnly(), 4, None, supplied,
                                                   {"cache_only": False}), Engine)
        assert events == ["prepare"]
        assert commits == [(["prepare"], 4)]
        assert records[0][0][4] == "retired-measured-schema"
    assert supplied["old_tensor"] is original_tensor


@pytest.mark.parametrize("value", ["false", 1, None])
def test_single_rank_rejects_nonboolean_cache_only(value):
    with pytest.raises(ValueError, match="cache_only must be a bool"):
        _prepare_analytical(SymbolicOnly(), 4, constructor_options={"cache_only": value})


@pytest.mark.parametrize("kind", ["parameter", "buffer", "parameterless"])
def test_explicit_gpu_preparation_requires_cuda_placement(kind):
    import torch
    model = SymbolicOnly()
    if kind == "parameter":
        model.register_parameter("extra", nn.Parameter(torch.ones(1)))
    elif kind == "buffer":
        model.register_buffer("extra", torch.ones(1))
    with pytest.raises(ValueError, match="CUDA-placed model"):
        _prepare_analytical(model, 4, constructor_options={"statistics_on_cpu": False})


@pytest.mark.parametrize("strict", [False, True])
def test_distributed_malformed_supplied_cache_is_coordinated(monkeypatch, strict):
    import torch
    from lightstream import _streaming_setup
    distributed = torch.distributed
    monkeypatch.setattr(distributed, "is_available", lambda: True)
    monkeypatch.setattr(distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(distributed, "get_rank", lambda: 0)
    records = []
    def gather(output, local):
        records.append(local)
        output[:] = [local, local]
    monkeypatch.setattr(distributed, "all_gather_object", gather)
    monkeypatch.setattr(distributed, "broadcast_object_list", lambda message, src: None)
    supplied = {"schema": 1, "plan": []}
    events = []
    commits = []
    class Policy:
        def commit(self):
            commits.append((list(events), len(records)))
    class Engine:
        _batch_norm_policy = Policy()
        analytical_cache = {"schema": 1}
        _analytical_cache_generated = True
        def restore_analytical(self):
            pass
    def prepare(model, tile, cache_path, cache, **kwargs):
        assert cache is supplied
        events.append("prepare")
        return Engine()
    monkeypatch.setattr(_streaming_setup, "_prepare_analytical", prepare)
    if strict:
        with pytest.raises(RuntimeError, match="invalid supplied cache in cache-only"):
            _streaming_setup.prepare(SymbolicOnly(), 4, None, supplied, {"cache_only": True})
        assert not events
        assert commits == []
    else:
        _streaming_setup.prepare(SymbolicOnly(), 4, None, supplied, {"cache_only": False})
        assert records[0][0][4] == "invalid-supplied-cache" and events == ["prepare"]
        assert commits == [(["prepare"], 4)]
    assert supplied == {"schema": 1, "plan": []}


def test_preparation_reuses_transaction_work_and_retraces_cache_hits(monkeypatch):
    """Cold work is done once; warm data is validated against a new trace."""
    from lightstream.core.analytical_geometry import binding, cache, cache_fingerprint, tracer

    counts = dict(trace=0, bind=0, fingerprint=0, requirements=0, decode=0)

    def count(module, name, key):
        original = getattr(module, name)
        def wrapper(*args, **kwargs):
            counts[key] += 1
            return original(*args, **kwargs)
        monkeypatch.setattr(module, name, wrapper)

    count(tracer, "trace_calls", "trace")
    count(binding, "bind_calls", "bind")
    count(cache, "bind_calls", "bind")
    count(cache_fingerprint, "analytical_fingerprint", "fingerprint")
    count(cache, "analytical_fingerprint", "fingerprint")
    count(cache, "derive_requirements", "requirements")
    count(cache, "_decode_plan", "decode")

    class Engine:
        def __init__(self, bound, saved):
            self.analytical_plan = bound
            self.analytical_cache = saved
        def restore_analytical(self):
            pass
    def install(cls, model, tile, trace, bound, saved, **options):
        return Engine(bound, saved)
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install))

    first = _prepare_analytical(SymbolicOnly(), 4)
    assert counts == dict(trace=1, bind=1, fingerprint=1, requirements=1, decode=0)
    counts.update(dict.fromkeys(counts, 0))
    second = _prepare_analytical(SymbolicOnly(), 4, supplied_cache=first.analytical_cache,
                                 cache_only=True)
    assert counts == dict(trace=1, bind=1, fingerprint=1, requirements=1, decode=1)
    assert second.analytical_plan.geometry == first.analytical_plan.geometry

    counts.update(dict.fromkeys(counts, 0))
    stale = dict(first.analytical_cache, fingerprint=("stale",))
    _prepare_analytical(SymbolicOnly(), 4, supplied_cache=stale)
    assert counts == dict(trace=1, bind=1, fingerprint=2, requirements=1, decode=0)

    counts.update(dict.fromkeys(counts, 0))
    _prepare_analytical(SymbolicOnly(), 4, constructor_options={
        "before_streaming_init_callbacks": [lambda model: None],
        "after_streaming_init_callbacks": [lambda model: None],
    })
    assert counts == dict(trace=4, bind=4, fingerprint=3, requirements=1, decode=0)

    class Direct:
        def _install_plan(self, model, shape, trace, bound, saved, options):
            self.analytical_plan = bound
            self.analytical_cache = saved
    counts.update(dict.fromkeys(counts, 0))
    direct = _prepare_analytical(SymbolicOnly(), 4, _direct_engine=Direct(),
                                 _tile_shape=(1, 3, 4, 4))
    assert counts == dict(trace=1, bind=1, fingerprint=1, requirements=1, decode=0)
    assert direct.analytical_plan.geometry == first.analytical_plan.geometry


def test_custom_provider_metadata_rejected_cold_and_in_serialized_cache(monkeypatch):
    """Reject live provider metadata and forged cache fields without tensor forwards."""
    from dataclasses import replace

    from lightstream.core.analytical_geometry.cache import _digest
    from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
    from lightstream.core.defaults import production_registry

    class Provider(PointwiseGeometry):
        version = 1

        def __init__(self, malformed):
            super().__init__()
            self.malformed = malformed

        def cache_fingerprint(self):
            return ("custom-metadata",)

        def forward(self, context):
            result = super().forward(context)
            metadata = object() if self.malformed else ("valid",)
            return replace(result, size_metadata=metadata)

    def registry(malformed):
        result = production_registry()
        result.register_module(nn.Identity, geometry=Provider(malformed), leaf=True,
                               module_configuration=lambda module: (), replace=True)
        return result

    installs = []
    class Engine:
        def __init__(self, saved):
            self.analytical_cache = saved
        def restore_analytical(self):
            pass
    def install(cls, model, tile, trace, bound, saved, **options):
        installs.append(True)
        return Engine(saved)
    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install))

    with pytest.raises(TypeError, match="metadata must contain only data"):
        _prepare_analytical(SymbolicOnly(), 4, registry=registry(True))
    assert not installs

    saved = _prepare_analytical(SymbolicOnly(), 4, registry=registry(False)).analytical_cache
    payload = list(saved["plan"])
    records = list(payload[0])
    record = list(records[0])
    record[4] = record[4] + (("forged", 1),)
    records[0] = tuple(record)
    payload[0] = tuple(records)
    payload = tuple(payload)
    corrupted = dict(saved, plan=payload,
                     digest=_digest((saved["schema"], saved["fingerprint"], payload)))
    with pytest.raises(ValueError, match="metadata"):
        _prepare_analytical(SymbolicOnly(), 4, registry=registry(False),
                            supplied_cache=corrupted, cache_only=True)
    assert installs == [True]


def test_real_preparation_batch_norm_and_configured_leaf_strict_cache():
    """Trace configured leaves on cold and strict warm preparation without forwards."""
    from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
    from lightstream.core.defaults import production_registry
    from lightstream.streaming import prepare_streaming

    class ConfiguredLeaf(nn.Module):
        def __init__(self, option):
            super().__init__()
            self.option = option

        def forward(self, image):
            raise AssertionError("the opaque leaf must not run during preparation")

    registry = production_registry()
    registry.register_module(ConfiguredLeaf, geometry=PointwiseGeometry(), leaf=True,
                             module_configuration=lambda module: (module.option,))
    registry = registry.copy()
    model = nn.Sequential(nn.BatchNorm2d(3), ConfiguredLeaf("one"))
    norm, leaf = model
    assert norm.training and norm.weight.requires_grad
    first = prepare_streaming(model, tile_size=4, registry=registry, verbose=False)
    assert not norm.training and not norm.weight.requires_grad
    assert [call.registration.target for call in first.analytical_trace.calls] == [
        nn.BatchNorm2d, ConfiguredLeaf,
    ]
    saved = first.analytical_cache
    first.disable()
    assert norm.training and norm.weight.requires_grad

    second = prepare_streaming(model, tile_size=4, tile_cache=saved, cache_only=True,
                               registry=registry, verbose=False)
    assert second.analytical_trace is not first.analytical_trace
    assert second.analytical_plan.geometry == first.analytical_plan.geometry
    assert not norm.training and not norm.weight.requires_grad
    second.disable()
    assert norm.training and norm.weight.requires_grad

    leaf.option = "two"
    with pytest.raises(ValueError, match="fingerprint"):
        prepare_streaming(model, tile_size=4, tile_cache=saved, cache_only=True,
                          registry=registry, verbose=False)
    assert norm.training and norm.weight.requires_grad


def test_preparation_binds_forward_once_per_cold_or_strict_hit(monkeypatch):
    """Fresh plans reuse their binding; strict hits trace and bind decoded data."""
    from lightstream.core.analytical_geometry import cache, forward

    counts = {"bind": 0, "validate": 0}
    bind = cache.bind_forward_plan
    validate = forward._validate_forward_calls

    def counted_bind(*args, **kwargs):
        counts["bind"] += 1
        return bind(*args, **kwargs)

    def counted_validate(*args, **kwargs):
        counts["validate"] += 1
        return validate(*args, **kwargs)

    monkeypatch.setattr(cache, "bind_forward_plan", counted_bind)
    monkeypatch.setattr(forward, "_validate_forward_calls", counted_validate)

    class Engine:
        def __init__(self, bound, saved):
            self.analytical_plan = bound
            self.analytical_cache = saved

        def restore_analytical(self):
            pass

    def install(cls, model, tile, trace, bound, saved, **options):
        return Engine(bound, saved)

    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install))
    first = _prepare_analytical(SymbolicOnly(), 4)
    assert counts == {"bind": 1, "validate": 1}
    counts.update(bind=0, validate=0)
    _prepare_analytical(SymbolicOnly(), 4, supplied_cache=first.analytical_cache,
                        cache_only=True)
    assert counts == {"bind": 1, "validate": 1}


def test_verbose_report_generated_reused_quiet_and_failure(monkeypatch, capsys):
    from lightstream.core.analytical_geometry.requirements import TileRequirements

    class Engine:
        def __init__(self, bound, cache):
            self.analytical_plan = bound
            self.analytical_cache = cache

        def restore_analytical(self):
            pass

    def install(cls, model, tile, trace, bound, cache, **options):
        return Engine(bound, cache)

    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(install))
    model = nn.Sequential(nn.Conv2d(3, 4, (3, 5), padding=(1, 2), device="meta"))
    first = _prepare_analytical(model, (8, 11), constructor_options={"verbose": True})
    cold = capsys.readouterr().out
    assert cold.count("Analytical tile plan:") == 1
    assert "Analytical tile plan: generated." in cold
    assert "Tile (8, 11) input pixels, safe_step (6, 7)" in cold
    assert "minimum 3 input pixels" in cold and "minimum 5 input pixels" in cold
    assert "Minimum square tile: 5 input pixels per side" in cold
    assert "Forward output border Lost(top=1, left=2, bottom=1, right=2)" in cold
    assert "height 8 - 1 - 1 = 6 output positions" in cold
    assert "width 11 - 2 - 2 = 7 output positions" in cold
    assert "Input dependency envelope" in cold and "Input replay border" in cold
    assert "Lost(top=0, left=0, bottom=2, right=4) input positions" in cold
    _prepare_analytical(model, (8, 11), supplied_cache=first.analytical_cache,
                        cache_only=True, constructor_options={"verbose": True})
    warm = capsys.readouterr().out
    assert warm.count("Analytical tile plan:") == 1
    assert "Analytical tile plan: reused." in warm

    def forbidden(*args, **kwargs):
        raise AssertionError("quiet preparation constructed diagnostics")

    from lightstream import _streaming_setup
    monkeypatch.setattr(TileRequirements, "explain", forbidden)
    monkeypatch.setattr(_streaming_setup, "_finish_report", forbidden)
    monkeypatch.setattr(_streaming_setup, "_call_border_report", forbidden)
    _prepare_analytical(model, (8, 11), supplied_cache=first.analytical_cache,
                        cache_only=True, constructor_options={"verbose": False})
    assert capsys.readouterr().out == ""
    with pytest.raises(ValueError, match="cache required"):
        _prepare_analytical(model, (8, 11), cache_only=True,
                            constructor_options={"verbose": True})
    assert capsys.readouterr().out == ""


def test_verbose_report_only_primary_rank(monkeypatch, capsys):
    import torch
    from lightstream.core.analytical_geometry.requirements import TileRequirements

    def forbidden(*args, **kwargs):
        raise AssertionError("non-primary rank constructed diagnostics")

    monkeypatch.setattr(TileRequirements, "explain", forbidden)

    class Engine:
        def __init__(self, bound):
            self.analytical_plan = bound

        def restore_analytical(self):
            pass

    monkeypatch.setattr(StreamingEngine, "from_analytical",
                        classmethod(lambda cls, model, tile, trace, bound, cache, **options: Engine(bound)))
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    _prepare_analytical(SymbolicOnly(), 4, constructor_options={"verbose": True})
    assert capsys.readouterr().out == ""


def test_report_uses_common_reducer_crop_for_rectangular_spans(capsys):
    from types import SimpleNamespace
    from lightstream._streaming_setup import _finish_report
    from lightstream.core.analytical_geometry.requirements import _replay_lines
    from lightstream.core.geometry import Lost

    grids = (SimpleNamespace(height=8, width=11, stride=(1, 1), lost=Lost(1, 2, 1, 2)),
             SimpleNamespace(height=8, width=11, stride=(1, 1), lost=Lost(0, 0, 0, 0)))
    geometry = SimpleNamespace(
        input_grids=(SimpleNamespace(height=8, width=11),), output_grids=grids,
        output_paths=("feature", "weight"), reducer_groups=((0, 1),),
        output_size_transforms=(("image", ("feature", "weight")),),
        required_input_alignment=(1, 1), safe_step=(6, 7),
        input_dependency=("image", (0, 0, 0, 0)),
    )
    requirements = SimpleNamespace(minimum_square_tile_size=5,
                                   explain=lambda plan: "\n".join(_replay_lines(plan)))
    engine = SimpleNamespace(analytical_plan=SimpleNamespace(geometry=geometry, requirements=requirements),
                             _analytical_cache_generated=True)
    _finish_report(engine, True)
    report = capsys.readouterr().out
    assert "Forward output border Lost(top=0, left=0, bottom=0, right=0)" in report
    assert "Common border Lost(top=1, left=2, bottom=1, right=2)" in report
    assert "weight common usable span: height 8 - 1 - 1 = 6" in report
    assert "width 11 - 2 - 2 = 7" in report
    assert "height step limited by feature at feature, weight at weight: 6" in report
    assert "width step limited by feature at feature, weight at weight: 7" in report


def test_verbose_report_independent_heads_limit_different_axes(monkeypatch, capsys):
    class Heads(nn.Module):
        def __init__(self):
            super().__init__()
            self.tall = nn.Conv2d(3, 3, (5, 1), padding=(2, 0), device="meta")
            self.wide = nn.Conv2d(3, 3, (1, 7), padding=(0, 3), device="meta")

        def forward(self, image):
            return {"tall": self.tall(image), "wide": self.wide(image)}

    class Engine:
        def __init__(self, bound):
            self.analytical_plan = bound

        def restore_analytical(self):
            pass

    monkeypatch.setattr(StreamingEngine, "from_analytical",
                        classmethod(lambda cls, model, tile, trace, bound, cache, **options: Engine(bound)))
    _prepare_analytical(Heads(), (12, 17), constructor_options={"verbose": True})
    report = capsys.readouterr().out
    assert "Forward output border Lost(top=2, left=0, bottom=2, right=0)" in report
    assert "Forward output border Lost(top=0, left=3, bottom=0, right=3)" in report
    assert "height step limited by tall at tall: 8" in report
    assert "width step limited by wide at wide: 11" in report
    assert "safe_step (8, 11)" in report


@pytest.mark.parametrize("output_error", [BrokenPipeError, RuntimeError])
def test_public_preparation_reports_and_tolerates_unavailable_stdout(monkeypatch, capsys, tmp_path, output_error):
    import builtins
    from lightstream import prepare_streaming

    cold = prepare_streaming(SymbolicOnly(), tile_size=4, verbose=True, normalize_on_gpu=False)
    assert capsys.readouterr().out.count("Analytical tile plan: generated.") == 1
    warm = prepare_streaming(SymbolicOnly(), tile_size=4, tile_cache=cold.get_tile_cache(),
                             cache_only=True, verbose=True, normalize_on_gpu=False)
    assert capsys.readouterr().out.count("Analytical tile plan: reused.") == 1
    assert warm.analytical_plan.geometry == cold.analytical_plan.geometry

    def unavailable(*args, **kwargs):
        raise output_error("stdout unavailable")

    monkeypatch.setattr(builtins, "print", unavailable)
    path = tmp_path / "plan.json"
    engine = prepare_streaming(SymbolicOnly(), tile_size=4, tile_cache_path=path,
                               verbose=True, normalize_on_gpu=False)
    assert path.exists() and engine.analytical_plan is not None


def test_verbose_call_borders_cold_warm_and_output_grid(monkeypatch, capsys):
    class Engine:
        def __init__(self, trace, bound, cache):
            self.analytical_trace = trace
            self.analytical_plan = bound
            self.analytical_cache = cache

        def restore_analytical(self):
            pass

    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(
        lambda cls, model, tile, trace, bound, cache, **options: Engine(trace, bound, cache)))
    model = nn.Sequential(
        nn.Conv2d(3, 3, 3, padding=1, device="meta"),
        nn.Conv2d(3, 3, 3, padding=1, device="meta"),
    )
    cold = _prepare_analytical(model, (8, 10), constructor_options={"verbose": True})
    cold_report = capsys.readouterr().out
    first = ("Conv2d at _0 (target 0): forward Lost(top=1, left=1, bottom=1, right=1); "
             "backward Lost(top=1, left=1, bottom=1, right=1).")
    second = ("Conv2d at _1 (target 1): forward Lost(top=2, left=2, bottom=2, right=2); "
              "backward Lost(top=2, left=2, bottom=2, right=2).")
    assert cold_report.count(first) == cold_report.count(second) == 1
    _prepare_analytical(model, (8, 10), supplied_cache=cold.analytical_cache,
                        cache_only=True, constructor_options={"verbose": True})
    warm_report = capsys.readouterr().out
    assert first in warm_report and second in warm_report
    assert cold_report.replace("generated", "reused", 1) == warm_report

    # The strided call needs only indices 0, 2, 4, 6 (and 8 on width).
    model = nn.Sequential(nn.ReLU(), nn.Conv2d(3, 3, 1, stride=2, device="meta"))
    _prepare_analytical(model, (8, 10), constructor_options={"verbose": True})
    report = capsys.readouterr().out
    assert ("ReLU at _0 (target 0): forward Lost(top=0, left=0, bottom=0, right=0); "
            "backward Lost(top=0, left=0, bottom=1, right=1).") in report
    assert ("Conv2d at _1 (target 1): forward Lost(top=0, left=0, bottom=0, right=0); "
            "backward Lost(top=0, left=0, bottom=0, right=0).") in report


def test_call_border_report_inactive_and_repeated_sites():
    from types import SimpleNamespace
    from lightstream._streaming_setup import _call_border_report
    from lightstream.core.geometry import Lost

    grid = SimpleNamespace(lost=Lost(1, 2, 3, 4))
    records = tuple(SimpleNamespace(call_id=name, output=grid, metadata=metadata)
                    for name, metadata in (("shared", (("dependency_loss", (4, 3, 2, 1)),)),
                                           ("shared_1", ())))
    trace = SimpleNamespace(
        calls=tuple(SimpleNamespace(call_id=name, kind="call_module", target="shared",
                                    registration=SimpleNamespace(target=nn.ReLU))
                    for name in ("shared", "shared_1")),
        graph=SimpleNamespace(get_submodule=lambda target: nn.ReLU()),
    )
    lines = _call_border_report(SimpleNamespace(calls=records), trace).splitlines()[1:]
    assert lines == [
        "ReLU at shared (target shared): forward Lost(top=1, left=2, bottom=3, right=4); "
        "backward Lost(top=4, left=3, bottom=2, right=1).",
        "ReLU at shared_1 (target shared): forward Lost(top=1, left=2, bottom=3, right=4); "
        "backward inactive.",
    ]


def test_verbose_call_borders_for_fork_and_reducer(monkeypatch, capsys):
    from lightstream.core.reducers import MeanReducer

    class Fork(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.ReLU()
            self.conv = nn.Conv2d(3, 3, 3, padding=1, device="meta")
            self.mean = MeanReducer()

        def forward(self, image):
            shared = self.shared(image)
            merged = self.conv(shared) + shared
            return merged, self.mean(merged)

    class Engine:
        def __init__(self, trace, bound):
            self.analytical_trace = trace
            self.analytical_plan = bound

        def restore_analytical(self):
            pass

    monkeypatch.setattr(StreamingEngine, "from_analytical", classmethod(
        lambda cls, model, tile, trace, bound, cache, **options: Engine(trace, bound)))
    _prepare_analytical(Fork(), 8, constructor_options={"verbose": True})
    report = capsys.readouterr().out
    assert report.count("ReLU at shared (target shared):") == 1
    assert report.count("Conv2d at conv (target conv):") == 1
    call_borders = report.split("Spatial call borders (positions on each output grid):\n", 1)[1]
    add_lines = [line for line in call_borders.splitlines()
                 if line.partition(":")[0].endswith(" at add")]
    assert len(add_lines) == 1
    assert "backward Lost(top=1, left=1, bottom=1, right=1)" in add_lines[0]
    assert "mean (target mean):" not in report


def test_public_preparation_reports_nested_native_operator(capsys):
    from lightstream import prepare_streaming

    model = nn.Sequential(nn.Sequential(nn.Conv2d(3, 3, 3, padding=1, device="meta")))
    engine = prepare_streaming(model, tile_size=8, verbose=True, normalize_on_gpu=False)
    report = capsys.readouterr().out
    assert "Spatial call borders (positions on each output grid):" in report
    assert ("Conv2d at _0_0 (target 0.0): forward Lost(top=1, left=1, bottom=1, right=1); "
            "backward Lost(top=1, left=1, bottom=1, right=1).") in report
    assert not hasattr(engine, "_analytical_call_labels")
