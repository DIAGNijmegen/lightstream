"""Analytical engine cache aliases without model forward execution."""

from copy import deepcopy

import pytest
from torch import nn

from lightstream._streaming_setup import _prepare_analytical

pytestmark = pytest.mark.cpu_safe


def test_analytical_reload_current_cache_is_defensive_and_preserves_installation():
    model = nn.Sequential(nn.Conv2d(3, 3, 1))
    engine = _prepare_analytical(model, 4, constructor_options={"saliency": True})
    cache = engine.get_tile_cache()
    layers = tuple(engine.stream_module.modules())
    hooks = tuple(engine._hooks)
    engine.load_tile_cache(cache)
    assert tuple(engine.stream_module.modules()) == layers
    assert tuple(engine._hooks) == hooks
    cache["schema"] = -1
    assert engine.get_tile_cache()["schema"] != -1
    engine.restore_analytical()


def test_analytical_reload_rejects_stale_and_modified_plan_before_mutation():
    model = nn.Sequential(nn.Conv2d(3, 3, 1))
    engine = _prepare_analytical(model, 4, constructor_options={"saliency": True})
    cache = engine.get_tile_cache()
    plan, hooks = engine.analytical_plan, tuple(engine._hooks)
    stale = deepcopy(cache)
    # Schema 2 may contain a step computed from separate reducer crops.
    stale["schema"] = 2
    with pytest.raises(ValueError, match="schema"):
        engine.load_tile_cache(stale)
    assert engine.analytical_plan is plan and tuple(engine._hooks) == hooks
    altered = deepcopy(cache)
    altered["plan"] = altered["plan"][:-1] + (("invalid", (0, 0, 0, 0)),)
    from lightstream.core.analytical_geometry.cache import _digest
    altered["digest"] = _digest((altered["schema"], altered["fingerprint"], altered["plan"]))
    with pytest.raises(ValueError):
        engine.load_tile_cache(altered)
    assert engine.analytical_plan is plan and tuple(engine._hooks) == hooks
    engine.restore_analytical()

def test_reload_rejects_replaced_root_even_without_child_changes():
    model = nn.Conv2d(3, 3, 1)
    engine = _prepare_analytical(model, 4)
    cache = engine.get_tile_cache()
    plan, hooks = engine.analytical_plan, tuple(engine._hooks)
    installed = engine.stream_module
    engine.stream_module = nn.Identity()
    with pytest.raises(ValueError, match="registrations changed"):
        engine.load_tile_cache(cache)
    assert engine.analytical_plan is plan and tuple(engine._hooks) == hooks
    engine.stream_module = installed
    engine.restore_analytical()


def test_reload_after_disable_reinstalls_and_failure_preserves_state(monkeypatch):
    from lightstream.core.layers import StreamingConv2d
    model = nn.Sequential(nn.Conv2d(3, 3, 1))
    original = model[0]
    engine = _prepare_analytical(model, 4, constructor_options={"saliency": True})
    cache = engine.get_tile_cache()
    engine.disable()
    assert engine.stream_module is model and model[0] is original
    old_plan = engine.analytical_plan
    original_method = StreamingConv2d.from_reference.__func__
    def fail(cls, source, geometry):
        raise RuntimeError("reinstall failed")
    monkeypatch.setattr(StreamingConv2d, "from_reference", classmethod(fail))
    with pytest.raises(RuntimeError, match="reinstall failed"):
        engine.load_tile_cache(cache)
    assert engine.stream_module is model and model[0] is original
    assert engine.analytical_plan is old_plan and not engine._hooks
    monkeypatch.setattr(StreamingConv2d, "from_reference", classmethod(original_method))
    engine.load_tile_cache(cache)
    assert engine.stream_module is model and len(engine._hooks) == 1
    engine.restore_analytical()


def test_reload_rejects_type_changed_stride_with_recomputed_digest():
    from lightstream.core.analytical_geometry.cache import _digest
    model = nn.Sequential(nn.Conv2d(3, 3, 1))
    engine = _prepare_analytical(model, 4, constructor_options={"saliency": True})
    cache = engine.get_tile_cache()
    plan, hooks = engine.analytical_plan, tuple(engine._hooks)
    payload = list(cache["plan"])
    records = list(payload[0])
    record = list(records[0])
    metadata = list(record[4])
    index = next(i for i, (name, _) in enumerate(metadata) if name == "size_metadata")
    size = list(metadata[index][1])
    size[1] = (float(size[1][0]), size[1][1])
    size = tuple(size)
    metadata[index] = ("size_metadata", size)
    record[4] = tuple(metadata)
    records[0] = tuple(record)
    payload[0] = tuple(records)
    transforms = list(payload[6])
    instruction = list(transforms[1])
    instruction[4] = size
    transforms[1] = tuple(instruction)
    payload[6] = tuple(transforms)
    cache["plan"] = tuple(payload)
    cache["digest"] = _digest((cache["schema"], cache["fingerprint"], cache["plan"]))
    with pytest.raises(ValueError):
        engine.load_tile_cache(cache)
    assert engine.analytical_plan is plan and tuple(engine._hooks) == hooks
    engine.restore_analytical()
