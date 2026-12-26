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
    stale["schema"] = -1
    with pytest.raises(ValueError):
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