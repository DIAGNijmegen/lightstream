"""Constructor failures leave the caller's model intact."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lightstream.core.constructor import StreamingConstructor


@pytest.mark.parametrize("stage", ["before", "after"])
def test_constructor_restores_model_after_callback_failure(stage, monkeypatch):
    model = nn.Sequential(nn.Conv2d(3, 3, 1), nn.ReLU())
    original_children = list(model.children())
    original_weights = {key: value.clone() for key, value in model.state_dict().items()}

    def fail(_model):
        raise RuntimeError("callback failed")

    options = {f"{stage}_streaming_init_callbacks": [fail]}
    constructor = StreamingConstructor(model, 4, statistics_on_cpu=True, **options)
    monkeypatch.setattr(constructor, "create_streaming_model",
                        lambda: SimpleNamespace(stream_module=model))
    with pytest.raises(RuntimeError, match="callback failed"):
        constructor.prepare_streaming_model()
    assert all(actual is expected for actual, expected in zip(model.children(), original_children))
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, original_weights[key])


def test_stale_raw_cache_runs_preprocessing(monkeypatch):
    model = nn.Sequential(nn.Conv2d(3, 3, 1), nn.ReLU())
    called = []
    constructor = StreamingConstructor(
        model, 4, statistics_on_cpu=True, tile_cache={"engine_cache_version": 1},
        before_streaming_init_callbacks=[lambda _model: called.append(True)],
    )
    monkeypatch.setattr(constructor, "create_streaming_model",
                        lambda: SimpleNamespace(stream_module=model))
    constructor.prepare_streaming_model()
    assert called == [True]
