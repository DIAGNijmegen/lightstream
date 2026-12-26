import pytest

from lightstream.core.layers import (
    ChannelLayerNorm,
    LayerScale,
    StatisticsProbe,
    StreamingChannelLayerNorm,
    StreamingConv2d,
    StreamingLayerScale,
    StreamingMerge,
    StreamingUpsample2d,
)


SUPPORTED_LAYER_CLASSES = {
    "ChannelLayerNorm": ChannelLayerNorm,
    "LayerScale": LayerScale,
    "StatisticsProbe": StatisticsProbe,
    "StreamingChannelLayerNorm": StreamingChannelLayerNorm,
    "StreamingConv2d": StreamingConv2d,
    "StreamingLayerScale": StreamingLayerScale,
    "StreamingMerge": StreamingMerge,
    "StreamingUpsample2d": StreamingUpsample2d,
}

CONCRETE_LAYER_MODULES = {
    "ChannelLayerNorm": "lightstream.core.layers.layer_norm",
    "LayerScale": "lightstream.core.layers.layer_scale",
    "StatisticsProbe": "lightstream.core.layers.statisticsprobe",
    "StreamingChannelLayerNorm": "lightstream.core.layers.layer_norm",
    "StreamingConv2d": "lightstream.core.layers.conv",
    "StreamingLayerScale": "lightstream.core.layers.layer_scale",
    "StreamingMerge": "lightstream.core.layers.merge",
    "StreamingUpsample2d": "lightstream.core.layers.upsample",
}


pytestmark = pytest.mark.cpu_safe


def test_layers_package_exports_are_same_objects_as_concrete_modules():
    import importlib

    for name, exported_class in SUPPORTED_LAYER_CLASSES.items():
        concrete_class = getattr(importlib.import_module(CONCRETE_LAYER_MODULES[name]), name)
        assert exported_class is concrete_class
