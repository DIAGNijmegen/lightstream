"""Public composition controls and independent CUDA replay comparisons."""

import pytest
import torch

from lightstream.core.engine.state import ForwardState
from lightstream.core.engine.streaming_engine import StreamingEngine
from tests.helpers.equivalence import Result, assert_equivalent


@pytest.mark.cpu_safe
@pytest.mark.parametrize("first", ["engine", "scnn"])
def test_fresh_engine_import_order(first):
    """Both lazy packages resolve the same historical class before any layer can run."""
    import subprocess
    import sys

    script = """
import sys
from importlib import import_module

import torch


def reject_model_call(*args, **kwargs):
    raise AssertionError("Engine imports must never execute a neural module")


torch.nn.Module.__call__ = reject_model_call
torch.nn.Module._call_impl = reject_model_call
implementation = "lightstream.core.engine.streaming_engine"
first, second = sys.argv[1:]
package = import_module("lightstream.core." + first)
if implementation in sys.modules:
    raise AssertionError("The package eagerly imported the streaming implementation")
resolved = package.StreamingEngine
other = import_module("lightstream.core." + second)
from lightstream.core.scnn.scnn import StreamingCNN
from lightstream.core.engine.streaming_engine import StreamingEngine

if not (resolved is other.StreamingEngine is StreamingCNN is StreamingEngine):
    raise AssertionError("Supported paths loaded different engine classes")
"""
    second = "scnn" if first == "engine" else "engine"
    subprocess.run([sys.executable, "-c", script, first, second], check=True, timeout=30)


@pytest.mark.cpu_safe
def test_engine_identity_and_historical_exports():
    """Each supported entry point resolves to one directly composed class."""
    from lightstream.core import engine, scnn
    from lightstream.core.engine.assembly import _resize_nearest_bool_mask
    from lightstream.core.engine.statistics_probe import StatisticsProbe
    from lightstream.core.layers import StatisticsProbe as LayerProbe
    from lightstream.core.scnn.scnn import StreamingCNN, _resize_nearest_bool_mask as historical_resize

    assert StreamingEngine.__bases__ == (torch.nn.Module,)
    assert engine.StreamingEngine is scnn.StreamingEngine is StreamingCNN is StreamingEngine
    assert historical_resize is _resize_nearest_bool_mask
    assert StatisticsProbe is LayerProbe
    with pytest.raises(AttributeError):
        getattr(scnn, "MissingEngine")


@pytest.mark.cpu_safe
def test_pass_owners_share_one_image_record():
    """A fresh replay cursor must not carry ownership from another traversal."""
    from types import SimpleNamespace

    from lightstream.core.engine.assembly import OutputAssembly
    from lightstream.core.engine.tiled_backward import ReplayHeads

    image = ForwardState()
    geometry = SimpleNamespace(tile_output_shapes=[(1, 2, 8, 8)])
    assembly = OutputAssembly(state=image, geometry=geometry)
    first = ReplayHeads(assembly, (1, 3, 8, 8))
    second = ReplayHeads(assembly, (1, 3, 8, 8))
    assert first.assembly.state is image is second.assembly.state
    assert first.ownership == second.ownership
    assert first.ownership is not second.ownership
    assert assembly.geometry is geometry

    # A caller's optional failed-stitch check must reach the pass owner.
    engine = StreamingEngine.__new__(StreamingEngine)
    engine.geometry = geometry
    engine._forward_state = image
    engine.debug_forward_sentinel_check = True
    sentinel = torch.full((1, 2, 8, 8), 999.)
    with pytest.raises(RuntimeError, match="sentinel"):
        engine._assembly()._validate_public_forward_outputs([sentinel], [0])


@pytest.mark.cuda
@pytest.mark.parametrize("route", ["constructor", "analytical"])
@pytest.mark.parametrize("tile,height,width", [(8, 9, 13), (12, 25, 29)])
def test_composed_cache_reload_and_delayed_gradients(route, tile, height, width):
    """Compare native parameters and overlapping input adjoints on an irregular grid."""
    if not torch.cuda.is_available():
        pytest.fail("CUDA is required for composition parity")
    from copy import deepcopy
    from lightstream import prepare_streaming

    torch.manual_seed(735)
    options = dict(device="cuda", dtype=torch.float64)
    native = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 3, padding=1, **options)).eval()
    image = torch.randn(1, 3, height, width, requires_grad=True, **options)
    expected = native(image)
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    reference = Result(expected.detach(), image.grad, {k: p.grad for k, p in native.named_parameters()})

    model = deepcopy(native)
    model.zero_grad(set_to_none=True)
    shape = (1, 3, tile, tile)
    flags = dict(saliency=True, copy_to_gpu=False, normalize_on_gpu=False, statistics_on_cpu=False)
    if route == "analytical":
        engine = prepare_streaming(model, tile_size=tile, verbose=False, **flags)
    else:
        engine = StreamingEngine(model, tile_shape=shape, **flags)
    assert isinstance(engine, StreamingEngine)
    assert (engine.analytical_plan is not None) == (route == "analytical")
    cache = engine.get_tile_cache()
    engine.disable()
    assert engine._bindings is None
    assert type(engine.stream_module[0]) is torch.nn.Conv2d
    engine.load_tile_cache(cache)
    installed = engine.stream_module
    installed.zero_grad(set_to_none=True)
    tiled = image.detach().clone().requires_grad_()
    with torch.no_grad():
        output = engine(tiled)
    pending = engine._forward_state
    assert pending.phase == "pending" and len(pending.tiles) > 1
    engine.backward(tiled, upstream.clone())
    assert pending.phase == "idle" and not pending.tiles
    actual = Result(output, tiled.grad, {k: p.grad for k, p in installed.named_parameters()})
    assert actual.input_gradient is not None
    assert all(value is not None for value in actual.parameter_gradients.values())
    assert_equivalent(reference, actual, rtol=1e-9, atol=1e-11, tile_shape=shape)
