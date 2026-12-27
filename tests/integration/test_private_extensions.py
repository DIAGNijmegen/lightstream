"""An external graph prepared through the same APIs as application models."""

import copy

import pytest
import torch
from torch import nn

from lightstream import prepare_streaming
from lightstream.core.analytical_geometry.operators.base import (
    BackwardGeometry, ForwardGeometry, GeometryOperator, OperandDependency,
)
from lightstream.core.analytical_geometry.operators.pointwise.common import PointwiseGeometry
from lightstream.core.analytical_geometry.operators.sizing import TileRule
from lightstream.core.analytical_geometry.operators.spatial.window import (
    window_dependency_loss, window_geometry,
)
from lightstream.core.constructor import StreamingConstructor
from lightstream.core.defaults import production_registry
from lightstream.core.reducers import AdditiveReducer
from tests.helpers.equivalence import Result, assert_equivalent


pytestmark = pytest.mark.cuda


def _cuda_options(tile_size, registry):
    """Keep the native FP64 input in model units on its existing CUDA device."""
    return dict(
        tile_size=tile_size, registry=registry, normalize_on_gpu=False,
        copy_to_gpu=False, statistics_on_cpu=False, verbose=False,
    )


class Gate(nn.Module):
    """Expand this composite into two ordinary registered calls."""

    def forward(self, image):
        return image * torch.sigmoid(image)


class Wave(nn.Module):
    """Keep the sine function visible to FX."""

    def forward(self, image):
        return torch.sin(image)


class EvenSamples(nn.Module):
    """Keep the top left pixel of each two-by-two cell."""

    step = 2

    def cache_fingerprint(self):
        return ("even", self.step)

    def forward(self, image):
        return image[:, :, ::self.step, ::self.step]


class SampleGeometry(GeometryOperator):
    """A one-tap window at stride two with live size resolution after decoding."""

    version = 1

    def tile_rule(self, call):
        return TileRule.window(1, stride=call.configuration.step)

    def cache_fingerprint(self):
        return ("even-origin", self.version)

    def forward(self, context):
        source, = context.operands
        grid = source.grid
        step = context.configuration.step
        output = window_geometry(grid, 1, step, 0, 1, grid.channels)
        return ForwardGeometry(output, (step,), output.stride)

    def backward(self, context, forward, output_lost):
        source, = context.operands
        step, = forward.size_metadata
        lost = window_dependency_loss(source.grid, forward.output, output_lost, 1, step, 0, 1)
        return BackwardGeometry((OperandDependency(source.binding_id, lost),))

    def output_size(self, input_sizes, metadata):
        (height, width), = input_sizes
        step, = metadata
        return (height + step - 1) // step, (width + step - 1) // step


class Halve(nn.Module):
    def cache_fingerprint(self):
        return ("halve", 1)

    def forward(self, image):
        return image / 2


class ScopedHalve(nn.Module):
    """Require a matching tile scope even during delayed replay."""

    reference_type = Halve

    @classmethod
    def from_reference(cls, module, geometry):
        layer = cls()
        object.__setattr__(layer, "_original", module)
        layer.training = module.training
        layer.active = None
        layer.calls = []
        return layer

    def to_reference(self):
        return self._original

    def begin_tile(self, context):
        assert self.active is None
        self.active = (context.phase, context.index)

    def forward(self, image):
        assert self.active is not None
        self.calls.append(self.active)
        return image * 0.5

    def end_tile(self, context):
        assert self.active == (context.phase, context.index)
        self.active = None


class Energy(AdditiveReducer):
    """Sum squared activations independently for each channel."""

    def cache_fingerprint(self):
        return ("energy", 1, self.mask_resize, self.mask_resize_mode)

    def compute_tile_statistics(self, values, valid_mask=None):
        selected = torch.where(valid_mask, values, 0.0)
        return (selected.square().sum((-2, -1), keepdim=True),)

    def compute_image_result(self, total):
        return total


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(3, 3, 1)
        self.gate = Gate()
        self.wave = Wave()
        self.scale = Halve()
        self.sample = EvenSamples()
        self.pool = Energy(accumulator_dtype=torch.float64)

    def forward(self, image, mask=None):
        values = self.wave(self.gate(self.project(image)))
        return self.pool(self.sample(self.scale(values)), mask=mask)


def private_rules():
    """Never modify a package default or register the composite itself."""
    registry = production_registry()
    registry.register_function(torch.sin, geometry=PointwiseGeometry())
    registry.register_module(EvenSamples, geometry=SampleGeometry(), leaf=True)
    registry.register_streaming_layer(ScopedHalve, geometry=PointwiseGeometry(), leaf=True)
    return registry


@pytest.fixture
def native():
    """Create the untouched oracle after the device check, before either public route."""
    if not torch.cuda.is_available():
        pytest.fail("the external preparation reference requires CUDA")
    torch.manual_seed(37)
    with torch.device("cuda"):
        return Network().double().eval()


def _result(module, image, output):
    """Require input and named parameter derivatives even for excluded samples."""
    parameters = {name: parameter.grad for name, parameter in module.named_parameters()}
    assert image.grad is not None and all(value is not None for value in parameters.values())
    return Result(output.detach(), image.grad, parameters)


@pytest.mark.parametrize("height,width,tiles", [(10, 10, (8,)), (14, 18, (8, 12)), (26, 30, (8, 12))])
def test_external_graph_strict_constructor_replay(native, height, width, tiles, monkeypatch):
    """Compare one native reference to two public routes with independent masked sums."""
    registry = private_rules()
    assert registry.resolve_module(Gate) is None
    assert production_registry().resolve_function(torch.sin) is None
    assert production_registry().resolve_module(Halve) is None
    image = torch.randn(1, 3, height, width, device="cuda", dtype=torch.float64, requires_grad=True)
    mask = torch.ones(height // 2, width // 2, device="cuda", dtype=torch.bool)
    mask[0] = False
    mask[:, 1::3] = False
    expected = native(image, mask=mask)
    assert expected.shape == (1, 3, 1, 1)
    with torch.no_grad():
        features = native.project(image)
        sampled = torch.sin(features * features.sigmoid())[:, :, ::2, ::2] / 2
        energy = sampled[:, :, mask].square().sum(-1, keepdim=True).unsqueeze(-1)
        torch.testing.assert_close(expected, energy, rtol=1e-9, atol=1e-11)
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    reference = _result(native, image, expected)

    for size in tiles:
        options = _cuda_options(size, registry)
        cold = prepare_streaming(copy.deepcopy(native), **options)
        cache = cold.get_tile_cache()
        cold.disable()
        events = []
        model = copy.deepcopy(native)
        model.zero_grad(set_to_none=True)
        original = model.scale
        with monkeypatch.context() as hit:
            def forbid_generation(*args, **kwargs):
                pytest.fail("a strict hit propagated geometry")

            hit.setattr(SampleGeometry, "forward", forbid_generation)
            constructor = StreamingConstructor(
                model, tile_cache=cache, cache_only=True,
                before_streaming_init_callbacks=[lambda module: events.append("before")],
                after_streaming_init_callbacks=[lambda module: events.append("after")],
                **options,
            )
            engine = constructor.prepare_streaming_model()
        assert events == [] and engine.get_tile_cache() == cache
        assert engine.analytical_plan.output_sizes((height, width)) == ((height // 2, width // 2),)
        assert engine.analytical_plan.output_sizes((19, 25)) == ((10, 13),)
        layer = model.scale
        assert isinstance(layer, ScopedHalve)
        tiled = image.detach().clone().requires_grad_()
        with torch.no_grad():
            actual = engine(tiled, mask=mask)
        assert layer.active is None
        engine.backward(tiled, upstream.clone(), mask=mask)
        assert layer.active is None
        # A stride of two admits a full tile step. Last starts are even but shifted.
        count = ((height + size - 1) // size) * ((width + size - 1) // size)
        for phase in ("forward", "backward"):
            assert sorted(index for kind, index in layer.calls if kind == phase) == list(range(count))
        # FP64 differences arise from accumulating the same sums in tile order.
        assert_equivalent(reference, _result(model, tiled, actual), rtol=1e-9, atol=1e-11,
                          tile_shape=(1, 3, size, size))
        engine.disable()
        assert model.scale is original and isinstance(model.pool, Energy)


@pytest.mark.parametrize("strict", [False, True])
def test_external_install_failure_is_atomic(native, tmp_path, monkeypatch, strict):
    """A failed conversion must leave both the user model and cache reusable."""
    registry = private_rules()
    path = tmp_path / "extensions.json"
    options = dict(_cuda_options(8, registry), tile_cache_path=path)
    if strict:
        prepare_streaming(copy.deepcopy(native), **options).disable()
    options["cache_only"] = strict
    previous = path.read_bytes() if strict else None
    original = dict(native.named_modules())
    weight = native.project.weight
    events = []

    def fail(module, geometry):
        module.training = True
        module.register_buffer("unexpected", weight.detach())
        raise RuntimeError("external layer installation failed")

    with monkeypatch.context() as failure:
        failure.setattr(ScopedHalve, "from_reference", staticmethod(fail))
        with pytest.raises(RuntimeError, match="external layer installation failed"):
            prepare_streaming(
                native, **options,
                before_streaming_init_callbacks=[lambda module: events.append("before")],
                after_streaming_init_callbacks=[lambda module: events.append("after")],
            )
    assert events == ([] if strict else ["before", "after"])
    assert dict(native.named_modules()) == original
    assert native.project.weight is weight and not native.scale.training
    assert not hasattr(native.scale, "unexpected")
    assert (path.read_bytes() if path.exists() else None) == previous
    retry = prepare_streaming(native, **options)
    assert isinstance(native.scale, ScopedHalve)
    retry.disable()
    assert dict(native.named_modules()) == original
