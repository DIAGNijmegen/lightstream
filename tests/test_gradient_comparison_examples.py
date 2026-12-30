"""Exercise the shared comparison runner with tensor and masked outputs."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from gradient_comparison import (
    _report_tile_plan, align_input_gradient, finish_comparison,
    missing_input_gradients, report_gradients, report_tensor, run_comparison,
)
from tiling._comparison import _get_tile_plan


@pytest.fixture
def gpu():
    """Require CUDA before constructing a network, including the runner double."""
    if not torch.cuda.is_available():
        pytest.fail("The comparison runner requires a CUDA device")
    with torch.device("cuda"):
        yield


class Model(torch.nn.Module):
    def __init__(self, multiple):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.multiple = multiple

    def forward(self, image, mask=None):
        value = image * self.weight
        if mask is not None:
            value = value * mask
        return (value, value * 2) if self.multiple else value


class Engine:
    def __init__(self, multiple):
        self.stream_module = Model(multiple)
        self.replay_origins = ((0, 0, None),)

    def inspect_image(self, image_shape):
        return SimpleNamespace(plan=SimpleNamespace(n_rows=1, n_cols=1), step=(1, 1))

    def __call__(self, image, **kwargs):
        with torch.no_grad():
            return self.stream_module(image, **kwargs)

    def backward(self, image, grad, **kwargs):
        outputs = self.stream_module(image, **kwargs)
        torch.autograd.backward(outputs, grad)

    def disable(self):
        pass


@pytest.mark.cuda
@pytest.mark.parametrize("multiple", [False, True])
def test_runner_tensor_and_masked_multioutput(multiple, capsys, gpu):
    args = SimpleNamespace(input_grad=False, verbose=False)
    engine = Engine(multiple)
    mask = torch.tensor([1.0, 0.0]) if multiple else None
    run_comparison(
        engine,
        torch.tensor([1.0, 3.0]),
        lambda outputs: sum(x.square().mean() for x in outputs),
        args,
        mask=mask,
    )
    text = capsys.readouterr().out
    assert "1/1 compared" in text
    assert "max abs diff=0.000000e+00" in text
    assert "MISSING" not in text


@pytest.mark.cpu_safe
def test_comparison_plan_edges_shift_and_reduced_output(capsys):
    """A shifted last row overlaps valid windows while the final column lands exactly."""
    from lightstream.core.engine.planning import bind_image

    image = SimpleNamespace(shape=(1, 3, 13, 22))
    plan, _, _ = bind_image(image, (1, 3, 8, 10), ([13], [22]), (6, 6), (1, 1))
    origins = tuple(plan)
    expected = (
        (0, 0, 7, 8, 1, 1), (0, 8, 7, 14, 1, 1), (0, 14, 7, 22, 1, 1),
        (6, 0, 13, 8, 1, 1), (6, 8, 13, 14, 1, 1), (6, 14, 13, 22, 1, 1),
    )
    by_origin = {(y, x): window[:4] for (y, x, _), window in zip(origins, expected)}
    view = SimpleNamespace(
        plan=plan, step=(6, 6), output_sizes=((13, 22),), strides=((1, 1),),
        windows=lambda y, x, sides: (by_origin[(y, x)],),
    )
    engine = SimpleNamespace(inspect_image=lambda shape: view, replay_origins=origins)
    dense_output = torch.empty(1, 2, 13, 22, device="meta")
    dense = _get_tile_plan(engine, image, dense_output, None)
    assert dense.grid == (2, 3)
    assert dense.step == (6, 6)
    assert dense.windows == expected
    reduced = _get_tile_plan(engine, image, torch.empty(1, 2, 1, 1, device="meta"), None)
    assert reduced.windows is None
    masked = _get_tile_plan(engine, image, dense_output, object())
    assert masked.windows is None
    assert reduced.origins == dense.origins

    _report_tile_plan(engine, image, verbose=True)
    assert capsys.readouterr().out.splitlines() == [
        "Safe tile step=(6, 6), shifted boundary axes=(True, False)",
        "Tile starts: [(0, 0), (0, 6), (0, 12), (5, 0), (5, 6), (5, 12)]",
    ]


@pytest.mark.cpu_safe
def test_report_missing_and_verbose(capsys):
    """Read fixed gradient snapshots without constructing a linear layer."""
    values = {"weight": torch.zeros(1, 2), "bias": torch.zeros(1)}
    for value in values.values():
        value.requires_grad_()
    model = SimpleNamespace(named_parameters=values.items, parameters=values.values)
    grads = {name: torch.ones_like(p) for name, p in model.named_parameters()}
    assert not report_gradients(model, grads, {"weight": grads["weight"]}, verbose=True)
    text = capsys.readouterr().out
    assert "bias: FAIL MISSING gradient (normal)" in text
    assert "weight:" in text


@pytest.mark.cuda
def test_real_streaming_tensor_gradients(monkeypatch, gpu):
    import gradient_comparison as comparison
    from lightstream import prepare_streaming

    torch.manual_seed(7)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 1, bias=False))
    engine = prepare_streaming(
        model,
        tile_size=8,
        mean=[0, 0, 0],
        std=[1, 1, 1],
        normalize_on_gpu=False,
        statistics_on_cpu=False,
        saliency=True,
    )
    comparison.place_engine(engine, torch.device("cuda"), torch.float64)
    args = SimpleNamespace(
        input_grad=True,
        verbose=False,
        verbose_saliency_coordinates=False,
        diagnose_saliency_assembly=False,
    )
    observed = {}

    def capture_gradients(model, stream, normal, **kwargs):
        observed["stream"] = stream
        observed["normal"] = normal
        return True

    def capture_tensor(label, left, right):
        observed[label] = (left.detach().clone(), right.detach().clone())
        return True

    monkeypatch.setattr(comparison, "report_gradients", capture_gradients)
    monkeypatch.setattr(comparison, "report_tensor", capture_tensor)
    image = torch.rand(1, 3, 12, 12, dtype=torch.float64, device="cuda")
    run_comparison(engine, image, lambda outputs: outputs[0].square().sum(), args)
    torch.testing.assert_close(
        observed["stream"]["0.weight"], observed["normal"]["0.weight"]
    )
    torch.testing.assert_close(*observed["Input gradient"])
    assert observed["Input gradient"][0].is_cuda
    torch.testing.assert_close(*observed["Output 0"])


@pytest.mark.cuda
def test_real_masked_multioutput_gradients(monkeypatch, capsys, gpu):
    import gradient_comparison as comparison
    from lightstream import prepare_streaming
    from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
    from lightstream.core.defaults import production_registry
    from lightstream.core.reducers import MeanReducer

    class MaskedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 2, 1, bias=False)
            self.first = MeanReducer()
            self.second = MeanReducer()

        def forward(self, image, mask=None):
            x = self.conv(image)
            return self.first(x, mask=mask), self.second(x.square(), mask=mask)

    torch.manual_seed(7)
    # Keep the second head's exact formula with a fixture-local pointwise rule.
    registry = production_registry()
    registry.register_method("square", geometry=PointwiseGeometry())
    engine = prepare_streaming(
        MaskedModel(),
        registry=registry,
        tile_size=8,
        mean=[0, 0, 0],
        std=[1, 1, 1],
        normalize_on_gpu=False,
        statistics_on_cpu=False,
        saliency=True,
    )
    comparison.place_engine(engine, torch.device("cuda"), torch.float64)
    args = SimpleNamespace(
        input_grad=True,
        verbose=False,
        verbose_saliency_coordinates=False,
        diagnose_saliency_assembly=False,
    )
    observed = {}

    def capture_gradients(model, stream, normal, **kwargs):
        observed["stream"], observed["normal"] = stream, normal
        return True

    def capture_tensor(label, left, right):
        observed[label] = (left.detach().clone(), right.detach().clone())
        return True

    monkeypatch.setattr(comparison, "report_gradients", capture_gradients)
    monkeypatch.setattr(comparison, "report_tensor", capture_tensor)
    image = torch.rand(1, 3, 12, 12, dtype=torch.float64, device="cuda")
    mask = torch.ones(12, 12, dtype=torch.bool, device="cuda")
    mask[:3] = False
    run_comparison(
        engine,
        image,
        lambda outputs: sum(x.square().sum() for x in outputs),
        args,
        mask=mask,
    )
    report = capsys.readouterr().out
    assert "Safe tile step=(8, 8), shifted boundary axes=(True, True)" in report
    assert "Tile starts:" not in report
    torch.testing.assert_close(
        observed["stream"]["conv.weight"], observed["normal"]["conv.weight"]
    )
    torch.testing.assert_close(*observed["Input gradient"])
    assert observed["Input gradient"][0].is_cuda
    torch.testing.assert_close(*observed["Output 0"])
    torch.testing.assert_close(*observed["Output 1"])
    assert torch.count_nonzero(observed["Input gradient"][0][..., :3, :]) == 0


@pytest.mark.cpu_safe
def test_nat_mapping_strict_gradients_and_optimizer_deltas(capsys):
    from compare_grad_natformer import (
        _linear_shape,
        _mapped_names,
        _optimizer_deltas,
        _compare_named,
    )

    # Exercise the example's real name mapping and SGD update on standalone
    # tensors. This metadata fixture has no forward or backend dependency.
    def metadata(shapes):
        values = {
            name: torch.zeros(shape, requires_grad=True)
            for name, shape in shapes.items()
        }
        for value in values.values():
            value.grad = torch.ones_like(value)
        return SimpleNamespace(named_parameters=values.items, parameters=values.values)

    reference = metadata(
        {"norm.weight": (2,), "norm.bias": (2,), "head.weight": (1, 2), "head.bias": (1,)}
    )
    nchw = metadata({"norm.norm.weight": (2,), "norm.norm.bias": (2,)})
    mapping = _mapped_names(reference)
    assert mapping == {"norm.norm.weight": "norm.weight", "norm.norm.bias": "norm.bias"}

    def compare(label):
        normal = {
            name: value.grad
            for name, value in reference.named_parameters()
            if not name.startswith("head.")
        }
        tiled = {name: value.grad for name, value in nchw.named_parameters()}
        return _compare_named(label, normal, tiled, mapping, 0, 0, verbose=True)

    assert compare("matching")
    assert "compared=2/2 complete=True failures=0" in capsys.readouterr().out
    bias = dict(nchw.named_parameters())["norm.norm.bias"]
    bias.grad = None
    assert not compare("missing")
    assert "compared=1/2 complete=True failures=1" in capsys.readouterr().out
    bias.grad = torch.zeros_like(bias)
    assert not compare("different")
    assert "max_abs=1.000000e+00" in capsys.readouterr().out

    bias.grad = torch.ones_like(bias)
    delta = _optimizer_deltas(nchw, 0.125)
    for name in mapping:
        torch.testing.assert_close(delta[name], torch.full((2,), -0.125))
    matrix = torch.arange(6).reshape(2, 3)
    adapted = _linear_shape(matrix[:, :, None, None], matrix)
    assert adapted.shape == (2, 3)
    torch.testing.assert_close(adapted, matrix)


@pytest.mark.cpu_safe
@pytest.mark.parametrize("dtype", [None, torch.float32, torch.float64])
def test_sshr_reducer_accumulator_option(dtype, monkeypatch):
    """The constructor forwards its accumulator setting to every reducer."""
    from lightstream.models.sshr import model as sshr_model

    received = []

    def make_reducer(**kwargs):
        received.append(kwargs)
        return torch.nn.Identity()

    monkeypatch.setattr(sshr_model, "MeanReducer", make_reducer)
    instance = sshr_model.SSHR.__new__(sshr_model.SSHR)
    torch.nn.Module.__init__(instance)
    instance.loss_weights = (1, 1, 1, 1, 1)
    instance._init_reducers(dtype)
    assert len(received) == 5
    assert all(item == {"mask_resize": True, "accumulator_dtype": dtype} for item in received)


@pytest.mark.cpu_safe
def test_gradient_report_distinguishes_disconnected_and_one_sided(capsys):
    """Only explicitly disconnected parameters may be absent on both paths."""
    value = torch.zeros(1, requires_grad=True)
    model = SimpleNamespace(named_parameters=lambda: [("gate", value)], parameters=lambda: [value])
    assert report_gradients(model, {}, {}, expected_disconnected=lambda name: name == "gate")
    assert "intentionally disconnected" in capsys.readouterr().out
    assert not report_gradients(model, {"gate": torch.ones(1)}, {},
                                expected_disconnected=lambda name: name == "gate")
    assert "FAIL MISSING gradient (normal)" in capsys.readouterr().out


@pytest.mark.cpu_safe
def test_diagnostic_reports_review_and_invalid_tensors_fail(capsys):
    """Finite discrepancies need review; invalid data never establishes a pass."""
    assert report_tensor("Output 0", torch.tensor([1.0]), torch.tensor([2.0]))
    report = capsys.readouterr().out
    assert "Output 0: REVIEW" in report and "max abs diff=1.000000e+00" in report
    for left, right in ((torch.tensor([float('nan')]), torch.zeros(1)),
                        (torch.zeros(2), torch.zeros(1)),
                        (torch.zeros(1), torch.zeros(1, dtype=torch.float64))):
        assert not report_tensor("Input gradient", left, right)
        assert "Input gradient: FAIL" in capsys.readouterr().out

    finish_comparison(True)
    assert "Comparison: REVIEW" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        finish_comparison(False)
    assert "Comparison: FAIL" in capsys.readouterr().out


@pytest.mark.cpu_safe
def test_diagnostic_reports_all_names_and_exclusions(capsys):
    """List every selected error and distinguish frozen and filtered parameters."""
    values = {f"p{i}": torch.zeros(1, requires_grad=True) for i in range(12)}
    values["frozen"] = torch.zeros(1)
    values["filtered"] = torch.zeros(1, requires_grad=True)
    model = SimpleNamespace(named_parameters=values.items, parameters=values.values)
    grads = {name: torch.ones_like(value) for name, value in values.items()}
    assert report_gradients(model, grads, grads, name_filter=lambda name, p: name != "filtered")
    report = capsys.readouterr().out
    assert "Parameter gradients: REVIEW" in report
    assert all(f"  p{i}:" in report for i in range(12))
    assert "frozen: SKIPPED (frozen)" in report
    assert "filtered: SKIPPED (name filter)" in report
    grads["p0"] = torch.tensor([float('inf')])
    assert not report_gradients(model, grads, grads)
    assert "p0: FAIL INVALID" in capsys.readouterr().out


@pytest.mark.cpu_safe
def test_input_gradient_wrapper_and_missing_sides(capsys):
    """Only a single leading wrapper may be removed from input gradients."""
    reference = torch.zeros(1, 2)
    assert align_input_gradient(reference, reference) is reference
    assert align_input_gradient(torch.zeros(1, 1, 2), reference).shape == reference.shape
    for shape in ((0, 1, 2), (2, 1, 2), (1, 1, 1, 2), (1, 3)):
        assert align_input_gradient(torch.zeros(shape), reference) is None
        assert "Input gradient: FAIL shape mismatch" in capsys.readouterr().out
    assert missing_input_gradients(None, None)
    assert "FAIL MISSING streaming, normal" in capsys.readouterr().out
    assert missing_input_gradients(reference, None)
    assert "FAIL MISSING normal" in capsys.readouterr().out


@pytest.mark.cpu_safe
def test_nat_strict_reporting_requires_named_finite_gradients(capsys):
    """Empty sets, absent or nonfinite RPBs and missed tolerances fail."""
    from compare_grad_natformer import _compare_named, _compare_tensors, _rpb_gradients

    assert not _compare_named("parameters", {}, {}, None, 0, 0, verbose=False)
    assert "FAIL no named tensors selected" in capsys.readouterr().out
    empty = SimpleNamespace(named_parameters=lambda: [])
    assert not _rpb_gradients("full", empty)
    assert "FAIL no RPB parameters found" in capsys.readouterr().out
    parameter = torch.zeros(1, requires_grad=True)
    model = SimpleNamespace(named_parameters=lambda: [("layer.rpb", parameter)])
    assert not _rpb_gradients("full", model)
    assert "layer.rpb: FAIL missing RPB gradient" in capsys.readouterr().out
    parameter.grad = torch.tensor([float("nan")])
    assert not _rpb_gradients("full", model)
    assert "layer.rpb: FAIL nonfinite RPB gradient" in capsys.readouterr().out
    assert not _compare_tensors("output", torch.zeros(1), torch.ones(1), 0, 0)
    report = capsys.readouterr().out
    assert "FAIL" in report and "rtol=0 atol=0" in report


@pytest.mark.cpu_safe
def test_testnet_gate_uses_default_tanh_registration():
    """The shipped gate needs no fixture-local pointwise registration."""
    from lightstream.core.defaults import production_registry

    assert production_registry().resolve_module(torch.nn.Tanh) is not None
