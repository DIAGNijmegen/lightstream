"""Exercise the shared comparison runner with tensor and masked outputs."""

import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from gradient_comparison import report_gradients, run_comparison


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

    def __call__(self, image, **kwargs):
        with torch.no_grad():
            return self.stream_module(image, **kwargs)

    def backward(self, image, grad, **kwargs):
        outputs = self.stream_module(image, **kwargs)
        torch.autograd.backward(outputs, grad)

    def disable(self):
        pass


@pytest.mark.parametrize("multiple", [False, True])
def test_runner_tensor_and_masked_multioutput(multiple, capsys):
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


def test_report_missing_and_verbose(capsys):
    model = torch.nn.Linear(2, 1)
    grads = {name: torch.ones_like(p) for name, p in model.named_parameters()}
    report_gradients(model, grads, {"weight": grads["weight"]}, verbose=True)
    text = capsys.readouterr().out
    assert "bias: MISSING gradient (normal)" in text
    assert "weight:" in text


def test_real_streaming_tensor_gradients(monkeypatch):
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
        saliency=True,
    )
    comparison.place_engine(engine, torch.device("cpu"), torch.float64)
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

    def capture_tensor(label, left, right):
        observed[label] = (left.detach().clone(), right.detach().clone())

    monkeypatch.setattr(comparison, "report_gradients", capture_gradients)
    monkeypatch.setattr(comparison, "report_tensor", capture_tensor)
    image = torch.rand(1, 3, 12, 12, dtype=torch.float64)
    run_comparison(engine, image, lambda outputs: outputs[0].square().sum(), args)
    torch.testing.assert_close(
        observed["stream"]["0.weight"], observed["normal"]["0.weight"]
    )
    torch.testing.assert_close(*observed["Input gradient"])


def test_real_masked_multioutput_gradients(monkeypatch):
    import gradient_comparison as comparison
    from lightstream import prepare_streaming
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
    engine = prepare_streaming(
        MaskedModel(),
        tile_size=8,
        mean=[0, 0, 0],
        std=[1, 1, 1],
        normalize_on_gpu=False,
        saliency=True,
    )
    comparison.place_engine(engine, torch.device("cpu"), torch.float64)
    args = SimpleNamespace(
        input_grad=True,
        verbose=False,
        verbose_saliency_coordinates=False,
        diagnose_saliency_assembly=False,
    )
    observed = {}

    def capture_gradients(model, stream, normal, **kwargs):
        observed["stream"], observed["normal"] = stream, normal

    def capture_tensor(label, left, right):
        observed[label] = (left.detach().clone(), right.detach().clone())

    monkeypatch.setattr(comparison, "report_gradients", capture_gradients)
    monkeypatch.setattr(comparison, "report_tensor", capture_tensor)
    image = torch.rand(1, 3, 12, 12, dtype=torch.float64)
    mask = torch.ones(12, 12, dtype=torch.bool)
    mask[:3] = False
    run_comparison(
        engine,
        image,
        lambda outputs: sum(x.square().sum() for x in outputs),
        args,
        mask=mask,
    )
    torch.testing.assert_close(
        observed["stream"]["conv.weight"], observed["normal"]["conv.weight"]
    )
    torch.testing.assert_close(*observed["Input gradient"])


def test_nat_mapping_strict_gradients_and_optimizer_deltas(capsys):
    from compare_grad_natformer import (
        _linear_shape,
        _mapped_names,
        _optimizer_deltas,
        _parameter_comparison,
    )

    reference = torch.nn.Module()
    reference.norm = torch.nn.LayerNorm(2)
    reference.head = torch.nn.Linear(2, 1)
    nchw = torch.nn.Module()
    nchw.norm = torch.nn.Module()
    nchw.norm.norm = torch.nn.LayerNorm(2)
    mapping = _mapped_names(reference)
    assert mapping == {"norm.norm.weight": "norm.weight", "norm.norm.bias": "norm.bias"}
    for model in (reference, nchw):
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
    ok, _ = _parameter_comparison("matching", reference, nchw, mapping, 0, 0)
    assert ok
    nchw.norm.norm.bias.grad = None
    ok, _ = _parameter_comparison("missing", reference, nchw, mapping, 0, 0)
    assert not ok and "MISSING GRADIENT" in capsys.readouterr().out
    nchw.norm.norm.bias.grad = torch.ones_like(nchw.norm.norm.bias)
    delta = _optimizer_deltas(nchw, 0.125)
    torch.testing.assert_close(delta["norm.norm.weight"], torch.full((2,), -0.125))
    assert _linear_shape(torch.ones(2, 3, 1, 1), torch.ones(2, 3)).shape == (2, 3)
