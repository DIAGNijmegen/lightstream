"""Owner-run GEMM-on accuracy evidence and separately supplied error budgets."""

import copy
import json
import math
import os
from pathlib import Path

import pytest
import torch
from torch import nn

from lightstream.core.engine.streaming_engine import StreamingEngine
from lightstream.core.layers import NeighborhoodAttention2D
from tests.layers.test_natten_fp64_routes import _differentiate, _explicit_model
from tests.layers.test_streamingneighborhoodattention import (
    _make_natten,
    _natten_diagnostic_disable_tf32,
    _natten_diagnostic_gemm_route,
    _natten_diagnostic_ieee_fp32,
    _parity_registry,
    natten_backend,
)


_COMPARISONS = ("full_vs_fp64", "stream_vs_fp64", "stream_vs_full")
_KINDS = ("output", "input", "parameter")
_STRICT_RTOL = 2e-4
_STRICT_ATOL = 2e-5


def _validate_budget(data):
    """Validate explicit limits without assigning an unapproved default."""
    if not isinstance(data, dict) or set(data) != set(_COMPARISONS):
        raise ValueError(f"budget must contain exactly {list(_COMPARISONS)}")
    for comparison in _COMPARISONS:
        groups = data[comparison]
        if not isinstance(groups, dict) or set(groups) != set(_KINDS):
            raise ValueError(f"{comparison} must contain exactly {list(_KINDS)}")
        for kind in _KINDS:
            limits = groups[kind]
            if not isinstance(limits, dict) or set(limits) != {"atol", "rtol"}:
                raise ValueError(f"{comparison}.{kind} needs atol and rtol")
            for name in ("atol", "rtol"):
                value = limits[name]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{comparison}.{kind}.{name} must be a number")
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{comparison}.{kind}.{name} must be finite and nonnegative")
    return data


@pytest.mark.cpu_safe
def test_gemm_accuracy_budget_requires_complete_finite_limits():
    valid = {
        comparison: {kind: {"atol": 0.0, "rtol": 0.0} for kind in _KINDS}
        for comparison in _COMPARISONS
    }
    assert _validate_budget(valid) is valid
    missing = copy.deepcopy(valid)
    del missing["stream_vs_fp64"]["parameter"]
    with pytest.raises(ValueError, match="stream_vs_fp64"):
        _validate_budget(missing)
    invalid = copy.deepcopy(valid)
    invalid["full_vs_fp64"]["input"]["atol"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        _validate_budget(invalid)


def _comparison_metrics(actual, expected):
    """Summarize every element and retain the original strict-bound count."""
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    actual, expected = actual.detach().double(), expected.detach().double()
    difference = (actual - expected).abs()
    scale = expected.abs()
    flat = int(difference.argmax().item())
    indices = []
    for size in reversed(difference.shape):
        indices.append(flat % size)
        flat //= size
    index = tuple(reversed(indices))
    strict_allowance = _STRICT_ATOL + _STRICT_RTOL * scale
    away_from_zero = scale > _STRICT_ATOL
    relative = difference[away_from_zero] / scale[away_from_zero]
    return {
        "elements": actual.numel(),
        "max_abs": difference.max().item(),
        "p99_abs": torch.quantile(difference.flatten(), 0.99).item(),
        "max_relative_away_from_zero": relative.max().item() if relative.numel() else None,
        "relative_reference_cutoff": _STRICT_ATOL,
        "strict_mismatches": int((difference > strict_allowance).sum().item()),
        "max_strict_allowance_multiple": (difference / strict_allowance).max().item(),
        "max_abs_index": index,
        "actual_at_max": actual[index].item(),
        "reference_at_max": expected[index].item(),
    }


def _check_comparison(label, actual, expected, budget):
    """Record all errors; return failures only for an explicitly supplied budget."""
    assert actual.keys() == expected.keys()
    failures = []
    for name in actual:
        expected_dtype = torch.float32 if label == "stream_vs_full" else torch.float64
        assert actual[name].dtype == torch.float32, f"{label}.{name}: unexpected actual dtype"
        assert expected[name].dtype == expected_dtype, f"{label}.{name}: unexpected reference dtype"
        kind = name if name in {"output", "input"} else "parameter"
        metrics = _comparison_metrics(actual[name], expected[name])
        record = {
            "comparison": label, "tensor": name, "kind": kind,
            "actual_dtype": str(actual[name].dtype),
            "reference_dtype": str(expected[name].dtype), **metrics,
        }
        if budget is not None:
            limits = budget[label][kind]
            actual64 = actual[name].detach().double()
            expected64 = expected[name].detach().double()
            allowed = limits["atol"] + limits["rtol"] * expected64.abs()
            count = int(((actual64 - expected64).abs() > allowed).sum().item())
            record.update({"budget": limits, "budget_mismatches": count})
            if count:
                failures.append(f"{label}.{name}: {count} elements exceed {limits}")
        print("NATTEN_ACCURACY_REVIEW " + json.dumps(record, sort_keys=True))
    return failures


@pytest.mark.cpu_safe
def test_gemm_accuracy_budget_detects_exceedance():
    budget = {
        comparison: {kind: {"atol": 0.0, "rtol": 0.0} for kind in _KINDS}
        for comparison in _COMPARISONS
    }
    reference = {"output": torch.tensor([0.0, 0.5], dtype=torch.float64)}
    matching = {"output": torch.tensor([0.0, 0.5], dtype=torch.float32)}
    differing = {"output": torch.tensor([0.0, 0.75], dtype=torch.float32)}
    assert _check_comparison("full_vs_fp64", matching, reference, budget) == []
    failures = _check_comparison("full_vs_fp64", differing, reference, budget)
    assert len(failures) == 1 and "1 elements" in failures[0]


_CASES = (
    pytest.param(((3, 1),), (17, 19), (8, 9), (6, 7), id="single-k3-tile-a"),
    pytest.param(((3, 1),), (17, 19), (9, 10), (7, 8), id="single-k3-tile-b"),
    pytest.param(((3, 2),), (19, 22), (11, 12), (7, 8), id="single-k3-d2"),
    pytest.param(((7, 1),), (20, 24), (13, 16), (7, 10), id="single-k7"),
    pytest.param(((3, 1), (3, 1)), (16, 19), (9, 11), (5, 7), id="two-k3"),
    pytest.param(((7, 1), (7, 1)), (23, 27), (17, 19), (5, 7), id="two-k7"),
    pytest.param(((7, 1), (7, 2)), (29, 33), (23, 25), (5, 7), id="two-k7-d2"),
)


@pytest.mark.cuda
@pytest.mark.natten
@pytest.mark.parametrize("layers,image_shape,tile_hw,query_shape", _CASES)
@pytest.mark.parametrize("seed", [1401, 1402])
def test_gemm_on_accuracy_evidence(
    natten_backend, layers, image_shape, tile_hw, query_shape, seed
):
    """Measure GEMM-on errors or enforce a separately supplied accuracy budget."""
    required = {
        "LIGHTSTREAM_REQUIRE_NATTEN": "1",
        "LIGHTSTREAM_NATTEN_DIAGNOSTIC_IEEE": "1",
        "LIGHTSTREAM_NATTEN_DISABLE_TF32": "1",
        "LIGHTSTREAM_NATTEN_GEMM_ROUTE": "on",
    }
    for name, value in required.items():
        if os.environ.get(name) != value:
            pytest.fail(f"{name} must be {value!r} for this accuracy selection")
    assert natten_backend.is_gemm_na_enabled()
    assert not natten_backend.is_tf32_in_gemm_na_enabled()
    if natten_backend.is_fna_enabled() or natten_backend.is_fused_na_enabled():
        pytest.fail("disable fused NATTEN routes before collecting GEMM accuracy evidence")
    budget_path = os.environ.get("LIGHTSTREAM_NATTEN_ACCURACY_BUDGET")
    if budget_path:
        budget = _validate_budget(json.loads(Path(budget_path).read_text(encoding="utf-8")))
    else:
        budget = None

    torch.manual_seed(seed)
    def make_layer(spec):
        kernel, dilation = spec
        return NeighborhoodAttention2D(attention=_make_natten(
            natten_backend, channels=8, heads=2, kernel_size=kernel, dilation=dilation
        ))
    modules = [make_layer(spec) for spec in layers]
    base = modules[0] if len(modules) == 1 else nn.Sequential(*modules)
    image = torch.randn(1, 8, *image_shape, device="cuda", dtype=torch.float32)
    upstream = torch.randn_like(image)
    print("NATTEN_ACCURACY_CONFIG " + json.dumps({
        "revision": os.environ.get("LIGHTSTREAM_EVIDENCE_REVISION", "not supplied"),
        "seed": seed, "layers": layers, "image_shape": image_shape, "tile_hw": tile_hw,
        "query_shape": query_shape, "dtype": str(image.dtype),
        "gpu": torch.cuda.get_device_name(image.device), "torch": torch.__version__,
        "cuda": torch.version.cuda, "natten": natten_backend.__version__,
        "gemm": natten_backend.is_gemm_na_enabled(),
        "natten_tf32": natten_backend.is_tf32_in_gemm_na_enabled(),
        "fna": natten_backend.is_fna_enabled(), "fused_na": natten_backend.is_fused_na_enabled(),
        "budget_file": budget_path,
    }, sort_keys=True))

    reference = _differentiate(_explicit_model(base), image.double(), upstream.double())
    tiled_reference = _differentiate(
        _explicit_model(base), image.double(), upstream.double(), query_shape
    )
    for name in reference:
        torch.testing.assert_close(
            tiled_reference[name], reference[name], rtol=_STRICT_RTOL, atol=_STRICT_ATOL, msg=name
        )
    native = _differentiate(copy.deepcopy(base), image, upstream)
    registry = _parity_registry() if any(dilation == 2 for _, dilation in layers) else None
    engine = StreamingEngine(
        copy.deepcopy(base), tile_shape=(1, 8, *tile_hw), registry=registry,
        copy_to_gpu=True, statistics_on_cpu=False,
    )
    stream_input = image.detach().clone().requires_grad_(True)
    stream_output = engine(stream_input)
    engine.backward(stream_input, upstream)
    streamed = {"output": stream_output.detach(), "input": stream_input.grad.detach()}
    for name, parameter in engine.stream_module.named_parameters():
        assert parameter.grad is not None, f"missing streaming parameter gradient {name}"
        streamed[name] = parameter.grad.detach()

    failures = []
    for label, actual, expected in (
        ("full_vs_fp64", native, reference),
        ("stream_vs_fp64", streamed, reference),
        ("stream_vs_full", streamed, native),
    ):
        failures.extend(_check_comparison(label, actual, expected, budget))
    if budget is None:
        pytest.skip("REVIEW: no approved GEMM-on accuracy budget supplied")
    if failures:
        pytest.fail("GEMM-on accuracy budget exceeded: " + "; ".join(failures))
    print("NATTEN_ACCURACY_PASS: all explicitly supplied limits satisfied")
