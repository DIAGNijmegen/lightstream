"""Check tiling CLI metadata without importing model code or initializing CUDA."""

import argparse
import sys
from importlib import import_module
from types import SimpleNamespace

import pytest

from examples.tiling._options import COMPARISONS, add_comparison_arguments, comparison_options, validate_options


pytestmark = pytest.mark.cpu_safe
ENTRY_POINTS = ("cnn", "resnet", "convnext", "nat", "segment", "sshr")


def test_only_analytical_against_untiled():
    """Default and explicit selection share a single independent PyTorch reference."""
    parser = argparse.ArgumentParser()
    add_comparison_arguments(parser)
    assert COMPARISONS == {"analytical-vs-untiled": ("analytical", "untiled")}
    defaults = parser.parse_args([])
    assert defaults.device == "cuda"
    expected = comparison_options(parser, defaults)
    assert expected["comparisons"] == ("analytical-vs-untiled",)
    assert (expected["atol"], expected["rtol"]) == (1e-11, 1e-10)
    explicit = parser.parse_args(["--compare", "analytical-vs-untiled"] * 2)
    assert comparison_options(parser, explicit) == expected
    with pytest.raises(ValueError, match="old revision"):
        validate_options(("analytical-vs-legacy",), 0, 0)
    with pytest.raises(ValueError, match="analytical-vs-untiled"):
        validate_options(("analytical-vs-analytical",), 0, 0)


@pytest.mark.parametrize("arguments", [
    ["--compare", "legacy-vs-untiled"],
    ["--compare", "analytical-vs-untiled", "--compare", "analytical-vs-legacy"],
    ["--legacy-cache-device", "cuda"],
    ["--legacy-cache-progress"],
    ["--no-legacy-cache-progress"],
    ["--repeat-legacy"],
    ["--diagnose-cuda"],
])
def test_retired_options_give_migration_guidance(arguments, capsys):
    """Reject every measured-only switch even when a valid pair is present."""
    parser = argparse.ArgumentParser()
    add_comparison_arguments(parser)
    with pytest.raises(SystemExit) as error:
        parser.parse_args(arguments)
    assert error.value.code == 2
    assert "old revision" in capsys.readouterr().err


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_entry_point_preflight(name, monkeypatch, capsys):
    """Exercise each CLI up to a synthetic unavailable-device error only."""
    # Block model dependencies even if a future edit moves an import ahead of preflight.
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for dependency in ("timm", "torchvision", "natten", "lightstream", "examples.tiling._comparison"):
        monkeypatch.setitem(sys.modules, dependency, None)
    unavailable = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", unavailable)
    script = import_module(f"examples.tiling.compare_analytical_{name}")

    for arguments, message in (
        (["--compare", "legacy-vs-untiled"], "old revision"),
        (["--device", "cpu"], "invalid choice"),
        ([], "requires an available CUDA device"),
    ):
        monkeypatch.setattr(sys, "argv", [name, *arguments])
        with pytest.raises(SystemExit) as error:
            script.main()
        assert error.value.code == 2
        assert message in capsys.readouterr().err


@pytest.mark.parametrize("arguments", [["--atol", "-1"], ["--rtol", "nan"], ["--atol", "inf"]])
def test_invalid_tolerance_fails_before_cuda(arguments, capsys):
    """Reject values that could invalidate a strict FP64 comparison."""
    parser = argparse.ArgumentParser()
    add_comparison_arguments(parser)
    with pytest.raises(SystemExit) as error:
        comparison_options(parser, parser.parse_args(arguments))
    assert error.value.code == 2
    assert "finite and nonnegative" in capsys.readouterr().err
