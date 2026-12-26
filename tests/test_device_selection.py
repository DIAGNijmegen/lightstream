"""Static device classification checks; no network or model is executed."""

from tests.conftest import _device_marks

pytest_plugins = ["pytester"]


def test_device_classification():
    """Default, explicit GPU, parametrized, and unaudited IDs stay distinct."""
    registry = "tests/preparation/test_registry.py::test_exact_inherited_and_ambiguous"
    engine = "tests/engine/test_engine_config_cache.py::test_backward_replay_uses_autocast_only_for_low_precision"
    attention = "tests/layers/test_natten_gpu_smoke.py::test_direct_engine_real_natten_cuda_forward_backward"
    assert _device_marks(registry) == ("cpu_safe",)
    assert _device_marks(engine + "[dtype0]") == ("cuda",)
    assert _device_marks(attention) == ("cuda", "natten")
    assert _device_marks("tests/models/test_saliency.py::test_unknown") == ("legacy",)
    assert _device_marks(registry + "_extra") == ("legacy",)


def test_pytest_marker_selection(pytester):
    """Exercise pytest's real marker filtering using synthetic empty tests."""
    from pathlib import Path

    pytester.makeini("[pytest]\naddopts = -m cpu_safe\nmarkers =\n    cpu_safe\n    cuda\n    natten\n    legacy\n")
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text())
    for path, name in (
        ("tests/preparation/test_registry.py", "test_exact_inherited_and_ambiguous"),
        ("tests/engine/test_engine_config_cache.py", "test_backward_replay_uses_autocast_only_for_low_precision"),
        ("tests/layers/test_natten_gpu_smoke.py", "test_direct_engine_real_natten_cuda_forward_backward"),
        ("tests/test_unclassified.py", "test_unclassified"),
    ):
        target = pytester.path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"def {name}():\n    pass\n")
    pytester.runpytest("-q").assert_outcomes(passed=1, deselected=3)
    pytester.runpytest("-q", "-m", "cuda").assert_outcomes(passed=2, deselected=2)
    pytester.runpytest("-q", "-m", "natten").assert_outcomes(passed=1, deselected=3)
    pytester.runpytest("-q", "-m", "legacy").assert_outcomes(passed=1, deselected=3)
    pytester.runpytest("-q", "-m", "").assert_outcomes(passed=4)
