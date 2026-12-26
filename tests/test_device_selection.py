"""Check device marker classification without running a model."""

from pathlib import Path

import pytest

from tests.conftest import _is_unclassified

pytestmark = pytest.mark.cpu_safe
pytest_plugins = ["pytester"]


def test_device_classification():
    """Audited and unknown items are classified separately."""
    class Item:
        def __init__(self, names):
            self.names = names

        def get_closest_marker(self, name):
            return name if name in self.names else None

    assert _is_unclassified(Item(set()))
    for marker in ("cpu_safe", "cuda", "natten"):
        assert not _is_unclassified(Item({marker}))


def test_pytest_marker_selection(pytester):
    """Exercise pytest filtering on synthetic, non-model test cases."""
    pytester.makeini("[pytest]\naddopts = -m cpu_safe\nmarkers =\n    cpu_safe\n    cuda\n    natten\n    legacy\n")
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text())
    pytester.makepyfile(
        test_cases="""
import pytest
@pytest.mark.cpu_safe
def test_cpu(): pass
@pytest.mark.cuda
def test_cuda(): pass
@pytest.mark.cuda
@pytest.mark.natten
def test_natten(): pass
def test_unknown(): pass
"""
    )
    pytester.runpytest("-q").assert_outcomes(passed=1, deselected=3)
    pytester.runpytest("-q", "-m", "cuda").assert_outcomes(passed=2, deselected=2)
    pytester.runpytest("-q", "-m", "natten").assert_outcomes(passed=1, deselected=3)
    pytester.runpytest("-q", "-m", "legacy").assert_outcomes(passed=1, deselected=3)
    pytester.runpytest("-q", "-m", "").assert_outcomes(passed=4)
