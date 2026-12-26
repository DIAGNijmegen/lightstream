"""Non-model regression cases for failure classification and localization."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.helpers.equivalence import Result, assert_equivalent
from tests.helpers.numerical_diagnostics import reduction_evidence


pytestmark = pytest.mark.cpu_safe


def test_worst_violation_uses_the_local_allowance():
    """Neither the first mismatch nor the largest absolute delta need be worst."""
    left = Result(torch.tensor([100., 0., 1.]), None, {})
    right = Result(torch.tensor([120., 2., 1.]), None, {})
    with pytest.raises(AssertionError, match=r"output: mismatch at \(1,\).*outside=2/3"):
        assert_equivalent(left, right, rtol=0.1, atol=0.1, tile_shape=(1, 1, 1, 3))


def test_matching_infinities_still_fail():
    value = Result(torch.tensor([float("inf")]), None, {})
    with pytest.raises(AssertionError, match="nonfinite"):
        assert_equivalent(value, value, rtol=1e-9, atol=1e-11, tile_shape=(1, 1, 1, 1))


def test_equal_totals_do_not_hide_moved_contributions():
    def trace(products):
        terms = np.array([products], dtype=np.float64)
        call = SimpleNamespace(gradient=terms, samples=np.ones_like(terms),
                               window=np.s_[:, :])
        return SimpleNamespace(calls=[call])

    a = trace([1, -1])
    b = trace([-1, 1])
    assert "unresolved" in reduction_evidence(a, b, 0, 1e-12, None)
    evidence = reduction_evidence(a, a, 0, 1e-12, None)
    assert "consistent with reduction order" in evidence
    assert "condition=inf" in evidence
