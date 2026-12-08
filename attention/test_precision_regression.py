"""Tiny regression checks for the FP64 comparison gate."""

import unittest

import torch

from full_nat_mini_flex import harness_exit_code, tensor_metrics, tolerance_check


class FP64PrecisionRegression(unittest.TestCase):
    def test_sub_fp32_perturbation_is_not_erased(self):
        expected = torch.tensor([1.0], dtype=torch.float64)
        actual = expected + 2.0**-25
        self.assertEqual(actual.float().item(), expected.float().item())
        self.assertGreater(tensor_metrics(actual, expected)["max_abs"], 0.0)
        check = tolerance_check(actual, expected, rtol=1e-8, atol=1e-10)
        self.assertFalse(check["isclose"])

    def test_metrics_keep_fp64_dtypes(self):
        value = torch.ones(1, dtype=torch.float64)
        metrics = tensor_metrics(value, value.clone())
        self.assertEqual(metrics["actual_dtype"], "torch.float64")
        self.assertEqual(metrics["expected_dtype"], "torch.float64")

    def test_shape_mismatch_does_not_broadcast(self):
        check = tolerance_check(torch.ones(1, dtype=torch.float64), torch.ones(2, dtype=torch.float64), rtol=1e-8, atol=1e-10)
        self.assertFalse(check["isclose"])
        self.assertIn("shape_mismatch", check)

    def test_primary_failure_controls_exit_code(self):
        self.assertEqual(harness_exit_code("fail", []), 1)

    def test_optional_diagnostic_error_is_non_gating(self):
        self.assertEqual(harness_exit_code("pass", [{"dtype": "float16", "status": "diagnostic_error"}]), 0)


if __name__ == "__main__":
    unittest.main()
