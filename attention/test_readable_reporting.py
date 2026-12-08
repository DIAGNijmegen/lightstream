"""Regression checks for human-facing report formats and saved details."""

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from full_nat_mini_flex import accuracy_rows, save_report
from readable_reporting import markdown_table, render_table


class ReadableReportingRegression(unittest.TestCase):
    def report(self, status="pass", low=None):
        return {
            "kind": "fp64_primary_with_low_precision_diagnostics",
            "status": status,
            "weights": "pretrained",
            "runtime": {"gpu": "RTX test"},
            "primary_fp64": {
                "status": "baseline_only" if status == "baseline_only" else status,
                "execution": {"natten_reference": "gemm"},
                "comparisons": {
                    "forward.stage_0": {"max_abs": 1e-14},
                    "forward.logits": {"max_abs": 2e-14},
                    "grad.input": {"max_abs": 3e-14},
                    "grad.block.weight": {"max_abs": 4e-14},
                },
                "sgd_delta_comparisons": {"block.weight": {"max_abs": 5e-14}},
                "natten_gradient_summary": {"parameter_count": 1, "gradient_count": 1, "rpb": {}},
                "flex_gradient_summary": None if status == "baseline_only" else {"parameter_count": 1, "gradient_count": 1, "rpb": {"level.rpb": {"finite": True}}},
                "failures": ["test failure"] if status == "fail" else [],
            },
            "low_precision_reports": low or [],
        }

    def test_tables_are_readable_plain_text_and_markdown(self):
        self.assertIn("| Name | Status |", markdown_table(["Name", "Status"], [["FP64", "PASS"]]))
        text = render_table(["Name", "Status"], [["FP64", "PASS"]])
        self.assertIn("FP64", text)
        self.assertIn("PASS", text)
        self.assertNotIn("{", text)

    def test_summary_statuses_are_informational_and_compact(self):
        unsupported = {"dtype": "float32", "status": "diagnostic_error", "error": "backend unavailable"}
        rows = accuracy_rows(self.report("pass", [unsupported]))
        self.assertEqual(rows[0][0], "FP64 primary")
        self.assertEqual(rows[0][1], "2.000e-14")  # logits output delta
        self.assertEqual(rows[0][2], "1.000e-14")  # stage delta excludes logits
        self.assertIn("PASS", rows[0][-1])
        self.assertIn("ERROR", rows[1][-1])
        self.assertIn("NON-GATING", rows[1][-1])
        baseline = accuracy_rows(self.report("baseline_only"))
        self.assertIn("INFO", baseline[0][-1])

    def test_save_writes_json_csv_markdown_and_no_json_to_stdout(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp_dir:
            target = Path(temp_dir) / "result.json"
            report = self.report("fail")
            output = StringIO()
            with redirect_stdout(output):
                save_report(report, str(target))
            stdout = output.getvalue()
            self.assertIn("FP64 tolerance gate: FAIL", stdout)
            self.assertNotIn('"primary_fp64"', stdout)
            self.assertIn("Saved Markdown:", stdout)
            saved = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "fail")
            with target.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
                csv_rows = list(csv.reader(stream))
            self.assertEqual(csv_rows[0], ["Precision", "Max output Δ", "Max stage Δ", "Max input grad Δ", "Max parameter grad Δ", "Max actual SGD Δ", "Status"])
            markdown = target.with_suffix(".md").read_text(encoding="utf-8")
            self.assertIn("| FP64 primary |", markdown)

    def test_default_destination_is_created_and_timestamped(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp_dir:
            destination = Path(temp_dir) / "results" / "full_nat_mini_20261206T000000000000Z.json"
            with patch("full_nat_mini_flex.report_path", return_value=destination):
                with redirect_stdout(StringIO()):
                    save_report(self.report(), None)
            self.assertTrue(destination.is_file())
            self.assertTrue(destination.with_suffix(".csv").is_file())
            self.assertTrue(destination.with_suffix(".md").is_file())


if __name__ == "__main__":
    unittest.main()
