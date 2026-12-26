"""Only exact, complete selections may be counted as verified."""

import xml.etree.ElementTree as ET

import pytest

from planning.refactor.interactive_gpu import GROUPS, summarize


pytestmark = pytest.mark.cpu_safe


@pytest.mark.parametrize("problem", ["none", "skipped", "failure", "missing", "extra", "exit"])
def test_summary_requires_all_requested_cases(tmp_path, problem):
    group = GROUPS["smoke"]
    root = ET.Element("testsuites")
    suite = ET.SubElement(root, "testsuite")
    for node in group.nodes:
        case = ET.SubElement(suite, "testcase", name=node.split("::")[-1])
    if problem in ("skipped", "failure"):
        ET.SubElement(case, problem, message="diagnostic")
    elif problem == "missing":
        suite.remove(case)
    elif problem == "extra":
        ET.SubElement(suite, "testcase", name="unexpected")
    report = tmp_path / "report.xml"
    ET.ElementTree(root).write(report)
    result = {"exit_code": int(problem == "exit"), "status": "unverified"}
    summarize(report, group, result)
    expected = {"none": "passed", "failure": "failed"}.get(problem, "unverified")
    assert result["status"] == expected


def test_groups_are_unique_bounded_subsets():
    full = set(GROUPS["full"].nodes)
    metadata = GROUPS["preparation"]
    assert metadata.seconds == 120
    assert len(full) == 36
    assert len(metadata.nodes) == 4
    assert full.isdisjoint(metadata.nodes)
    expected = {
        "tests/preparation/test_analytical_setup_cuda.py::"
        f"test_analytical_setup_matches_independent_cuda_metadata[{width}-{case}]"
        for width in (8, 12)
        for case in ("multi_output", "fused_mask")
    }
    assert set(metadata.nodes) == expected
    for name, group in GROUPS.items():
        assert 0 < group.seconds <= 600
        assert len(set(group.nodes)) == len(group.nodes)
        if name != "preparation":
            assert set(group.nodes) <= full
        assert all("::test_" in node and "natten" not in node for node in group.nodes)
