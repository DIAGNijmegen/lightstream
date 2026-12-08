"""Bounded real two-rank CPU Gloo integration through Lightning Trainer."""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch


WORKER = Path(__file__).with_name("_lightning_gloo_worker.py")


def _run_lightning_pair(stage, cache_path, result_dir, timeout=120):
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            "--module",
            "tests.modules._lightning_gloo_worker",
            str(cache_path),
            str(result_dir),
            stage,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=os.name != "nt",
        cwd=WORKER.parents[2],
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        try:
            stdout, stderr = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", "launcher did not exit after termination"
        pytest.fail(f"torchrun exceeded {timeout}s for {stage}:\n{stdout}\n{stderr}")
    assert process.returncode == 0, f"torchrun failed for {stage}:\n{stdout}\n{stderr}"
    rows = [
        json.loads(Path(result_dir, f"{stage}-rank-{rank}.json").read_text(encoding="utf-8"))
        for rank in range(2)
    ]
    return rows


def test_two_process_lightning_gloo_cache_and_failure_handshakes(tmp_path):
    cache_path = tmp_path / "geometry.pt"
    cold = _run_lightning_pair("cold", cache_path, tmp_path)
    warm = _run_lightning_pair("warm", cache_path, tmp_path)

    stale_cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    stale_cache["tile_cache_metadata"]["model_class_name"] = "stale-model-signature"
    torch.save(stale_cache, cache_path)
    stale = _run_lightning_pair("stale", cache_path, tmp_path)

    malformed_cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    malformed_cache.pop("tile_output_shape", None)
    torch.save(malformed_cache, cache_path)
    malformed = _run_lightning_pair("malformed", cache_path, tmp_path)

    for rows in (cold, stale, malformed):
        assert [row["measurements"] for row in rows] == [1, 0]
        assert [row["probes"] for row in rows] == [1, 0]
        assert [row["conversions"] for row in rows] == [1, 1]
        assert [row["cache_loads"] for row in rows] == [1, 0]
        assert [row["output_shape"] for row in rows] == [[1, 2, 16, 16]] * 2
        assert all(row["error"] is None for row in rows), rows

    assert [row["measurements"] for row in warm] == [0, 0]
    assert [row["probes"] for row in warm] == [1, 0]
    assert [row["conversions"] for row in warm] == [1, 1]
    assert [row["cache_loads"] for row in warm] == [1, 0]
    assert all(row["error"] is None for row in warm), warm

    rank0_failure = _run_lightning_pair("rank0-failure", cache_path, tmp_path)
    for row in rank0_failure:
        assert row["error"] and "Rank 0 failed" in row["error"]
        assert "injected rank-zero probe failure" in row["error"]

    peer_failure = _run_lightning_pair("peer-failure", cache_path, tmp_path)
    assert [row["measurements"] for row in peer_failure] == [0, 0]
    for row in peer_failure:
        assert row["error"] and "Streaming installation failed" in row["error"]
        assert "Invalid broadcast tile cache; peer cannot measure geometry" in row["error"]



def test_two_process_builder_failure_is_shared_before_preparation(tmp_path):
    rows = _run_lightning_pair("builder-failure", tmp_path / "geometry.pt", tmp_path)
    for row in rows:
        assert "Streaming model construction failed" in row["error"]
        assert "injected rank-one builder failure" in row["error"]
        assert row["probes"] == row["measurements"] == 0
