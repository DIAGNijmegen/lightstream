"""Owner-only bounded symbolic preparation and separate CUDA prediction."""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from lightstream._tile_cache_store import TileCacheStore


WORKER = Path(__file__).with_name("_lightning_gloo_worker.py")
pytestmark = [
    pytest.mark.skipif(
        os.environ.get("LIGHTSTREAM_RUN_GLOO") != "1",
        reason="owner-only two-rank checks require LIGHTSTREAM_RUN_GLOO=1",
    ),
    pytest.mark.skipif(
        not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
        reason="torch.distributed with Gloo is required",
    ),
]


def _run_lightning_pair(stage, cache_path, result_dir, timeout=120):
    """Start a standalone group and bound teardown even if a rank hangs."""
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
        env=os.environ.copy() if stage == "cuda-predict" else dict(os.environ, CUDA_VISIBLE_DEVICES=""),
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], timeout=10, check=False)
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
    assert [row["rank"] for row in rows] == [0, 1]
    assert all(row["stage"] == stage and not row["probes"] for row in rows), rows
    return rows


def _success(stage, path, *, generated):
    """Both ranks trace and install. One rank owns propagation and disk I/O."""
    rows = _run_lightning_pair(stage, path, path.parent)
    assert all(row["error"] is None for row in rows), rows
    assert [row["reads"] for row in rows] == [1, 0]
    assert [row["writes"] for row in rows] == [int(generated), 0]
    assert [row["installs"] for row in rows] == [1, 1]
    assert all(row["traces"] > 0 and row["provider"] and row["installed"] for row in rows), rows
    assert [row["propagations"] > 0 for row in rows] == [generated, False]
    assert [row["output_shape"] for row in rows] == [[1, 2, 16, 16]] * 2
    stored = TileCacheStore(path, {}).load_analytical()
    assert [row["cache_digest"] for row in rows] == [stored["digest"]] * 2
    return stored


@pytest.mark.cpu_safe
def test_two_process_lightning_gloo_cache_and_failure_handshakes(tmp_path):
    """Reuse, reject and repair plans under bounded symbolic Lightning setup."""
    path = tmp_path / "geometry.json"
    initial = _success("cold", path, generated=True)
    for stage in ("warm", "strict"):
        assert _success(stage, path, generated=False) == initial
    stale = _success("stale", path, generated=True)
    assert stale["fingerprint"] != initial["fingerprint"]
    stale.pop("plan")
    TileCacheStore(path, {}).save_analytical(stale)
    assert _success("malformed", path, generated=True) == initial

    previous = path.read_bytes()
    for stage, cause in (
        ("read-failure", "injected primary cache read failure"),
        ("strict-stale", "fingerprint"),
        ("mismatch", "fingerprint"),
        ("corrupt-peer", "digest"),
        ("install-0", "injected installation failure on rank 0"),
        ("install-1", "injected installation failure on rank 1"),
        ("write-failure", "injected primary publication failure"),
    ):
        rows = _run_lightning_pair(stage, path, tmp_path)
        assert [row["reads"] for row in rows] == [1, 0], rows
        assert [row["writes"] for row in rows] == [int(stage == "write-failure"), 0], rows
        assert path.read_bytes() == previous
        assert [row["propagations"] > 0 for row in rows] == [
            stage.startswith("install-") or stage == "write-failure", False,
        ], rows
        for row in rows:
            error = row["error"] or ""
            assert "Analytical preparation failed" in error and cause in error.lower(), rows
            failing_rank = 1 if stage in ("mismatch", "corrupt-peer", "install-1") else 0
            assert f"Rank {failing_rank}" in error, rows
            assert row["restored"], rows
        assert rows[0]["error"] == rows[1]["error"], rows
        if stage == "strict-stale":
            assert [row["installs"] for row in rows] == [0, 0], rows
            assert rows[1]["traces"] == 0, rows
        if stage == "install-0":
            # A primary failure is broadcast in place of the validated plan.
            assert [row["installs"] for row in rows] == [1, 0], rows
        elif stage in ("install-1", "write-failure"):
            assert [row["installs"] for row in rows] == [1, 1], rows
        if stage == "mismatch":
            assert rows[1]["traces"] > 0 and rows[1]["installs"] == 0


@pytest.mark.cpu_safe
@pytest.mark.parametrize("stage", ["policy", "different-path", "different-source", "different-tile"])
def test_rank_disagreement_precedes_cache_access(tmp_path, stage):
    """Reject divergent requests on both ranks before any disk or model mutation."""
    path = tmp_path / "geometry.json"
    rows = _run_lightning_pair(stage, path, tmp_path)
    for row in rows:
        error = row["error"] or ""
        assert "Analytical preparation failed" in error and "differ" in error.lower(), rows
        assert "ranks [1]" in error.lower() and row["restored"], rows
        assert row["reads"] == row["writes"] == row["installs"] == 0, rows
        assert row["traces"] == row["propagations"] == 0, rows
    assert not path.exists()
    assert not (tmp_path / "peer.json").exists()


@pytest.mark.cpu_safe
def test_identical_stale_supplied_plan_is_repaired_on_primary_only(tmp_path):
    """Both workers receive the fresh in-memory plan without touching the old file."""
    path = tmp_path / "geometry.json"
    old = _success("cold", path, generated=True)
    previous = path.read_bytes()
    rows = _run_lightning_pair("stale-supplied", path, tmp_path)
    assert all(row["error"] is None for row in rows), rows
    assert all(row["traces"] > 0 and row["installed"] and row["provider"] for row in rows), rows
    assert [row["propagations"] > 0 for row in rows] == [True, False]
    assert [row["installs"] for row in rows] == [1, 1]
    assert all(row["reads"] == row["writes"] == 0 for row in rows), rows
    assert rows[0]["cache_digest"] == rows[1]["cache_digest"] != old["digest"]
    assert path.read_bytes() == previous


@pytest.mark.cpu_safe
@pytest.mark.parametrize("rank", [0, 1])
def test_two_process_builder_failure_is_shared_before_preparation(tmp_path, rank):
    """Neither rank may enter setup if a factory fails on either worker."""
    path = tmp_path / "geometry.json"
    rows = _run_lightning_pair(f"builder-{rank}", path, tmp_path)
    for row in rows:
        error = row["error"] or ""
        assert "Streaming model construction failed" in error, rows
        assert f"Rank {rank}" in error, rows
        assert f"injected rank-{rank} builder failure" in error, rows
        assert row["traces"] == row["propagations"] == row["installs"] == 0
        assert row["reads"] == row["writes"] == 0
        assert row["restored"]
    assert not path.exists()


@pytest.mark.cuda
def test_two_process_lightning_gloo_cuda_prediction(tmp_path):
    """Owner-only prediction with two visible GPUs and a Gloo-capable build."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.fail("two visible CUDA devices are required for prediction")
    rows = _run_lightning_pair("cuda-predict", tmp_path / "geometry.json", tmp_path)
    assert all(row["error"] is None for row in rows), rows
    assert [row["output_shape"] for row in rows] == [[1, 2, 16, 16]] * 2
    assert [row["installs"] for row in rows] == [1, 1]
    assert [row["writes"] for row in rows] == [1, 0]


@pytest.mark.cpu_safe
@pytest.mark.parametrize("bad_rank", [0, 1])
def test_frozen_batch_norm_peer_failure_restores_both_ranks(tmp_path, bad_rank):
    """One invalid rank fails collectively and restores each original gradient."""
    path = tmp_path / "batch-norm.json"
    rows = _run_lightning_pair(f"bn-invalid-{bad_rank}", path, tmp_path)
    assert rows[0]["error"] == rows[1]["error"]
    assert all(f"Rank {bad_rank}" in row["error"] and "running_var" in row["error"]
               and row["restored"] and row["bn_restored"] for row in rows), rows
    assert not path.exists()


@pytest.mark.cpu_safe
def test_frozen_batch_norm_distributed_commit_releases_gradients(tmp_path):
    """Both ranks commit the fixed policy after successful publication."""
    path = tmp_path / "batch-norm.json"
    rows = _run_lightning_pair("bn-success", path, tmp_path)
    assert all(row["error"] is None and row["bn_committed"] for row in rows), rows
    assert path.exists()


@pytest.mark.cpu_safe
def test_frozen_batch_norm_publication_failure_restores_both_ranks(tmp_path):
    """A failure after both installations restores the original gradients."""
    path = tmp_path / "batch-norm.json"
    rows = _run_lightning_pair("bn-write-failure", path, tmp_path)
    assert rows[0]["error"] == rows[1]["error"]
    assert all("injected primary publication failure" in row["error"]
               and row["restored"] and row["bn_restored"] for row in rows), rows
    assert [row["installs"] for row in rows] == [1, 1]
    assert not path.exists()
