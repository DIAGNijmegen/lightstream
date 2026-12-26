"""One owner-started Slurm listener for bounded, allowlisted verification.

The sender uses Git, OpenSSH and a private share. No scheduler submissions,
package installs, background polling or free-form remote commands.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class Group:
    """Exact pytest node IDs and wall-clock budget in seconds."""

    seconds: int
    nodes: tuple[str, ...]


def matrix(family, sizes):
    """Match explicit IDs from test_tile_matrix.py, never select a whole module."""
    prefix = "tests/equivalence/test_tile_matrix.py::test_fp64_matrix"
    return tuple(f"{prefix}[{family}-{size}]" for size in sizes)


REFERENCE = "tests/equivalence/test_reference.py::"
SMOKE = (REFERENCE + "test_shifted_residual_matches_native",
         REFERENCE + "test_root_convolution_gradients")
GEOMETRY = (
    "tests/geometry/test_operator_contract.py::test_spatial_alias_and_call_local_size_metadata",
    "tests/geometry/test_operator_contract.py::test_scalar_and_two_spatial_operands_route_dependencies",
    "tests/geometry/test_operator_contract.py::test_actionable_error_names_call_assumption_and_remedy",
    "tests/engine/test_live_planning_data.py::test_odd_rectangle_edge_snap_and_single_tile",
    "tests/engine/test_live_planning_data.py::test_strided_encoder_upsampling_decoder_sizes_and_alignment",
    "tests/engine/test_output_assembly_data.py::test_shifted_rectangles_and_small_image_have_one_owner",
    "tests/engine/test_output_assembly_data.py::test_replay_shifted_asymmetric_edge_owns_last_gradient_once",
)
DIAGNOSTICS = (
    "tests/equivalence/test_diagnostics.py::test_worst_violation_uses_the_local_allowance",
    "tests/equivalence/test_diagnostics.py::test_matching_infinities_still_fail",
    "tests/equivalence/test_diagnostics.py::test_equal_totals_do_not_hide_moved_contributions",
)
FOCUSED = ("single", "near", "odd", "twice", "shifted")
SIZES = FOCUSED + ("before", "at", "after")
FAMILIES = ("conv", "residual", "mean")
# Separate owner-approved metadata checks. Keep the existing 36-case
# group unchanged and never accept a file or selector from the sender.
PREPARATION = (
    "tests/preparation/test_analytical_setup_cuda.py::test_analytical_setup_matches_independent_cuda_metadata[8-multi_output]",
    "tests/preparation/test_analytical_setup_cuda.py::test_analytical_setup_matches_independent_cuda_metadata[8-fused_mask]",
    "tests/preparation/test_analytical_setup_cuda.py::test_analytical_setup_matches_independent_cuda_metadata[12-multi_output]",
    "tests/preparation/test_analytical_setup_cuda.py::test_analytical_setup_matches_independent_cuda_metadata[12-fused_mask]",
)
GROUPS = {
    "preparation": Group(120, PREPARATION),
    "smoke": Group(30, SMOKE),
    "geometry": Group(120, GEOMETRY + DIAGNOSTICS),
    "layers": Group(120, matrix("conv", SIZES)),
    "networks": Group(120, matrix("residual", FOCUSED)),
    "reducers": Group(120, matrix("mean", FOCUSED)),
    "regression": Group(300, GEOMETRY + tuple(
        node for family in FAMILIES for node in matrix(family, ("near", "odd", "shifted"))
    )),
    "full": Group(600, GEOMETRY + DIAGNOSTICS + SMOKE + tuple(
        node for family in FAMILIES for node in matrix(family, SIZES)
    )),
}
REQUEST = re.compile(r"([0-9a-f]{16}) ([0-9a-f]{40}) ([a-z]+) ([0-9a-f]{64})")


def digest(path):
    """Hash a local archive before transfer or extraction."""
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def output(*args):
    """Capture only short command replies."""
    return subprocess.check_output(args, text=True, timeout=30).strip()


def send(args):
    """Archive one integrated revision and signal the designated listener once."""
    if not args.root.is_dir():
        raise SystemExit("Use the existing verification directory on the mounted share.")
    for value, pattern in (
        (args.sha, r"[0-9a-f]{40}"), (args.session, r"[0-9a-f]{16}"),
        (args.pane, r"%[0-9]+"), (args.host, r"[a-zA-Z0-9_.][a-zA-Z0-9_.@-]*"),
    ):
        if not re.fullmatch(pattern, value):
            raise SystemExit("Invalid SHA, session, pane or SSH alias.")
    repo = Path(__file__).resolve().parents[2]
    subprocess.run(["git", "merge-base", "--is-ancestor", args.sha,
                    "origin/refactor"], cwd=repo, check=True)
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=8", args.host]
    pane = args.pane

    def ready_environment():
        lines = output(*ssh, f"tmux capture-pane -pt {pane} -J").splitlines()
        prefix = f"LS2_READY {args.job} {args.session} "
        match = re.fullmatch(prefix + r"([0-9a-f]{16})", lines[-1].strip() if lines else "")
        if not match:
            raise SystemExit("Busy, expired or wrong listener. Do not retry blindly.")
        return match[1]

    fingerprint = ready_environment()
    run = args.root / "v2" / fingerprint / args.sha / args.group
    if run.exists():
        raise SystemExit(f"Already staged. Inspect {run} instead of resending.")
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "source.tar.gz"
        subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(archive),
                        args.sha], cwd=repo, check=True)
        checksum = digest(archive)
        run.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(archive, run / "source.tar.gz")
    if ready_environment() != fingerprint:
        raise SystemExit("Environment changed during transfer. Inspect staged request.")
    payload = shlex.quote(f"{args.session} {args.sha} {args.group} {checksum}")
    output(*ssh, f"tmux send-keys -t {pane} -l {payload} && tmux send-keys -t {pane} Enter")
    print(f"Sent {args.group}. Check {run / 'summary.json'} at the next checkpoint.")


def compact_reason(error):
    """Keep the first failing coordinate and the final reduction evidence."""
    reason = error.get("message", "")
    if len(reason) <= 1200:
        return reason
    return reason[:550] + " ... " + reason[-645:]


def summarize(report, group, result):
    """Require the exact set of case IDs, including parameter variants, to pass."""
    tree = ET.parse(report)
    cases = tree.findall(".//testcase")
    errors = [item for case in cases for item in case if item.tag in ("error", "failure")]
    skipped = sum(case.find("skipped") is not None for case in cases)
    expected = sorted(node.split("::")[-1] for node in group.nodes)
    names = sorted(case.get("name", "") for case in cases)
    result.update(reported=len(cases), skipped=skipped, failures=len(errors))
    peaks = {}
    for prop in tree.iter("property"):
        key = prop.get("name", "")
        if key.startswith("max_abs_"):
            number = float(prop.get("value"))
            if math.isfinite(number):
                peaks[key] = max(peaks.get(key, 0.0), number)
    result["matrix_peaks"] = peaks
    if errors:
        result.update(status="failed", diagnostics=[
            {"case": case.get("name"), "reason": compact_reason(error)}
            for case in cases for error in case if error.tag in ("error", "failure")
        ][:3])
    elif result["exit_code"] == 0 and not skipped and names == expected:
        result["status"] = "passed"
    else:
        result["diagnostic"] = "Missing, skipped, unexpected or incomplete selection"


def execute(work, group, result):
    """Use one pytest process with a hard timeout and no implicit test discovery."""
    env = os.environ.copy()
    env.update(PYTHONPATH=str(work), PYTHONDONTWRITEBYTECODE="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="")
    preflight = (
        "import pathlib, torch, lightstream, sys; "
        "expected = pathlib.Path.cwd() / 'lightstream/__init__.py'; "
        "pathlib.Path(lightstream.__file__).resolve() == expected or sys.exit('wrong import'); "
        "torch.cuda.is_available() and torch.cuda.device_count() == 1 or sys.exit('need one GPU')"
    )
    subprocess.run([sys.executable, "-c", preflight], cwd=work, env=env,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True, timeout=60)
    command = [sys.executable, "-m", "pytest", "-q", "--tb=short", "--maxfail=3",
               "-o", "junit_family=legacy", "-m", "(cuda or cpu_safe) and not natten",
               "--junitxml=report.xml", *group.nodes]
    with (work / "pytest.log").open("wb") as log:
        proc = subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            result["exit_code"] = proc.wait(timeout=group.seconds)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    summarize(work / "report.xml", group, result)


def verify(run, checksum, job, environment):
    """Verify on node-local storage and publish a compact summary last."""
    started = time.monotonic()
    group = GROUPS[run.name]
    result = dict(sha=run.parent.name, job=job, status="unverified", group=run.name,
                  expected=len(group.nodes), checksum=checksum, environment=environment)
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ls-fp64-") as temp:
        work = Path(temp)
        try:
            archive = work / "source.tar.gz"
            shutil.copyfile(run / archive.name, archive)
            if digest(archive) != checksum:
                raise ValueError("Archive checksum mismatch")
            with tarfile.open(archive, "r:gz") as source:
                source.extractall(work, filter="data")
            execute(work, group, result)
        except subprocess.TimeoutExpired:
            result["status"] = "timeout"
        except Exception as exc:
            result["diagnostic"] = str(getattr(exc, "output", None) or exc)[:800]
        for name in ("pytest.log", "report.xml"):
            if (work / name).is_file():
                shutil.copyfile(work / name, run / name)
        result["seconds"] = round(time.monotonic() - started, 1)
        pending = run / "summary.tmp"
        pending.write_text(json.dumps(result, indent=2), encoding="utf-8")
        pending.replace(run / "summary.json")
        print(result["sha"], result["group"], result["status"], flush=True)


def listen(args):
    """Accept only a session ID, commit, predefined group and archive checksum."""
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdecimal() or not sys.stdin.isatty() or sys.version_info < (3, 12):
        raise SystemExit("Start inside the assigned Python 3.12+ Slurm container.")
    if not args.root.is_dir():
        raise SystemExit("Verification directory missing. Check the NAS mount.")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Exactly one CUDA device required.")
    from importlib.metadata import version

    environment = dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                       numpy=version("numpy"), pytest=version("pytest"),
                       cuda=torch.version.cuda, python=sys.version.split()[0],
                       runner=digest(Path(__file__)))
    fingerprint = hashlib.sha256(json.dumps(environment).encode()).hexdigest()[:16]
    session = secrets.token_hex(8)
    while True:
        print(f"LS2_READY {job} {session} {fingerprint}", flush=True)
        line = input().strip()
        if line == "stop":
            return
        match = REQUEST.fullmatch(line)
        if not match or match[1] != session or match[3] not in GROUPS:
            print("Ignored invalid request.")
            continue
        run = args.root / "v2" / fingerprint / match[2] / match[3]
        try:
            (run / "started").touch(exist_ok=False)
        except FileExistsError:
            print("Duplicate request ignored.")
            continue
        except OSError as exc:
            print(f"Staging unavailable: {exc}")
            continue
        verify(run, match[4], job, environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    listener = modes.add_parser("listen")
    listener.add_argument("root", type=Path)
    sender = modes.add_parser("send")
    sender.add_argument("root", type=Path)
    sender.add_argument("host")
    sender.add_argument("pane")
    sender.add_argument("job", type=int)
    sender.add_argument("session")
    sender.add_argument("sha")
    sender.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    if args.mode == "listen":
        listen(args)
    else:
        send(args)


if __name__ == "__main__":
    main()
