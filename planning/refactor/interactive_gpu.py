"""Run two reviewed FP64 checks in an owner-started interactive Slurm session.

Run with Python 3.12 in the container. The Windows sender needs Python 3.10+,
Git and OpenSSH. See interactive-gpu.md. No scheduler submissions or installs.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET


CASES = (
    "test_shifted_residual_matches_native",
    "test_root_convolution_gradients",
)
TEST_FILE = "tests/equivalence/test_reference.py"
REQUEST = re.compile(r"([0-9a-f]{16}) ([0-9a-f]{40}) ([0-9a-f]{64})")
TIMEOUT = 600


def digest(path):
    """Hash a local archive before transfer or extraction."""
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def output(*args):
    """Capture only short command replies."""
    return subprocess.check_output(args, text=True, timeout=30).strip()


def send(args):
    """Archive a reviewed revision and signal the designated listener once."""
    if not args.root.is_dir():
        raise SystemExit("Use the existing verification directory on the mounted share.")
    if not re.fullmatch(r"[0-9a-f]{40}", args.sha):
        raise SystemExit("Use the full integrated commit SHA.")
    if not re.fullmatch(r"[0-9a-f]{16}", args.session):
        raise SystemExit("Invalid session identifier.")
    if not re.fullmatch(r"%[0-9]+", args.pane):
        raise SystemExit("Expected a tmux pane ID such as %1.")
    if not re.fullmatch(r"[a-zA-Z0-9_.][a-zA-Z0-9_.@-]*", args.host):
        raise SystemExit("Use a trusted SSH alias.")
    subprocess.run(["git", "merge-base", "--is-ancestor", args.sha,
                    "origin/refactor"], check=True)
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
           "-o", "ConnectTimeout=8", args.host]
    pane = args.pane
    ready = f"LS_READY {args.job} {args.session}"

    def require_ready():
        lines = output(*ssh, f"tmux capture-pane -pt {pane} -J").splitlines()
        if not lines or lines[-1].strip() != ready:
            raise SystemExit("Listener busy, expired or wrong pane. Do not retry blindly.")

    run = args.root / str(args.job) / args.sha
    if run.exists():
        raise SystemExit(f"Already staged. Inspect {run} before any recovery.")
    require_ready()
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "source.tar.gz"
        subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(archive),
                        args.sha], check=True)
        checksum = digest(archive)
        run.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(archive, run / "source.tar.gz")
    require_ready()
    payload = shlex.quote(f"{args.session} {args.sha} {checksum}")
    output(*ssh, f"tmux send-keys -t {pane} -l {payload} && tmux send-keys -t {pane} Enter")
    print(f"Sent request. Check {run / 'summary.json'} at the next checkpoint.")


def run_checks(work, result):
    """Run exact test IDs. Treat incomplete or skipped selections as unverified."""
    env = os.environ.copy()
    env.update(PYTHONPATH=str(work), PYTHONDONTWRITEBYTECODE="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="")
    preflight = (
        "import pathlib, torch, lightstream, sys; "
        "expected = pathlib.Path.cwd() / 'lightstream/__init__.py'; "
        "pathlib.Path(lightstream.__file__).resolve() == expected or sys.exit('wrong import'); "
        "torch.cuda.is_available() and torch.cuda.device_count() == 1 or sys.exit('need one GPU'); "
        "print(torch.cuda.get_device_name(0), torch.__version__)"
    )
    result["device"] = subprocess.check_output(
        [sys.executable, "-c", preflight], cwd=work, env=env, text=True,
        stderr=subprocess.STDOUT, timeout=60,
    ).strip()[-200:]
    command = [sys.executable, "-m", "pytest", "-q", "--tb=short",
               "-m", "cuda", "--junitxml=report.xml"]
    command.extend(f"{TEST_FILE}::{case}" for case in CASES)
    with (work / "pytest.log").open("wb") as log:
        proc = subprocess.run(command, cwd=work, env=env, timeout=TIMEOUT,
                              stdout=log, stderr=subprocess.STDOUT)
    result["exit_code"] = proc.returncode
    cases = ET.parse(work / "report.xml").findall(".//testcase")
    errors = [item for case in cases for item in case if item.tag in ("error", "failure")]
    skipped = sum(case.find("skipped") is not None for case in cases)
    result.update(collected=len(cases), skipped=skipped, failures=len(errors))
    if errors:
        result.update(status="failed", diagnostic=errors[0].get("message", "")[:800])
    elif proc.returncode == 0 and not skipped and sorted(
        case.get("name") for case in cases
    ) == sorted(CASES):
        result["status"] = "passed"


def verify(run, checksum):
    """Copy once from storage, verify locally and publish the summary last."""
    started = time.monotonic()
    result = dict(sha=run.name, job=run.parent.name, status="unverified",
                  selection=list(CASES), precision="FP64", checksum=checksum)
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ls-fp64-") as temp:
        work = Path(temp)
        try:
            archive = work / "source.tar.gz"
            shutil.copyfile(run / archive.name, archive)
            if digest(archive) != checksum:
                raise ValueError("Archive checksum mismatch")
            with tarfile.open(archive, "r:gz") as source:
                source.extractall(work, filter="data")
            run_checks(work, result)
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
        print(result["sha"], result["status"], flush=True)


def listen(args):
    """Accept only a session ID, commit and checksum via this foreground terminal."""
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdecimal() or not sys.stdin.isatty() or sys.version_info < (3, 12):
        raise SystemExit("Start interactively inside the assigned Python 3.12+ Slurm container.")
    if not args.root.is_dir():
        raise SystemExit("Verification directory missing. Check the NAS mount.")
    session = secrets.token_hex(8)
    while True:
        print(f"LS_READY {job} {session}", flush=True)
        line = input().strip()
        if line == "stop":
            return
        match = REQUEST.fullmatch(line)
        if not match or match[1] != session:
            print("Ignored invalid request.")
            continue
        run = args.root / job / match[2]
        try:
            (run / "started").touch(exist_ok=False)
        except FileExistsError:
            print("Duplicate request ignored.")
            continue
        verify(run, match[3])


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
    args = parser.parse_args()
    if args.mode == "listen":
        listen(args)
    else:
        send(args)


if __name__ == "__main__":
    main()
