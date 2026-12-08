"""M0 source/environment inventory; standard-library-only without torch installed."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "pyproject.toml",
    "lightstream/models/nat/nat.py",
    "lightstream/models/nat/nchw.py",
    "lightstream/core/layers/neighborhood_attention.py",
    "examples/compare_grad_natformer.py",
)


def package_info(name):
    result = {"discoverable": importlib.util.find_spec(name) is not None}
    try:
        distribution = importlib.metadata.distribution(name)
        result["version"] = distribution.version
        provenance = distribution.read_text("direct_url.json")
        if provenance:
            data = json.loads(provenance)
            result["vcs_info"] = data.get("vcs_info")
    except importlib.metadata.PackageNotFoundError:
        result["version"] = None
    return result


def source_info(relative):
    path = ROOT / relative
    raw = path.read_bytes()
    source = raw.decode("utf-8-sig")
    result = {"sha256": hashlib.sha256(raw).hexdigest()}
    if path.suffix == ".py":
        tree = ast.parse(source, filename=relative)
        constructors = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func)
            if name.split(".")[-1] not in {
                "NeighborhoodAttention", "NeighborhoodAttention2D"
            }:
                continue
            constructors.append({
                "line": node.lineno,
                "constructor": name,
                "keywords": {
                    item.arg: ast.unparse(item.value)
                    for item in node.keywords if item.arg is not None
                },
            })
        result["attention_constructors"] = constructors
    else:
        result["nat_dependency_lines"] = [
            line.strip() for line in source.splitlines()
            if "torch==" in line or "natten @" in line
        ]
    return result


def audit():
    result = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "inventory_only_not_numerical_validation",
        "python": {"executable": sys.executable, "version": sys.version},
        "platform": platform.platform(),
        "packages": {name: package_info(name) for name in ("torch", "natten", "pytest")},
        "sources": {relative: source_info(relative) for relative in SOURCES},
        "runtime": {},
        "m0_complete": False,
    }
    if result["packages"]["torch"]["discoverable"]:
        try:
            import torch

            result["runtime"]["torch"] = {
                "version": torch.__version__, "cuda_build": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "gpus": [
                    {"index": i, "name": torch.cuda.get_device_name(i),
                     "capability": list(torch.cuda.get_device_capability(i)),
                     "memory_bytes": torch.cuda.get_device_properties(i).total_memory}
                    for i in range(torch.cuda.device_count())
                ],
            }
        except Exception as error:
            result["runtime"]["torch_error"] = f"{type(error).__name__}: {error}"
    if result["packages"]["natten"]["discoverable"]:
        try:
            import natten
            from natten import context

            result["runtime"]["natten"] = {"version": natten.__version__}
            for name in ("is_fna_enabled", "is_flex_attention_enabled"):
                check = getattr(context, name, None)
                result["runtime"]["natten"][name] = check() if callable(check) else "API absent"
        except Exception as error:
            result["runtime"]["natten_error"] = f"{type(error).__name__}: {error}"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()

