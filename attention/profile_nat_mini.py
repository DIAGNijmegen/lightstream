#!/usr/bin/env python3
"""Isolated end-to-end NAT-Mini profiling driver.

The supervisor deliberately imports no torch/CUDA modules. It creates a single
CPU fixture and then launches an independent CUDA worker for every case.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import json as json_module
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ATTN = Path(__file__).resolve().parent
RESULTS = ATTN / "results"
HELPER = ATTN / "full_nat_mini_flex.py"
CASES = [
    ("float64", "natten_gemm", "gemm", "eager"),
    ("float64", "flex_eager", "gemm", "eager"),
    ("float32", "natten_gemm", "gemm", "eager"),
    ("float32", "flex_eager", "gemm", "eager"),
    ("float32", "flex_triton", "gemm", "default"),
    ("float16_amp", "natten_gemm", "gemm", "eager"),
    ("float16_amp", "flex_eager", "gemm", "eager"),
    ("float16_amp", "flex_triton", "gemm", "default"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def parse_filter(raw: str | None, choices: list[str], label: str) -> set[str]:
    if not raw:
        return set(choices)
    requested = set(raw.split(","))
    bad = requested - set(choices)
    if bad:
        raise ValueError(f"unknown {label}: {', '.join(sorted(bad))}")
    return requested


def run_child(args: list[str], log: Path, env: dict[str, str]) -> tuple[int, str]:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8", errors="replace") as stream:
        proc = subprocess.run(args, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, text=True)
    excerpt = ""
    if proc.returncode:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        excerpt = " | ".join(lines[-3:])[-200:]
    return proc.returncode, excerpt


def supervisor(ns: argparse.Namespace) -> int:
    # No torch import or CUDA interaction is permitted in the supervisor.
    if "torch" in sys.modules:
        raise RuntimeError("supervisor imported torch before launching isolated workers")
    options = validate_kernel_options(ns.kernel_options)
    if options.get("BACKEND", "TRITON") != "TRITON":
        raise ValueError("profile flex_triton requires kernel-options BACKEND=TRITON")
    options.pop("BACKEND", None)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(ns.output_dir).resolve() if ns.output_dir else RESULTS / f"profile_{stamp}"
    ensure_fresh_output_dir(out)
    assets_origin = Path(ns.reuse_assets).resolve() if ns.reuse_assets else out
    fixture = out / "fixture.pt"
    oracle = out / "oracle_fp64.pt"
    env = os.environ.copy()
    env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    env["TORCH_HOME"] = "/workspace/attention/.cache/torch"
    env["TORCHINDUCTOR_CACHE_DIR"] = "/workspace/attention/.cache/inductor"
    env["TRITON_CACHE_DIR"] = "/workspace/attention/.cache/triton"
    py = [sys.executable, str(Path(__file__).resolve())]
    cases = [c for c in CASES if c[0] in parse_filter(ns.precisions, ["float64", "float32", "float16_amp"], "precision") and c[1] in parse_filter(ns.implementations, ["natten_gemm", "flex_eager", "flex_triton"], "implementation")]
    if ns.case:
        cases = [c for c in cases if case_id(c, effective_block(c, ns), effective_options(c[0], c[1], ns, options), effective_mode(c, ns), effective_scope(c, ns)) in set(ns.case)]
    if not cases:
        raise ValueError("case filter selected no configurations")
    if ns.reuse_assets:
        source_fixture = assets_origin / "fixture.pt"
        source_oracle = assets_origin / "oracle_fp64.pt"
        if not source_fixture.is_file() or not source_oracle.is_file():
            raise FileNotFoundError(f"--reuse-assets requires fixture.pt and oracle_fp64.pt under {assets_origin}")
        shutil.copy2(source_fixture, fixture)
        shutil.copy2(source_oracle, oracle)
        if sha256(fixture) != sha256(source_fixture) or sha256(oracle) != sha256(source_oracle):
            raise RuntimeError("reused fixture/oracle copy failed its SHA-256 check")
        print(f"Copied shared fixture and oracle from: {assets_origin}", flush=True)
    else:
        print(f"Preparing shared CPU fixture: {fixture}", flush=True)
        rc, err = run_child(py + ["--worker", "fixture", "--fixture", str(fixture), "--seed", str(ns.seed)], out / "fixture.log", env)
        if rc:
            print(f"fixture failed ({err}); log: {out / 'fixture.log'}", flush=True)
            return rc
        print("Preparing FP64 NATTEN oracle in a separate worker", flush=True)
        rc, err = run_child(py + ["--worker", "oracle", "--fixture", str(fixture), "--oracle", str(oracle), "--natten-reference", ns.natten_reference], out / "oracle.log", env)
        if rc:
            print(f"oracle failed ({err}); log: {out / 'oracle.log'}", flush=True)
            return rc
    rows = []
    for precision, impl, ref, compile_mode in cases:
        config = effective_options(precision, impl, ns, options)
        mode = effective_mode((precision, impl, ref, compile_mode), ns)
        block = effective_block((precision, impl, ref, compile_mode), ns)
        scope = effective_scope((precision, impl, ref, compile_mode), ns)
        cid = case_id((precision, impl, ns.natten_reference, compile_mode), block, config, mode, scope)
        print(f"Running {cid} ({ns.warmups} warmups, {ns.iterations} timed, {ns.memory_iterations} memory)", flush=True)
        case_result = out / f"{cid}.json"
        cmd = py + ["--worker", "profile", "--fixture", str(fixture), "--oracle", str(oracle), "--result", str(case_result), "--precision", precision, "--implementation", impl, "--natten-reference", ns.natten_reference, "--warmups", str(ns.warmups), "--iterations", str(ns.iterations), "--memory-iterations", str(ns.memory_iterations)]
        cmd += ["--compile-mode", mode, "--compile-scope", ns.compile_scope, "--mask-block-size", str(block), "--kernel-options", json.dumps(config, sort_keys=True)]
        if cid in ns.trace:
            cmd.append("--trace-enabled")
        case_result.unlink(missing_ok=True)
        rc, err = run_child(cmd, out / f"{cid}.log", env)
        if rc:
            if case_result.exists():
                print(f"{cid} reported invalid measurements ({err}); log: {out / f'{cid}.log'}", flush=True)
                rows.append(json.loads(case_result.read_text(encoding="utf-8")))
            else:
                print(f"{cid} failed ({err}); log: {out / f'{cid}.log'}", flush=True)
                rows.append({"case": cid, "status": "error", "error": err, "log": str(out / f"{cid}.log")})
            continue
        rows.append(json.loads(case_result.read_text(encoding="utf-8")))
    attach_comparisons(rows)
    fingerprints = {(r.get("state_sha256"), r.get("fixture_input_sha256"), r.get("fixture_upstream_sha256")) for r in rows if r.get("status") != "error"}
    overall_status = "pass" if len(rows) == len(cases) and all(r.get("status") == "pass" for r in rows) and len(fingerprints) <= 1 else "error"
    report = {"experiment": "full_nat_mini_performance_profile", "created_local": dt.datetime.now().astimezone().isoformat(),
              "status": overall_status,
              "source_hashes": {"profile_driver_sha256": sha256(Path(__file__)), "existing_helper_sha256": sha256(HELPER), "nat_source_sha256": sha256(ROOT / "lightstream" / "models" / "nat" / "nat.py")},
              "fixture_origin": workspace_relative(assets_origin), "fixture_sha256": sha256(fixture), "oracle_sha256": sha256(oracle), "all_cases_share_identical_fixture_state_and_inputs": len(fingerprints) <= 1,
              "case_identity_fingerprints": [{"state_sha256": s, "input_sha256": i, "upstream_sha256": u} for s, i, u in sorted(fingerprints)],
              "command": sys.argv, "settings": vars(ns), "cases": rows}
    import readable_reporting as reporting
    reporting.write_json(out / "profile.json", report)
    write_summary(out, rows)
    print(f"Results: {out / 'profile.json'}", flush=True)
    print(f"Summary: {out / 'profile.md'}", flush=True)
    runtime = next((r.get("runtime") for r in rows if r.get("runtime")), {})
    print(f"Workload: pretrained NAT-Mini, batch 1, 224x224, eval with autograd; GPU: {runtime.get('gpu', 'unavailable')}; reference: NATTEN {ns.natten_reference}; warmups/timed/memory: {ns.warmups}/{ns.iterations}/{ns.memory_iterations}", flush=True)
    print("First-call timing includes first-use mask/compile/cache-load costs; compiler caches are reused when present.", flush=True)
    print_table(rows)
    print_accuracy_table(rows)
    if ns.verbose:
        print_verbose(rows)
    return 0 if overall_status == "pass" else 1


def validate_kernel_options(raw: str) -> dict:
    options = json.loads(raw)
    if not isinstance(options, dict):
        raise ValueError("--kernel-options must be a JSON object")
    return options


def effective_options(precision: str, impl: str, ns: argparse.Namespace, options: dict) -> dict:
    if impl != "flex_triton" or precision == "float64":
        return {}
    return dict(options)


def effective_mode(case: tuple[str, str, str, str], ns: argparse.Namespace) -> str:
    return ns.compile_mode


def effective_scope(case: tuple[str, str, str, str], ns: argparse.Namespace) -> str:
    return ns.compile_scope if case[1] == "flex_triton" and case[0] != "float64" and ns.compile_mode != "eager" else "eager/uncompiled"


def effective_block(case: tuple[str, str, str, str], ns: argparse.Namespace) -> int:
    return ns.mask_block_size if case[1] == "flex_triton" and case[0] != "float64" else 128


def case_id(case: tuple[str, str, str, str], block: int = 128, options: dict | None = None, mode: str = "default", scope: str = "kernel") -> str:
    precision, implementation, reference, _compile_mode = case
    if implementation == "natten_gemm":
        return f"{precision}_natten_{reference}"
    base = f"{precision}_{implementation}"
    if implementation == "flex_triton" and (mode != "default" or block != 128 or options or scope != "kernel"):
        suffix = f"_{mode}_b{block}"
        if options:
            suffix += "_o" + hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()[:8]
        if scope != "kernel":
            suffix += "_" + scope
        return base + suffix
    return base


def ensure_fresh_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"output directory already contains files; choose a fresh path: {path}")
    path.mkdir(parents=True, exist_ok=True)


def workspace_relative(path: str | Path) -> str:
    raw = str(path).replace("\\", "/")
    if raw.startswith("/workspace/"):
        return raw[len("/workspace/"):]
    target = Path(path).resolve()
    try:
        return str(target.relative_to(ROOT)).replace(os.sep, "/")
    except ValueError:
        return str(target)


def write_summary(out: Path, rows: list[dict]) -> None:
    import readable_reporting as reporting
    perf_cols = ["case", "status", "compile_scope", "first_call_wall_ms", "warm_forward_device_ms", "warm_backward_including_loss_device_ms", "warm_total_wall_ms", "peak_allocated_mib"]
    csv_cols = perf_cols + ["output_max_abs", "input_gradient_max_abs", "max_parameter_gradient_abs", "max_sgd_delta_abs", "speedup_vs_natten", "memory_ratio_vs_natten"]
    simple = []
    for r in rows:
        value = {k: r.get(k) for k in csv_cols}
        for key in ("output_max_abs", "input_gradient_max_abs", "max_parameter_gradient_abs", "max_sgd_delta_abs"):
            value[key] = r.get("correctness_summary", {}).get(key)
        simple.append(value)
    lines = ["# NAT-Mini profiling", "", "Warm forward and backward columns use CUDA event device time; warm total is synchronized wall time. Peak allocated memory is PyTorch allocator memory.", "", "## Performance", "", reporting.markdown_table(perf_cols, [[r.get(k, "") for k in perf_cols] for r in simple])]
    accuracy_cols = ["case", "correctness", "output max abs", "input grad max abs", "max parameter grad abs", "max SGD delta abs", "speedup vs NATTEN", "memory ratio vs NATTEN"]
    lines.extend(["", "## Accuracy and same-precision comparisons", "", reporting.markdown_table(accuracy_cols, [[r.get("case", ""), r.get("correctness_summary", {}).get("classification", r.get("status", "error")), *[fmt(r.get("correctness_summary", {}).get(k)) for k in ("output_max_abs", "input_gradient_max_abs", "max_parameter_gradient_abs", "max_sgd_delta_abs")], fmt(r.get("speedup_vs_natten")), fmt(r.get("memory_ratio_vs_natten"))] for r in rows])])
    (out / "profile.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    reporting.write_csv(out / "profile.csv", csv_cols, [[r.get(k, "") for k in csv_cols] for r in simple])


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        if value != 0 and abs(value) < 1e-3:
            return f"{value:.3e}"
        return f"{value:.3f}"
    return str(value)


def print_table(rows: list[dict]) -> None:
    import readable_reporting as reporting
    headers = ["case", "status", "first call wall ms", "warm fwd device ms", "warm bwd+loss device ms", "warm total wall ms", "peak allocated MiB"]
    keys = ["case", "status", "first_call_wall_ms", "warm_forward_device_ms", "warm_backward_including_loss_device_ms", "warm_total_wall_ms", "peak_allocated_mib"]
    print(reporting.render_table(headers, [[fmt(r.get(k)) for k in keys] for r in rows]))


def print_accuracy_table(rows: list[dict]) -> None:
    import readable_reporting as reporting
    headers = ["case", "accuracy", "output max abs", "input grad max abs", "max param grad abs", "max SGD delta abs", "speedup vs NATTEN", "allocated memory ratio"]
    rows_out = []
    for r in rows:
        c = r.get("correctness_summary", {})
        rows_out.append([r.get("case", ""), c.get("classification", r.get("status", "error")), *[fmt(c.get(k)) for k in ("output_max_abs", "input_gradient_max_abs", "max_parameter_gradient_abs", "max_sgd_delta_abs")], fmt(r.get("speedup_vs_natten")), fmt(r.get("memory_ratio_vs_natten"))])
    print("\nAccuracy and same-precision comparisons (lower precision reports drift; it does not gate on FP64 tolerances)")
    print(reporting.render_table(headers, rows_out))


def attach_comparisons(rows: list[dict]) -> None:
    for precision in ("float64", "float32", "float16_amp"):
        subset = [r for r in rows if r.get("precision") == precision]
        baseline = next((r for r in subset if r.get("implementation") == "natten_gemm" and r.get("status") == "pass"), None)
        if baseline is None:
            continue
        for r in subset:
            if r.get("implementation") == "natten_gemm" or r.get("status") != "pass":
                continue
            r["speedup_vs_natten"] = baseline["warm_total_wall_ms"] / r["warm_total_wall_ms"]
            r["memory_ratio_vs_natten"] = baseline["peak_allocated_mib"] / r["peak_allocated_mib"]
            r["same_precision_comparison"] = {"baseline": baseline["case"], "speedup_ratio": r["speedup_vs_natten"], "allocated_memory_ratio": r["memory_ratio_vs_natten"]}


def print_verbose(rows: list[dict]) -> None:
    import readable_reporting as reporting
    cases = [r for r in rows if r.get("status") != "error"]
    if not cases:
        return
    headers = ["case", "phase", "P10 ms", "P50 ms", "P90 ms"]
    records = []
    for r in cases:
        dist = r.get("warm_timing_distributions", {})
        for phase in ("forward_device_ms", "backward_including_loss_device_ms", "total_device_ms", "total_wall_ms"):
            records.append([r.get("case"), phase, *[dist.get(phase, {}).get(str(p), "") for p in (10, 50, 90)]])
    print("\nTiming distributions (forward and backward+loss are CUDA event time; total wall includes synchronization)")
    print(reporting.render_table(headers, records))
    mh = ["case", "baseline allocated", "forward allocated", "backward allocated", "whole allocated", "baseline reserved", "forward reserved", "backward reserved", "whole reserved"]
    mem = []
    for r in cases:
        m = r.get("memory", {})
        mem.append([r.get("case"), *[fmt(m.get(k)) for k in ("baseline_allocated_mib", "forward_peak_allocated_mib", "backward_peak_allocated_mib", "whole_peak_allocated_mib", "baseline_reserved_mib", "forward_peak_reserved_mib", "backward_peak_reserved_mib", "whole_peak_reserved_mib")]])
    print("\nPeak allocator memory by phase (MiB; PyTorch allocator, not device VRAM)")
    print(reporting.render_table(mh, mem))


def worker(ns: argparse.Namespace) -> int:
    # All imports which might touch the runtime live in subprocess workers.
    import copy
    import importlib.util
    import statistics
    import traceback
    import torch
    from torch import nn

    helper = load_helper_module()

    def configure(ref: str):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        import natten
        natten.use_tf32_in_gemm_na(False)
        natten.use_fused_na(False)
        natten.use_fna(False)
        natten.use_gemm_na(ref == "gemm")
        return natten

    try:
        if ns.worker == "fixture":
            torch.manual_seed(ns.seed)
            ref = helper.load_reference_module()
            model = helper.load_model(argparse.Namespace(weights="pretrained", checkpoint=None), ref).cpu().eval()
            input_gen = torch.Generator(device="cpu").manual_seed(ns.seed + 1)
            fixture = {"state": model.state_dict(), "input": torch.randn((1, 3, 224, 224), generator=input_gen), "upstream": torch.randn((1, 1000), generator=input_gen), "seed": ns.seed}
            if any(value.device.type != "cpu" for value in fixture["state"].values()) or fixture["input"].device.type != "cpu" or fixture["upstream"].device.type != "cpu":
                raise RuntimeError("canonical fixture must contain CPU model weights, input and upstream gradient")
            torch.save(fixture, ns.fixture)
            return 0
        natten = configure(ns.natten_reference)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in worker")
        device = torch.device("cuda:0")
        torch.manual_seed(0)
        fixture = torch.load(ns.fixture, map_location="cpu", weights_only=False)
        refmod = helper.load_reference_module()
        model = refmod.nat_mini(pretrained=False, num_classes=1000).cpu().eval()
        model.load_state_dict(fixture["state"], strict=True)
        state_hash = helper.sha_state(model)
        # Identical fixture tensors are copied once to this worker's one live model.
        inputs = fixture["input"].to(device).requires_grad_(True)
        upstream = fixture["upstream"].to(device)
        if ns.worker == "oracle":
            model = model.double().to(device).eval()
            inputs = inputs.double().detach().requires_grad_(True)
            upstream = upstream.double()
            output, loss, grads = execute_once(model, inputs, upstream, False, None)
            snapshots = {"output": output.detach().cpu(), "grads": {"input": inputs.grad.detach().cpu()}}
            snapshots["grads"].update({name: p.grad.detach().cpu() for name, p in model.named_parameters()})
            snapshots["state_hash"] = state_hash
            snapshots["fixture_input_hash"] = tensor_hash(fixture["input"])
            snapshots["fixture_upstream_hash"] = tensor_hash(fixture["upstream"])
            snapshots["runtime"] = runtime_info(torch, natten, device)
            torch.save(snapshots, ns.oracle)
            return 0
        # Full one-case worker: only one model is allocated on CUDA.
        precision = ns.precision
        dtype = torch.float32 if precision in ("float32", "float16_amp") else torch.float64
        model = model.to(device=device, dtype=dtype).eval()
        if ns.implementation.startswith("flex"):
            mode = "eager" if ns.implementation == "flex_eager" else ns.compile_mode
            opts = helper.parse_kernel_options(ns.kernel_options) if ns.implementation == "flex_triton" else {}
            if ns.implementation == "flex_triton":
                opts = {"BACKEND": "TRITON", **opts}
            block_size = ns.mask_block_size if ns.implementation == "flex_triton" else 128
            helper.install_flex_attention(model, opts, mode, block_size, "pre", ns.compile_scope)
        inputs = fixture["input"].to(device=device, dtype=dtype).detach().requires_grad_(True)
        upstream = fixture["upstream"].to(device=device, dtype=dtype)
        amp = precision == "float16_amp"
        oracle = torch.load(ns.oracle, map_location="cpu", weights_only=False)
        if oracle["state_hash"] != state_hash or oracle["fixture_input_hash"] != tensor_hash(fixture["input"]) or oracle["fixture_upstream_hash"] != tensor_hash(fixture["upstream"]):
            raise RuntimeError("fixture/checkpoint fingerprint mismatch")
        # First complete forward+loss+backward call is timed and its tensors are retained
        # solely for the correctness precheck outside timed loops.
        first, first_outputs = measure_once(model, inputs, upstream, amp, torch, capture=True)
        correctness = compare_first(first_outputs, inputs, model, oracle, precision, helper)
        torch.cuda.synchronize()
        warm = []
        for _ in range(ns.warmups):
            _, _ = measure_once(model, inputs, upstream, amp, torch, capture=False)
        for _ in range(ns.iterations):
            timing, _ = measure_once(model, inputs, upstream, amp, torch, capture=False)
            warm.append(timing)
        memory = memory_pass(model, inputs, upstream, amp, torch, ns.memory_iterations)
        trace_path = None
        trace_summary = None
        if ns.trace_enabled:
            import json as json_module
            trace_target = Path(ns.result).with_suffix(".trace.json")
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                _, _ = measure_once(model, inputs, upstream, amp, torch, capture=False)
            prof.export_chrome_trace(str(trace_target))
            trace_path = workspace_relative(trace_target)
            trace_data = json.loads(Path(trace_path).read_text(encoding="utf-8"))
            trace_events = trace_data.get("traceEvents", [])
            kernels = [e for e in trace_events if e.get("ph") == "X" and e.get("cat") == "kernel" and ("triton" in e.get("name", "").lower() or "flex_attention" in e.get("name", "").lower())]
            names = sorted({e.get("name", "") for e in kernels})
            trace_summary = {"trace_path": trace_path, "event_count": len(trace_events), "kernel_event_count": len(kernels),
                             "triton_named_kernel_count": sum("triton" in name.lower() for name in names),
                             "flex_attention_named_kernel_count": sum("flex_attention" in name.lower() for name in names),
                             "attention_kernel_names": names[:30]}
        if precision == "float64" and not correctness["pass"]:
            status = "fail"
        elif correctness.get("missing") or correctness.get("nonfinite"):
            status = "invalid"
        else:
            status = "pass"
        correctness["classification"] = "FP64 tolerance pass" if precision == "float64" and correctness["pass"] else ("FP64 tolerance failure" if precision == "float64" else ("valid; diagnostic drift" if correctness["pass"] else "invalid gradients/output"))
        correctness_summary = summarize_correctness(correctness, precision)
        runtime = runtime_info(torch, natten, device)
        compile_report = ns.compile_mode if ns.implementation == "flex_triton" and precision != "float64" else "eager/uncompiled"
        scope_report = ns.compile_scope if ns.implementation == "flex_triton" and precision != "float64" and ns.compile_mode != "eager" else "eager/uncompiled"
        block_report = ns.mask_block_size if ns.implementation == "flex_triton" and precision != "float64" else 128
        opts_report = helper.parse_kernel_options(ns.kernel_options) if ns.implementation == "flex_triton" and precision != "float64" else {}
        opts_report.pop("BACKEND", None)
        label = case_id((precision, ns.implementation, ns.natten_reference, ""), block_report, opts_report, compile_report, scope_report)
        result = {"case": label, "status": status, "precision": precision, "implementation": ns.implementation,
                  "reference": ns.natten_reference, "compile_mode": compile_report, "compile_scope": scope_report, "mask_block_size": block_report, "kernel_options": opts_report,
                  "first_call_wall_ms": first["wall_total_ms"], "first_call_device_ms": first["device_total_ms"], "first_call": first, "correctness": correctness, "correctness_summary": correctness_summary,
                  "warmups": ns.warmups, "iterations": ns.iterations, "warm_timing_distributions": summarize(warm),
                  "warm_total_wall_ms": percentile([x["wall_total_ms"] for x in warm], 50),
                  "warm_forward_device_ms": percentile([x["device_forward_ms"] for x in warm], 50),
                  "warm_backward_including_loss_device_ms": percentile([x["device_backward_including_loss_ms"] for x in warm], 50),
                  "warm_total_device_ms": percentile([x["device_total_ms"] for x in warm], 50),
                  "memory": memory, "peak_allocated_mib": memory["whole_peak_allocated_mib"], "runtime": runtime,
                  "state_sha256": state_hash, "fixture_input_sha256": tensor_hash(fixture["input"]), "fixture_upstream_sha256": tensor_hash(fixture["upstream"]),
                  "torch_tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "torch_matmul_precision": torch.get_float32_matmul_precision(),
                  "natten_tf32_gemm": natten.is_tf32_in_gemm_na_enabled(), "natten_gemm_enabled": natten.is_gemm_na_enabled(),
                  "natten_fused_na": natten.is_fused_na_enabled(), "natten_fna": natten.is_fna_enabled(),
                  "trace": trace_path, "trace_summary": trace_summary}
        import readable_reporting as reporting
        reporting.write_json(ns.result, result)
        return 0
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}", file=sys.stderr)
        return 2


def execute_once(model, inputs, upstream, amp, autocast_dtype):
    import torch
    model.zero_grad(set_to_none=True)
    inputs.grad = None
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        logits = model(inputs)
    loss = (logits.float() * upstream.float()).sum() if amp else (logits * upstream).sum()
    loss.backward()
    return logits, loss, {"input": inputs.grad}


def measure_once(model, inputs, upstream, amp, torch, capture=False):
    model.zero_grad(set_to_none=True)
    inputs.grad = None
    torch.cuda.synchronize()
    e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    w0 = time.perf_counter()
    e0.record()
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        logits = model(inputs)
    e1.record()
    loss = (logits.float() * upstream.float()).sum() if amp else (logits * upstream).sum()
    loss.backward()
    e2.record()
    torch.cuda.synchronize()
    w1 = time.perf_counter()
    timing = {"wall_total_ms": (w1-w0)*1000, "device_forward_ms": e0.elapsed_time(e1),
              "device_backward_including_loss_ms": e1.elapsed_time(e2), "device_total_ms": e0.elapsed_time(e2)}
    if capture:
        snap = {"output": logits.detach().cpu().clone(), "loss": float(loss.detach().cpu()),
                "grads": {"input": inputs.grad.detach().cpu().clone()}}
        snap["grads"].update({name: p.grad.detach().cpu().clone() for name,p in model.named_parameters() if p.grad is not None})
    else:
        snap = None
    del logits, loss
    return timing, snap


def memory_pass(model, inputs, upstream, amp, torch, count):
    import gc
    records = []
    for _ in range(count):
        model.zero_grad(set_to_none=True)
        inputs.grad = None
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        base_a = torch.cuda.memory_allocated(); base_r = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = model(inputs)
        torch.cuda.synchronize()
        f_a, f_r = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        loss = (logits.float() * upstream.float()).sum() if amp else (logits * upstream).sum()
        loss.backward()
        torch.cuda.synchronize()
        b_a, b_r = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        if f_a < base_a or b_a < base_a or f_r < base_r or b_r < base_r:
            raise RuntimeError("peak memory reading fell below its baseline")
        records.append({"baseline_allocated_bytes": base_a, "baseline_reserved_bytes": base_r,
                        "forward_peak_allocated_bytes": f_a, "forward_peak_reserved_bytes": f_r,
                        "backward_peak_allocated_bytes": b_a, "backward_peak_reserved_bytes": b_r,
                        "forward_increment_allocated_bytes": max(0, f_a-base_a), "forward_increment_reserved_bytes": max(0, f_r-base_r),
                        "backward_increment_allocated_bytes": max(0, b_a-base_a), "backward_increment_reserved_bytes": max(0, b_r-base_r),
                        "whole_peak_allocated_bytes": max(f_a,b_a), "whole_peak_reserved_bytes": max(f_r,b_r)})
        del logits, loss
    return summarize_memory(records)


def summarize_memory(records: list[dict]) -> dict:
    """Aggregate repeated allocator samples and retain exact bytes and MiB."""
    if not records:
        raise ValueError("memory samples are empty")
    maximum = {k: max(x[k] for x in records) for k in records[0]}
    for row in records:
        if row["forward_peak_allocated_bytes"] < row["baseline_allocated_bytes"] or row["backward_peak_allocated_bytes"] < row["baseline_allocated_bytes"]:
            raise ValueError("allocated peak must be at least its baseline")
        if row["whole_peak_allocated_bytes"] != max(row["forward_peak_allocated_bytes"], row["backward_peak_allocated_bytes"]):
            raise ValueError("whole allocated peak must equal the max phase peak")
        if row["forward_peak_reserved_bytes"] < row["baseline_reserved_bytes"] or row["backward_peak_reserved_bytes"] < row["baseline_reserved_bytes"]:
            raise ValueError("reserved peak must be at least its baseline")
        if row["whole_peak_reserved_bytes"] != max(row["forward_peak_reserved_bytes"], row["backward_peak_reserved_bytes"]):
            raise ValueError("whole reserved peak must equal the max phase peak")
    maximum.update({k.replace("_bytes", "_mib"): v/(1024**2) for k,v in maximum.items()})
    maximum["runs"] = records
    return maximum


def compare_first(snap, inputs, model, oracle, precision, helper):
    import torch
    tol = {"rtol": 1e-8, "atol": 1e-10}
    gold_out = oracle["output"]
    current = {"output": snap["output"], "grads": snap["grads"]}
    expected_names = {"input"} | set(dict(model.named_parameters()))
    missing = sorted(expected_names - set(current["grads"]))
    nonfinite = [n for n, t in [("output", current["output"])] + list(current["grads"].items()) if not bool(torch.isfinite(t).all())]
    unexpected = sorted(set(current["grads"]) - expected_names)
    report = {"expected_gradient_count": len(expected_names), "actual_gradient_count": len(current["grads"]), "missing": missing, "unexpected": unexpected, "nonfinite": nonfinite, "metrics_vs_fp64_oracle": {}, "pass": True}
    report["nonzero_gradient_failures"] = [n for n, value in current["grads"].items() if not bool(torch.count_nonzero(value))]
    for name, value in [("output", current["output"])] + [(f"grad:{k}",v) for k,v in current["grads"].items()]:
        expected = gold_out if name == "output" else oracle["grads"].get(name[5:])
        if expected is None:
            report["missing"].append(name[5:]); continue
        metric = helper.tensor_metrics(value, expected)
        if precision == "float64":
            metric.update(helper.tolerance_check(value, expected, **tol))
            report["pass"] = report["pass"] and metric["isclose"]
        report["metrics_vs_fp64_oracle"][name] = metric
    if precision == "float64":
        deltas = {}
        for name, p in model.named_parameters():
            if name in current["grads"] and name in oracle["grads"]:
                start = p.detach().cpu()
                actual = start.clone().add_(current["grads"][name], alpha=-1e-3) - start
                gold_start = start.clone()
                expected = gold_start.clone().add_(oracle["grads"][name], alpha=-1e-3) - gold_start
                m = helper.tensor_metrics(actual, expected)
                m.update(helper.tolerance_check(actual, expected, rtol=1e-8, atol=1e-12))
                deltas[name] = m
                report["pass"] = report["pass"] and m["isclose"]
        report["sgd_delta_comparisons"] = deltas
        rpb = [n for n in current["grads"] if n.endswith(".rpb")]
        report["pass"] = report["pass"] and not report["missing"] and not report["unexpected"] and not report["nonfinite"] and not report["nonzero_gradient_failures"] and bool(rpb) and len(deltas) == len(dict(model.named_parameters()))
    else:
        report["pass"] = not report["missing"] and not report["unexpected"] and not report["nonfinite"]
        delta_metrics = {}
        # Report actual rounded FP32-master SGD changes against the FP64 oracle;
        # these values are informative only for lower-precision configurations.
        for name, parameter in model.named_parameters():
            if name not in current["grads"] or name not in oracle["grads"]:
                continue
            start = parameter.detach().cpu()
            actual = start.clone().add_(current["grads"][name], alpha=-1e-3) - start
            gold_start = start.double()
            expected = gold_start.clone().add_(oracle["grads"][name], alpha=-1e-3) - gold_start
            delta_metrics[name] = helper.tensor_metrics(actual.double(), expected)
        report["sgd_delta_vs_fp64_oracle"] = delta_metrics
    return report


def summarize_correctness(report: dict, precision: str) -> dict:
    metrics = report.get("metrics_vs_fp64_oracle", {})
    out = metrics.get("output", {})
    input_grad = metrics.get("grad:input", {})
    parameter_errors = [v.get("max_abs", 0.0) for k,v in metrics.items() if k.startswith("grad:") and k != "grad:input"]
    delta_errors = [v.get("max_abs", 0.0) for v in report.get("sgd_delta_comparisons", report.get("sgd_delta_vs_fp64_oracle", {})).values()]
    return {"classification": "FP64 tolerance pass" if precision == "float64" and report.get("pass") else ("FP64 tolerance failure" if precision == "float64" else ("valid; diagnostic drift" if report.get("pass") else "invalid gradients/output")),
            "output_max_abs": out.get("max_abs"), "input_gradient_max_abs": input_grad.get("max_abs"),
            "max_parameter_gradient_abs": max(parameter_errors) if parameter_errors else None,
            "max_sgd_delta_abs": max(delta_errors) if delta_errors else None}


def summarize(rows):
    return {phase: {str(p): percentile([x[key] for x in rows], p) for p in (10, 50, 90)} for phase, key in [("total_wall_ms", "wall_total_ms"), ("forward_device_ms", "device_forward_ms"), ("backward_including_loss_device_ms", "device_backward_including_loss_ms"), ("total_device_ms", "device_total_ms")]}


def percentile(values, p):
    vals = sorted(values)
    return vals[min(len(vals)-1, max(0, math.ceil(p/100*len(vals))-1))]


def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def runtime_info(torch, natten, device):
    import importlib.metadata
    try: direct = importlib.metadata.distribution("natten").read_text("direct_url.json")
    except Exception: direct = None
    return {"torch": torch.__version__, "cuda_runtime": torch.version.cuda, "natten": natten.__version__, "natten_direct_url": direct,
            "gpu": torch.cuda.get_device_name(device), "gpu_capability": torch.cuda.get_device_capability(device),
            "device_name": str(device), "python": sys.version, "torch_tf32_cublas_override": os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
            "torch_inductor_cache_dir": os.getenv("TORCHINDUCTOR_CACHE_DIR"), "triton_cache_dir": os.getenv("TRITON_CACHE_DIR"),
            "compiler_cache_policy": "existing cache contents reused when present; no cache purge; first-call wall time includes mask construction, compile/cache load and full forward/loss/backward; not a cold-compile-only measurement"}


def load_helper_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("nat_profile_helper", HELPER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load benchmark helper at {HELPER}")
    module = importlib.util.module_from_spec(spec)
    # TorchDynamo resolves the Python globals for flex_attention score_mods by
    # importing their defining module name, so it must be registered before exec.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("supervisor", "fixture", "oracle", "profile"), default="supervisor")
    parser.add_argument("--output-dir")
    parser.add_argument("--reuse-assets", help="reuse fixture.pt and oracle_fp64.pt from an existing run directory")
    parser.add_argument("--fixture")
    parser.add_argument("--oracle")
    parser.add_argument("--result")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--natten-reference", choices=("gemm", "naive"), default="gemm")
    parser.add_argument("--precision", choices=("float64", "float32", "float16_amp"))
    parser.add_argument("--implementation", choices=("natten_gemm", "flex_eager", "flex_triton"))
    parser.add_argument("--precisions", help="comma-separated float64,float32,float16_amp")
    parser.add_argument("--implementations", help="comma-separated natten_gemm,flex_eager,flex_triton")
    parser.add_argument("--case", action="append", help="exact case id, repeatable; for example float32_flex_triton")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--memory-iterations", type=int, default=3)
    parser.add_argument("--compile-mode", choices=("eager", "default", "max-autotune-no-cudagraphs"), default="default", help="compiled Flex diagnostic mode")
    parser.add_argument("--compile-scope", choices=("kernel", "module"), default="kernel", help="compiled low-precision Flex region; FP64 and eager cases are uncompiled")
    parser.add_argument("--mask-block-size", type=int, choices=(16, 32, 64, 128), default=128, help="compiled Flex diagnostic mask block size")
    parser.add_argument("--kernel-options", default="{}", help="JSON FlexKernelOptions object for compiled Flex diagnostics")
    parser.add_argument("--trace", action="append", default=[], help="case id to trace; repeatable")
    parser.add_argument("--trace-enabled", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--verbose", action="store_true", help="print timing distributions and allocator phase breakdowns")
    ns = parser.parse_args()
    if min(ns.warmups, ns.iterations, ns.memory_iterations) < 1:
        parser.error("warmups, iterations and memory-iterations must be positive")
    try:
        opts = validate_kernel_options(ns.kernel_options)
    except (ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    if opts.get("BACKEND", "TRITON") != "TRITON":
        parser.error("profile flex_triton requires kernel-options BACKEND=TRITON")
    if ns.worker == "profile" and (not ns.precision or not ns.implementation or not ns.fixture or not ns.oracle or not ns.result):
        parser.error("profile workers require --precision, --implementation, --fixture, --oracle and --result")
    if ns.worker == "supervisor":
        return supervisor(ns)
    return worker(ns)


if __name__ == "__main__":
    raise SystemExit(main())
