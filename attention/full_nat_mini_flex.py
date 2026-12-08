#!/usr/bin/env python3
"""Experimental full NAT-Mini parity driver; intentionally standalone."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from typing import get_args, get_origin

import torch
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from readable_reporting import markdown_table, render_table, write_csv, write_json


ROOT = Path(__file__).resolve().parents[1]
NAT_SOURCE = ROOT / "lightstream" / "models" / "nat" / "nat.py"
SUPPORTED_MODES = ("default", "max-autotune-no-cudagraphs")
MASK_CACHE: dict[tuple[Any, ...], Any] = {}


def load_reference_module():
    spec = importlib.util.spec_from_file_location("lightstream_nat_reference", NAT_SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load reference source: {NAT_SOURCE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def enum_choices(enum_type) -> list[str]:
    if get_origin(enum_type) is not None:
        return [str(value) for value in get_args(enum_type)]
    return [member.name for member in enum_type]


def print_options() -> None:
    import torch.nn.attention.flex_attention as fa
    import natten
    import natten.functional as nf

    backend_enum = getattr(fa, "_Backend", None)
    options = list(getattr(fa.FlexKernelOptions, "__annotations__", {}))
    rows = [
        ("PyTorch", torch.__version__), ("NATTEN", natten.__version__),
        ("CUDA available", torch.cuda.is_available()),
        ("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable"),
        ("FP64 primary", "eager FlexAttention vs NATTEN (gemm default)"),
        ("Lower precision default", "FP32 compiled TRITON; optional FP16 AMP"),
        ("Compile modes", ", ".join(SUPPORTED_MODES)),
        ("Mask block sizes", "16, 32, 64, 128"),
        ("Kernel option fields", ", ".join(options) or "none"),
        ("Flex backends", ", ".join(enum_choices(backend_enum) if backend_enum else []) or "none"),
        ("NATTEN GEMM route", natten.is_gemm_na_enabled()),
        ("NATTEN fused NA / FNA", f"{natten.is_fused_na_enabled()} / {natten.is_fna_enabled()}"),
        ("NATTEN TF32 GEMM", natten.is_tf32_in_gemm_na_enabled()),
        ("Force/use FlexAttention", f"{nf.should_force_flex_attention()} / {nf.should_use_flex_attention()}"),
    ]
    print(render_table(("Option", "Value"), rows))


def run_rpb_indexing_check() -> dict[str, Any]:
    import natten
    from natten.functional import na2d_qk

    device = "cuda" if torch.cuda.is_available() else "cpu"
    query = torch.zeros((1, 1, 5, 5, 2), dtype=torch.float32, device=device)
    rpb = torch.arange(25, dtype=torch.float32, device=device).reshape(1, 5, 5)
    qk = na2d_qk(query, query, kernel_size=3, rpb=rpb)
    positions = {"top_left": (0, 0), "top_edge": (0, 2), "left_edge": (2, 0), "center": (2, 2), "bottom_right": (4, 4)}
    expected = {
        "top_left": [12.0, 13.0, 14.0, 17.0, 18.0, 19.0, 22.0, 23.0, 24.0],
        "top_edge": [11.0, 12.0, 13.0, 16.0, 17.0, 18.0, 21.0, 22.0, 23.0],
        "left_edge": [7.0, 8.0, 9.0, 12.0, 13.0, 14.0, 17.0, 18.0, 19.0],
        "center": [6.0, 7.0, 8.0, 11.0, 12.0, 13.0, 16.0, 17.0, 18.0],
        "bottom_right": [0.0, 1.0, 2.0, 5.0, 6.0, 7.0, 10.0, 11.0, 12.0],
    }
    observed = {name: qk[0, 0, y, x].detach().cpu().tolist() for name, (y, x) in positions.items()}
    matches = {name: observed[name] == expected[name] for name in positions}
    return {
        "check": "natten_asymmetric_rpb_indexing", "natten": natten.__version__,
        "device": device, "shape": list(qk.shape), "kernel_size": 3,
        "rpb": "arange(25).reshape(1,5,5)", "queries": {"top_left": [0, 0], "top_edge": [0, 2], "left_edge": [2, 0], "center": [2, 2], "bottom_right": [4, 4]},
        "qk_by_query": observed, "expected_qk_by_query": expected, "matches": matches,
        "indexing": "key_position - query_position + kernel_size - 1; boundary windows shift to stay full-sized",
        "pass": all(matches.values()),
    }


def sha_state(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    metric_dtype = torch.float64 if actual.dtype == torch.float64 or expected.dtype == torch.float64 else torch.float32
    a = actual.detach().to(metric_dtype)
    e = expected.detach().to(metric_dtype)
    delta = (a - e).abs()
    denom = torch.linalg.vector_norm(e)
    return {
        "shape": list(actual.shape),
        "actual_dtype": str(actual.dtype),
        "expected_dtype": str(expected.dtype),
        "finite": bool(torch.isfinite(actual).all().item()),
        "max_abs": float(delta.max().item()) if delta.numel() else 0.0,
        "mean_abs": float(delta.mean().item()) if delta.numel() else 0.0,
        "rmse": float(delta.square().mean().sqrt().item()) if delta.numel() else 0.0,
        "rel_l2": float((torch.linalg.vector_norm(a - e) / denom.clamp_min(1e-30)).item()),
        "expected_norm": float(denom.item()),
        "actual_nonzero": int(torch.count_nonzero(actual).item()),
        "expected_nonzero": int(torch.count_nonzero(expected).item()),
    }


def tolerance_check(actual: torch.Tensor, expected: torch.Tensor, rtol: float, atol: float) -> dict[str, Any]:
    if actual.shape != expected.shape:
        return {"rtol": rtol, "atol": atol, "isclose": False, "failed_elements": max(actual.numel(), expected.numel()), "element_count": actual.numel(), "shape_mismatch": {"actual": list(actual.shape), "expected": list(expected.shape)}}
    dtype = torch.float64 if actual.dtype == torch.float64 or expected.dtype == torch.float64 else torch.float32
    close = torch.isclose(actual.detach().to(dtype), expected.detach().to(dtype), rtol=rtol, atol=atol)
    return {"rtol": rtol, "atol": atol, "isclose": bool(close.all().item()), "failed_elements": int((~close).sum().item()), "element_count": close.numel()}


def serializable_options(options: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.name if hasattr(v, "name") else v) for k, v in options.items()}


def capture_stages(model: nn.Module, output: dict[str, torch.Tensor]):
    hooks = []
    for i, level in enumerate(model.levels):
        hooks.append(level.register_forward_hook(lambda _m, _i, out, i=i: output.__setitem__(f"stage_{i}", out)))
    return hooks


def run_forward_backward(model: nn.Module, inputs: torch.Tensor, upstream: torch.Tensor, autocast_dtype=None):
    stage_outputs: dict[str, torch.Tensor] = {}
    hooks = capture_stages(model, stage_outputs)
    model.zero_grad(set_to_none=True)
    start = time.perf_counter()
    if autocast_dtype is None:
        logits = model(inputs)
    else:
        with torch.autocast(device_type="cuda", dtype=autocast_dtype):
            logits = model(inputs)
    torch.cuda.synchronize()
    forward_seconds = time.perf_counter() - start
    loss = (logits.float() * upstream.float()).sum() if autocast_dtype is not None else (logits * upstream).sum()
    start = time.perf_counter()
    loss.backward()
    torch.cuda.synchronize()
    backward_seconds = time.perf_counter() - start
    for hook in hooks:
        hook.remove()
    stage_outputs["logits"] = logits
    grads = {"input": inputs.grad.detach().clone()} if inputs.grad is not None else {}
    grads.update({name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None})
    return stage_outputs, grads, {"forward_seconds": forward_seconds, "backward_seconds": backward_seconds}


def report_path(path: str | None, label: str = "full_nat_mini") -> Path:
    if path:
        return Path(path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return ROOT / "attention" / "results" / f"{label}_{stamp}.json"


def _max_value(items) -> float | None:
    values = [value.get("max_abs") for value in items if isinstance(value, dict) and isinstance(value.get("max_abs"), (int, float))]
    return max(values) if values else None


def _format_metric(value) -> str:
    return "n/a" if value is None else f"{value:.3e}"


def accuracy_rows(report: dict[str, Any]) -> list[list[str]]:
    primary = report.get("primary_fp64", {})
    comparisons = primary.get("comparisons", {})
    stages = [v for k, v in comparisons.items() if k.startswith("forward.stage_")]
    output_delta = comparisons.get("forward.logits", {}).get("max_abs")
    input_grads = [v for k, v in comparisons.items() if k == "grad.input"]
    param_grads = [v for k, v in comparisons.items() if k.startswith("grad.") and k != "grad.input"]
    deltas = list(primary.get("sgd_delta_comparisons", {}).values())
    ref_summary = primary.get("natten_gradient_summary", {})
    cand_summary = primary.get("flex_gradient_summary") or {}
    rpb_count = sum(name.endswith(".rpb") for name, value in cand_summary.get("rpb", {}).items() if value.get("finite"))
    nonfinite_param_count = sum(not bool(value.get("finite", False)) for key, value in comparisons.items()
                                if key.startswith("grad.") and key != "grad.input" and isinstance(value, dict))
    completeness = "baseline only" if report.get("status") == "baseline_only" else (
        f"param grads {cand_summary.get('gradient_count', 0)}/{cand_summary.get('parameter_count', 0)}, "
        f"missing {len(cand_summary.get('missing', []))}, nonfinite {nonfinite_param_count}/{cand_summary.get('parameter_count', 0)}; "
        f"RPB {rpb_count}/18 finite, missing {max(0, 18 - len(cand_summary.get('rpb', {})))}, "
        f"nonfinite {sum(not value.get('finite', False) for name, value in cand_summary.get('rpb', {}).items() if name.endswith('.rpb'))}; "
        f"input {'finite' if cand_summary.get('input_finite') else 'missing/nonfinite'}")
    rpb_values = list(cand_summary.get("rpb", {}).values())
    if not cand_summary:
        ref_rpb_finite = sum(value.get("finite", False) for value in ref_summary.get("rpb", {}).values())
        completeness = (f"NATTEN baseline: param grads {ref_summary.get('gradient_count', 0)}/{ref_summary.get('parameter_count', 0)}, "
                        f"missing {len(ref_summary.get('missing', []))}, nonfinite {'yes' if not ref_summary.get('finite', False) else 'no'}; "
                        f"RPB {ref_rpb_finite}/18 finite, missing {max(0, 18 - len(ref_summary.get('rpb', {})))}, "
                        f"nonfinite {sum(not value.get('finite', False) for value in ref_summary.get('rpb', {}).values())}; "
                        f"input {'finite' if ref_summary.get('input_finite') else 'missing/nonfinite'}")
    rows = [["FP64 primary", _format_metric(output_delta), _format_metric(_max_value(stages)), _format_metric(_max_value(input_grads)),
             _format_metric(_max_value(param_grads)), _format_metric(_max_value(deltas)), primary.get("status", "unknown").upper()]]
    for item in report.get("low_precision_reports", []):
        dtype = item.get("dtype", "lower precision").upper()
        stage_metrics = item.get("flex_vs_fp64_oracle", {}).get("stages", {})
        grad_metrics = item.get("flex_vs_fp64_oracle", {}).get("grads", {})
        output_delta = stage_metrics.get("logits", {}).get("max_abs")
        stage_delta = _max_value([value for key, value in stage_metrics.items() if key.startswith("stage_")])
        input_delta = grad_metrics.get("input", {}).get("max_abs")
        param_delta = _max_value([v for k, v in grad_metrics.items() if k != "input"])
        sgd_delta = _max_value(list(item.get("sgd_delta_vs_fp64_oracle", {}).get("flex", {}).values()))
        status = item.get("status", "unknown")
        if status == "diagnostic_completed": status = "INFO (non-gating)"
        elif status == "diagnostic_error": status = "ERROR (non-gating)"
        elif status == "diagnostic_incomplete": status = "INCOMPLETE (non-gating)"
        rows.append([dtype, _format_metric(output_delta), _format_metric(stage_delta), _format_metric(input_delta), _format_metric(param_delta), _format_metric(sgd_delta), status.upper()])
    if not cand_summary:
        baseline_status = "INFO (no Flex comparison)" if report.get("status") == "baseline_only" else primary.get("status", "error").upper() + " (baseline only)"
        rows = [["FP64 baseline", "n/a", "n/a", "n/a", "n/a", "n/a", baseline_status]]
    report["_human_completeness"] = completeness
    report["_human_rpb_values"] = rpb_values
    return rows


def save_report(report: dict[str, Any], path: str | None, *, label: str = "full_nat_mini", header: str | None = None) -> None:
    target = report_path(path, label)
    write_json(target, report)
    rows = accuracy_rows(report) if "primary_fp64" in report else [[report.get("check", "check"), "PASS" if report.get("pass") else "FAIL"]]
    csv_path = target.with_suffix(".csv")
    md_path = target.with_suffix(".md")
    headers = ["Precision", "Max output Δ", "Max stage Δ", "Max input grad Δ", "Max parameter grad Δ", "Max actual SGD Δ", "Status"]
    if "primary_fp64" not in report:
        headers = ["Check", "Status"]
    write_csv(csv_path, headers, rows)
    summary = [f"# {header or report.get('kind') or report.get('check', 'Attention report')}", ""]
    details = report.get("runtime", {})
    if details:
        summary += [f"GPU: {details.get('gpu', 'unknown')} | precision: FP64 primary, lower precision diagnostic rows as listed | workload: batch 1, 224×224 evaluation | weights: {report.get('weights', 'unknown')} | config: eager native Flex vs NATTEN {report.get('primary_fp64', {}).get('execution', {}).get('natten_reference', 'n/a')}", ""]
    summary += [markdown_table(headers, rows), ""]
    if "primary_fp64" in report:
        summary += [f"Completeness: {report.get('_human_completeness', '')}", f"Overall FP64 status: {report.get('status', 'unknown').upper()}", ""]
        failures = report.get("primary_fp64", {}).get("failures", [])
        if failures:
            summary += ["Failure details: " + ", ".join(str(x) for x in failures[:10]), ""]
    summary += [f"Detailed JSON: `{target.name}`", f"CSV summary: `{csv_path.name}`", ""]
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(summary), encoding="utf-8")
    print(header or "Full NAT-Mini accuracy summary")
    if details:
        print(f"GPU: {details.get('gpu', 'unknown')} | precision: FP64 primary | workload: batch 1, 224×224 evaluation | weights: {report.get('weights', 'unknown')} | config: eager native Flex vs NATTEN {report.get('primary_fp64', {}).get('execution', {}).get('natten_reference', 'n/a')}")
    print(render_table(headers, rows))
    if "primary_fp64" in report:
        print(f"Completeness: {report.get('_human_completeness', '')}")
        if report.get("status") == "pass":
            print("FP64 tolerance gate: PASS")
        elif report.get("status") == "baseline_only":
            print("FP64 baseline completed; Flex tolerance gate was not run.")
        else:
            print(f"FP64 tolerance gate: {str(report.get('status', 'error')).upper()}")
        for item in report.get("low_precision_reports", []):
            if item.get("status") in ("diagnostic_error", "diagnostic_incomplete"):
                reason = str(item.get("error") or "gradient or finite-value checks incomplete").splitlines()[0][:200]
                print(f"{item.get('dtype', 'diagnostic')} diagnostic {item.get('status')}: {reason}")
    else:
        print(f"Result: {'PASS' if report.get('pass') else 'FAIL'}")
    print(f"Saved JSON: {target}\nSaved CSV: {csv_path}\nSaved Markdown: {md_path}")


def harness_exit_code(primary_status: str, low_precision_reports: list[dict[str, Any]]) -> int:
    """Only the FP64 primary decides success; diagnostics are deliberately non-gating."""
    del low_precision_reports
    return 0 if primary_status in ("pass", "baseline_only") else 1


def parse_kernel_options(raw: str):
    import torch.nn.attention.flex_attention as fa

    options = json.loads(raw)
    if not isinstance(options, dict):
        raise ValueError("--kernel-options must be a JSON object")
    allowed = set(fa.FlexKernelOptions.__annotations__)
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"unsupported kernel option(s) for installed torch: {sorted(unknown)}")
    backend_enum = getattr(fa, "_Backend", None)
    if "BACKEND" in options:
        value = options["BACKEND"]
        choices = enum_choices(backend_enum) if backend_enum else []
        if value not in choices:
            raise ValueError(f"BACKEND must be one of {choices}, got {value!r}")
    return options


def neighborhood_block_mask(height: int, width: int, kernel: int, dilation: int, device: torch.device, block_size: int):
    key = (height, width, kernel, dilation, str(device), block_size)
    if key in MASK_CACHE:
        return MASK_CACHE[key]
    n = height * width
    extent = (kernel - 1) * dilation + 1
    left = (kernel // 2) * dilation

    def mask_mod(_b, _h, q_idx, kv_idx):
        qy, qx = q_idx // width, q_idx % width
        ky, kx = kv_idx // width, kv_idx % width
        start_y = torch.clamp(qy - left, min=0, max=max(height - extent, 0))
        start_x = torch.clamp(qx - left, min=0, max=max(width - extent, 0))
        dy, dx = ky - start_y, kx - start_x
        return (
            (q_idx < n) & (kv_idx < n)
            & (dy >= 0) & (dy < extent) & (dx >= 0) & (dx < extent)
            & (dy % dilation == 0) & (dx % dilation == 0)
        )

    result = create_block_mask(mask_mod, B=None, H=None, Q_LEN=n, KV_LEN=n, device=device, BLOCK_SIZE=block_size)
    MASK_CACHE[key] = result
    return result


class FlexNeighborhoodAttention2D(nn.Module):
    """Torch-only replacement matching the NATTEN module parameter names."""

    def __init__(self, source: nn.Module, options: dict[str, Any], compile_mode: str, block_size: int, qk_scaling: str, compile_scope: str = "kernel"):
        super().__init__()
        self.dim = source.qkv.in_features
        self.num_heads = source.num_heads
        self.head_dim = source.head_dim
        self.kernel_size = tuple(source.kernel_size)
        self.dilation = tuple(source.dilation)
        self.scale = source.scale
        self.qkv = copy.deepcopy(source.qkv)
        self.proj = copy.deepcopy(source.proj)
        self.rpb = nn.Parameter(source.rpb.detach().clone()) if source.rpb is not None else None
        self.attn_drop = nn.Dropout(source.attn_drop_rate)
        self.proj_drop = nn.Dropout(source.proj_drop.p)
        self.options = options
        self.block_size = block_size
        self.qk_scaling = qk_scaling
        self.compile_scope = compile_scope
        self.kernel = flex_attention if compile_mode == "eager" or compile_scope == "module" else torch.compile(flex_attention, mode=compile_mode)
        self.module_impl = torch.compile(self._module_forward, mode=compile_mode, fullgraph=True) if compile_mode != "eager" and compile_scope == "module" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, height, width, channels = x.shape
        mask = neighborhood_block_mask(height, width, self.kernel_size[0], self.dilation[0], x.device, self.block_size)
        if self.module_impl is not None:
            return self.module_impl(x, mask)
        return self._module_forward(x, mask)

    def _module_forward(self, x: torch.Tensor, mask) -> torch.Tensor:
        b, height, width, channels = x.shape
        qkv = self.qkv(x).reshape(b, height, width, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=3)
        q = q.permute(0, 3, 1, 2, 4).reshape(b, self.num_heads, height * width, self.head_dim)
        k = k.permute(0, 3, 1, 2, 4).reshape(b, self.num_heads, height * width, self.head_dim)
        v = v.permute(0, 3, 1, 2, 4).reshape(b, self.num_heads, height * width, self.head_dim)
        rpb = self.rpb
        kernel = self.kernel_size[0]
        dilation = self.dilation[0]
        scale = self.scale
        if self.qk_scaling == "pre":
            q = q * scale
            scale = 1.0

        def score_mod(score, _b, head, q_idx, kv_idx):
            qy, qx = q_idx // width, q_idx % width
            ky, kx = kv_idx // width, kv_idx % width
            # Verified against NATTEN 0.17.5's na2d_qk asymmetric-RPB oracle:
            # index = key_position - query_position + kernel_size - 1.
            iy = torch.clamp((ky - qy) // dilation + kernel - 1, 0, 2 * kernel - 2)
            ix = torch.clamp((kx - qx) // dilation + kernel - 1, 0, 2 * kernel - 2)
            return score + rpb[head, iy, ix]

        out = self.kernel(q, k, v, score_mod=score_mod, block_mask=mask, scale=scale, kernel_options=self.options)
        out = out.transpose(1, 2).reshape(b, height, width, channels)
        return self.proj_drop(self.proj(out))


def install_flex_attention(model: nn.Module, options: dict[str, Any], compile_mode: str, block_size: int, qk_scaling: str, compile_scope: str = "kernel"):
    for level in model.levels:
        for layer in level.blocks:
            source = layer.attn
            if source.kernel_size[0] != source.kernel_size[1] or source.kernel_size[0] % 2 != 1 or source.dilation != (1, 1):
                raise NotImplementedError("this full-model candidate currently requires square odd kernels and dilation 1")
            layer.attn = FlexNeighborhoodAttention2D(source, options, compile_mode, block_size, qk_scaling, compile_scope)


def load_model(args, reference):
    if args.weights == "pretrained":
        return reference.nat_mini(pretrained=True, num_classes=1000)
    model = reference.nat_mini(pretrained=False, num_classes=1000)
    if args.weights == "checkpoint":
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        model.load_state_dict(checkpoint)
    return model


def compare_tensors(actual: torch.Tensor, expected: torch.Tensor, tol: dict[str, float] | None = None):
    result = tensor_metrics(actual, expected)
    if tol is not None:
        result.update(tolerance_check(actual, expected, **tol))
    return result


def compare_collections(actual_stages, expected_stages, actual_grads, expected_grads, tolerances):
    out, failures = {}, []
    for name in expected_stages:
        if name not in actual_stages:
            failures.append(f"missing_stage:{name}")
            continue
        item = compare_tensors(actual_stages[name], expected_stages[name], tolerances["forward"])
        out[f"forward.{name}"] = item
        if not item["finite"] or not item["isclose"]:
            failures.append(f"forward:{name}")
    for name, expected in expected_grads.items():
        if name not in actual_grads:
            failures.append(f"missing_gradient:{name}")
            continue
        key = "input_grad" if name == "input" else "parameter_grad"
        item = compare_tensors(actual_grads[name], expected, tolerances[key])
        out[f"grad.{name}"] = item
        if not item["finite"] or not item["isclose"]:
            failures.append(f"gradient:{name}")
    return out, failures


def run_attention_layer_fp64_check(device: str, seed: int, natten_reference: str) -> dict[str, Any]:
    import natten
    natten.use_tf32_in_gemm_na(False); natten.use_fused_na(False); natten.use_fna(False)
    natten.use_gemm_na(natten_reference == "gemm")
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    source=natten.NeighborhoodAttention2D(dim=64,num_heads=4,kernel_size=7,rel_pos_bias=True).to(device).double().eval()
    candidate=FlexNeighborhoodAttention2D(source,{},"eager",128,"pre").to(device).double().eval()
    candidate.load_state_dict(source.state_dict())
    gen=torch.Generator(device=device).manual_seed(seed+1)
    xref=torch.randn((1,7,9,64),generator=gen,device=device,dtype=torch.float64,requires_grad=True)
    xcand=xref.detach().clone().requires_grad_(True); upstream=torch.randn((1,7,9,64),generator=gen,device=device,dtype=torch.float64)
    out_ref=source(xref); out_flex=candidate(xcand)
    (out_ref*upstream).sum().backward(); (out_flex*upstream).sum().backward()
    metrics={"forward":compare_tensors(out_flex,out_ref,{"rtol":1e-8,"atol":1e-10})}
    ref_grads={"input":xref.grad}
    flex_grads={"input":xcand.grad}
    ref_grads.update({n:p.grad for n,p in source.named_parameters() if p.grad is not None})
    flex_grads.update({n:p.grad for n,p in candidate.named_parameters() if p.grad is not None})
    expected={"input"}|set(dict(source.named_parameters()))
    missing_ref=sorted(expected-set(ref_grads)); missing_flex=sorted(expected-set(flex_grads))
    for name in sorted(expected & set(ref_grads) & set(flex_grads)):
        metrics[f"grad.{name}"]=compare_tensors(flex_grads[name],ref_grads[name],{"rtol":1e-8,"atol":1e-10})
    rpb={name:{"finite":bool(torch.isfinite(grad).all()),"nonzero":int(torch.count_nonzero(grad))} for name,grad in flex_grads.items() if name == "rpb" or name.endswith(".rpb")}
    failures=[name for name,item in metrics.items() if not item["finite"] or not item["isclose"]]
    if missing_ref or missing_flex: failures.append("missing_named_gradient")
    if not all(bool(torch.isfinite(g).all()) for g in ref_grads.values()) or not all(bool(torch.isfinite(g).all()) for g in flex_grads.values()): failures.append("nonfinite_gradient")
    if not rpb or any(not v["finite"] or not v["nonzero"] for v in rpb.values()): failures.append("rpb_gradient_invalid")
    return {"check":"single_attention_module_fp64_autograd","execution":{"natten_reference":natten_reference,"dtype":"float64","flex":"native FlexAttention eager/uncompiled",
        "input_dtype":str(xcand.dtype),"upstream_dtype":str(upstream.dtype),"output_dtype":str(out_flex.dtype),"gradient_dtype":str(flex_grads["input"].dtype)},
        "shape":[1,7,9,64],"kernel_size":7,"weights_state_sha256_fp64":sha_state(source),"tolerances":{"rtol":1e-8,"atol":1e-10},
        "gradient_completeness":{"expected":len(expected),"natten":len(ref_grads),"flex":len(flex_grads),"missing_natten":missing_ref,"missing_flex":missing_flex,"rpb":rpb},
        "metrics":metrics,"failures":failures,"pass":not failures}


def gradient_summary(model, grads, input_tensor):
    expected = {"input"} | set(dict(model.named_parameters()))
    missing, unexpected = sorted(expected - set(grads)), sorted(set(grads) - expected)
    rpb = {name: {"finite": bool(torch.isfinite(grad).all()), "nonzero": int(torch.count_nonzero(grad)), "l2": float(grad.norm())}
           for name, grad in grads.items() if name.endswith(".rpb")}
    return {
        "parameter_count": len(expected) - 1, "gradient_count": len(grads) - (1 if "input" in grads else 0),
        "missing": missing, "unexpected": unexpected,
        "finite": all(bool(torch.isfinite(g).all()) for g in grads.values()),
        "input_finite": bool(torch.isfinite(grads["input"]).all()) if "input" in grads else False,
        "input_nonzero": int(torch.count_nonzero(grads["input"])) if "input" in grads else 0,
        "nonzero_parameter_grad_count": sum(bool(torch.count_nonzero(g)) for n, g in grads.items() if n != "input"),
        "rpb": rpb,
    }


def build_low_precision_run(model_fp32, inputs_fp32, upstream_fp32, args, device, low_dtype):
    import natten
    name = "float16_amp" if low_dtype == torch.float16 else "float32"
    amp = low_dtype == torch.float16
    options = parse_kernel_options(args.kernel_options)
    if args.backend:
        raw = dict(options); raw["BACKEND"] = args.backend
        options = parse_kernel_options(json.dumps(raw))
    ref = copy.deepcopy(model_fp32).to(device).eval()
    flex = copy.deepcopy(model_fp32).to(device).eval()
    effective_scope = args.compile_scope if args.compile_mode != "eager" else "eager/uncompiled"
    install_flex_attention(flex, options, args.compile_mode, args.mask_block_size, args.qk_scaling, args.compile_scope)
    xref = inputs_fp32.detach().clone().requires_grad_(True)
    xflex = inputs_fp32.detach().clone().requires_grad_(True)
    amp_dtype = low_dtype if amp else None
    # Reference and Flex use identical FP32 master parameters and input/upstream values.
    ref_stages, ref_grads, ref_timing = run_forward_backward(ref, xref, upstream_fp32, amp_dtype)
    flex_stages, flex_grads, flex_timing = run_forward_backward(flex, xflex, upstream_fp32, amp_dtype)
    return {"name": name, "execution": {"reference": "NATTEN native route", "flex": "compiled/configured FlexAttention", "compile_mode": args.compile_mode, "compile_scope": effective_scope,
            "backend": options.get("BACKEND", "default"), "autocast": "cuda float16 forward only; backward outside autocast; no GradScaler" if amp else None,
            "master_parameter_dtype": "float32", "input_dtype": "float32", "forward_compute_dtype": "autocast float16" if amp else "float32",
            "natten_reference": args.natten_reference},
            "natten": {"stages": ref_stages, "grads": ref_grads, "timings": ref_timing},
            "flex": {"stages": flex_stages, "grads": flex_grads, "timings": flex_timing}}


def main() -> int:
    parser = argparse.ArgumentParser(description="FP64-first full NAT-Mini parity harness; compiled/AMP runs are diagnostics")
    parser.add_argument("--list-options", action="store_true")
    parser.add_argument("--check-rpb-indexing", action="store_true")
    parser.add_argument("--check-attention-layer", action="store_true")
    parser.add_argument("--baseline-only", action="store_true", help="run the FP64 NATTEN oracle only; status is baseline_only")
    parser.add_argument("--weights", choices=("random", "pretrained", "checkpoint"), default="random")
    parser.add_argument("--natten-reference", choices=("gemm", "naive"), default="gemm")
    parser.add_argument("--checkpoint")
    parser.add_argument("--backend", default="TRITON", help="low-precision diagnostic Flex backend (default TRITON); ignored by FP64 primary")
    parser.add_argument("--kernel-options", default="{}")
    parser.add_argument("--compile-mode", choices=("eager",) + SUPPORTED_MODES, default="default", help="low-precision diagnostic compile mode; FP64 primary is always eager/uncompiled")
    parser.add_argument("--compile-scope", choices=("kernel", "module"), default="kernel", help="compiled low-precision Flex region; eager/FP64 paths are uncompiled")
    parser.add_argument("--mask-block-size", type=int, choices=(16, 32, 64, 128), default=128, help="low-precision diagnostic mask block size; FP64 primary is fixed at 128")
    parser.add_argument("--qk-scaling", choices=("pre", "post"), default="pre", help="low-precision diagnostic scaling; FP64 primary is fixed to pre")
    parser.add_argument("--report-dtypes", nargs="*", choices=("float32", "float16"), default=["float32"], help="optional lower-precision diagnostic runs; bare flag runs none")
    parser.add_argument("--verbose", action="store_true", help="show compact error distributions and worst parameter gradients")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cuda:0"))
    parser.add_argument("--output", help="write detailed JSON report; default is a unique timestamped file under attention/results")
    args = parser.parse_args()
    if args.list_options:
        print_options(); return 0
    if args.check_rpb_indexing:
        result = run_rpb_indexing_check()
        save_report(result, args.output, label="rpb_indexing", header="RPB indexing check")
        return 0 if result["pass"] else 1
    if args.weights == "checkpoint" and not args.checkpoint: parser.error("--weights=checkpoint requires --checkpoint")
    if not torch.cuda.is_available(): raise RuntimeError("this experimental full-model driver requires CUDA")
    os.environ.setdefault("TORCH_HOME", str(ROOT / "attention" / ".cache" / "torch"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    import natten
    import natten.functional as nf
    natten.use_tf32_in_gemm_na(False); natten.use_fused_na(False); natten.use_fna(False)
    natten.use_gemm_na(args.natten_reference == "gemm")
    if args.check_attention_layer:
        # Candidate/backend/compile tuning arguments apply only to low-precision runs.
        result = run_attention_layer_fp64_check(args.device, args.seed, args.natten_reference)
        save_report(result, args.output, label="attention_layer", header="Attention layer FP64 check")
        return 0 if result["pass"] else 1
    reference = load_reference_module()
    runtime = {"torch": torch.__version__, "natten": natten.__version__, "natten_direct_url": __import__("importlib.metadata").metadata.distribution("natten").read_text("direct_url.json"),
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "device": args.device, "torch_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "torch_tf32_cudnn": torch.backends.cudnn.allow_tf32, "matmul_precision": torch.get_float32_matmul_precision(),
        "natten_tf32_gemm": natten.is_tf32_in_gemm_na_enabled(), "natten_gemm_route": natten.is_gemm_na_enabled(),
        "natten_fused_na": natten.is_fused_na_enabled(), "natten_fna": natten.is_fna_enabled(),
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"), "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE")}
    model32 = load_model(args, reference).to(args.device).eval()
    canonical_state_hash = sha_state(model32)
    gen = torch.Generator(device=args.device).manual_seed(args.seed + 1)
    input32 = torch.randn((1,3,224,224), generator=gen, device=args.device, dtype=torch.float32)
    upstream32 = torch.randn((1,1000), generator=gen, device=args.device, dtype=torch.float32)
    canonical_hashes = {"fp32_state_sha256": canonical_state_hash,
        "input_fp32_sha256": hashlib.sha256(input32.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
        "upstream_fp32_sha256": hashlib.sha256(upstream32.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
        "input_fp64_sha256": hashlib.sha256(input32.double().detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
        "upstream_fp64_sha256": hashlib.sha256(upstream32.double().detach().cpu().contiguous().numpy().tobytes()).hexdigest()}
    tol = {"forward":{"rtol":1e-8,"atol":1e-10}, "input_grad":{"rtol":1e-8,"atol":1e-10},
           "parameter_grad":{"rtol":1e-8,"atol":1e-10}, "sgd_update":{"rtol":1e-8,"atol":1e-12}}
    primary = {"execution":{"oracle":"NATTEN", "candidate":"native FlexAttention, eager/unfused", "dtype":"float64", "compile":"not compiled", "compile_scope":"eager/uncompiled", "mask_block_size":128,"qk_scaling":"pre","natten_reference":args.natten_reference,
        "parameter_dtype":"torch.float64", "input_dtype":"torch.float64", "upstream_dtype":"torch.float64", "output_dtype":"torch.float64", "gradient_dtype":"torch.float64", "sgd_update_dtype":"torch.float64"}, "tolerances":tol}
    oracle_stages_cpu, oracle_grads_cpu = {}, {}
    try:
        ref64 = copy.deepcopy(model32).double().to(args.device).eval()
        xref64 = input32.double().detach().requires_grad_(True)
        up64 = upstream32.double()
        torch.cuda.reset_peak_memory_stats(torch.device(args.device))
        ref_stages, ref_grads, ref_time = run_forward_backward(ref64, xref64, up64)
        oracle_stages_cpu={k:v.detach().cpu().clone() for k,v in ref_stages.items()}
        oracle_grads_cpu={k:v.detach().cpu().clone() for k,v in ref_grads.items()}
        ref_summary = gradient_summary(ref64, ref_grads, xref64)
        comparisons, failures = {}, []
        if not args.baseline_only:
            cand64 = copy.deepcopy(model32).double().to(args.device).eval()
            install_flex_attention(cand64, {}, "eager", 128, "pre")
            xcand64 = input32.double().detach().requires_grad_(True)
            cand_stages, cand_grads, cand_time = run_forward_backward(cand64, xcand64, up64)
            cand_summary = gradient_summary(cand64, cand_grads, xcand64)
            comparisons, failures = compare_collections(cand_stages, ref_stages, cand_grads, ref_grads, tol)
        primary_bad = []
        for label, summary in (("natten",ref_summary),) + (() if args.baseline_only else (("flex",cand_summary),)):
            if summary["missing"] or summary["unexpected"] or not summary["finite"] or summary["input_nonzero"] == 0 or summary["nonzero_parameter_grad_count"] != summary["parameter_count"]:
                primary_bad.append(f"{label}_gradient_completeness_finite_nonzero")
            if not summary["rpb"] or any(not v["finite"] or v["nonzero"] == 0 for v in summary["rpb"].values()): primary_bad.append(f"{label}_rpb_gradient_invalid")
        for k,t in ref_stages.items():
            if not torch.isfinite(t).all(): primary_bad.append(f"natten_nonfinite_stage:{k}")
        if not args.baseline_only:
            for k,t in cand_stages.items():
                if not torch.isfinite(t).all(): primary_bad.append(f"flex_nonfinite_stage:{k}")
        failures.extend(primary_bad)
        lr=1e-3; updates={}; delta_fail=[]
        if not args.baseline_only:
            for name,p in ref64.named_parameters():
                if name not in cand_grads or name not in ref_grads: continue
                # Apply the same update to canonical FP32 values promoted to FP64.
                start=model32.get_parameter(name).detach().double()
                ref_updated=start.clone().add_(ref_grads[name], alpha=-lr)
                flex_updated=start.clone().add_(cand_grads[name], alpha=-lr)
                rg=ref_updated-start; fg=flex_updated-start
                updates[name]=compare_tensors(fg,rg,tol["sgd_update"])
                if not updates[name]["isclose"]: delta_fail.append(f"sgd_update:{name}")
        failures.extend(delta_fail)
        primary.update({"status":"baseline_only" if args.baseline_only and not failures else ("pass" if not failures else "fail"), "failures":failures, "comparisons":comparisons,
            "natten_gradient_summary":ref_summary,"flex_gradient_summary":None if args.baseline_only else cand_summary,"sgd_lr":lr,"sgd_delta_comparisons":updates,
            "timings":{"natten":ref_time,"flex":None if args.baseline_only else cand_time,"peak_allocated_bytes":torch.cuda.max_memory_allocated(torch.device(args.device))},
            "state_sha256_fp64_natten":sha_state(ref64), "state_sha256_fp64_flex":None if args.baseline_only else sha_state(cand64)})
        del ref64,xref64,ref_stages,ref_grads
        if not args.baseline_only: del cand64,xcand64,cand_stages,cand_grads
        torch.cuda.empty_cache()
    except Exception as exc:
        primary.update({"status":"error", "error":f"{type(exc).__name__}: {exc}", "failures":["primary_fp64_execution_error"]})
        failures=["primary_fp64_execution_error"]
    report={"experiment":"full_nat_mini_224_fp64_primary", "kind":"fp64_primary_with_low_precision_diagnostics", "argv":sys.argv,
        "weights":args.weights,"seed":args.seed,"input_shape":[1,3,224,224],"checkpoint_path":str(Path(args.checkpoint).resolve()) if args.checkpoint else None,"canonical_identity":canonical_hashes,
        "source_hashes":{"driver_sha256":sha_file(Path(__file__)),"reference_nat_py_sha256":sha_file(NAT_SOURCE)},
        "runtime":runtime,"primary_fp64":primary,"low_precision_reports":[]}
    # low precision errors and unsupported backends remain report-only; only primary FP64 controls exit status.
    low_dtypes = [] if args.baseline_only else args.report_dtypes
    for dtype_name in low_dtypes:
        try:
            dt=torch.float16 if dtype_name=="float16" else torch.float32
            run=build_low_precision_run(model32,input32,upstream32,args,args.device,dt)
            run_report={"dtype":dtype_name,"status":"diagnostic_completed","execution":run["execution"],"timings":{"natten":run["natten"]["timings"],"flex":run["flex"]["timings"]}}
            run_report["actual_tensor_dtypes"]={label:{"stages":{k:str(v.dtype) for k,v in side["stages"].items()},"grads":{k:str(v.dtype) for k,v in side["grads"].items()}} for label,side in (("natten",run["natten"]),("flex",run["flex"]))}
            run_report["natten_vs_fp64_oracle"] = {"stages":{},"grads":{}}
            run_report["flex_vs_fp64_oracle"] = {"stages":{},"grads":{}}
            for label,side in (("natten",run["natten"]),("flex",run["flex"])):
                for key,val in side["stages"].items(): run_report[f"{label}_vs_fp64_oracle"]["stages"][key]=tensor_metrics(val,oracle_stages_cpu[key].to(val.device))
                for key,val in side["grads"].items():
                    if key in oracle_grads_cpu: run_report[f"{label}_vs_fp64_oracle"]["grads"][key]=tensor_metrics(val,oracle_grads_cpu[key].to(val.device))
            run_report["natten_vs_flex_same_precision"] = {"stages":{},"grads":{}}
            for key,val in run["natten"]["stages"].items(): run_report["natten_vs_flex_same_precision"]["stages"][key]=tensor_metrics(run["flex"]["stages"][key],val)
            for key,val in run["natten"]["grads"].items():
                if key in run["flex"]["grads"]: run_report["natten_vs_flex_same_precision"]["grads"][key]=tensor_metrics(run["flex"]["grads"][key],val)
            # Compare actual SGD changes using each model's effective parameter-update dtype.
            run_report["sgd_delta_vs_fp64_oracle"]={"natten":{},"flex":{}}
            run_report["sgd_delta_natten_vs_flex_same_precision"]={}
            actual_deltas={"natten":{},"flex":{}}
            for label,side in (("natten",run["natten"]),("flex",run["flex"])):
                for pname,param in model32.named_parameters():
                    if pname not in side["grads"] or pname not in oracle_grads_cpu: continue
                    start=param.detach().cpu(); grad=side["grads"][pname].detach().cpu()
                    updated=start.clone().add_(grad.to(start.dtype),alpha=-1e-3)
                    delta=updated-start
                    actual_deltas[label][pname]=delta
                    oracle_start=start.double()
                    oracle_delta=oracle_start.clone().add_(oracle_grads_cpu[pname],alpha=-1e-3)-oracle_start
                    run_report["sgd_delta_vs_fp64_oracle"][label][pname]=tensor_metrics(delta.double(),oracle_delta)
            for pname,delta in actual_deltas["natten"].items():
                if pname in actual_deltas["flex"]:
                    run_report["sgd_delta_natten_vs_flex_same_precision"][pname]=tensor_metrics(actual_deltas["flex"][pname],delta)
            # Low precision is diagnostic, but missing/nonfinite gradients must remain visible.
            expected_names={"input"}|set(dict(model32.named_parameters()))
            low_summaries={}
            for label,side in (("natten",run["natten"]),("flex",run["flex"])):
                grads=side["grads"]; missing=sorted(expected_names-set(grads)); unexpected=sorted(set(grads)-expected_names)
                rpb={name:{"finite":bool(torch.isfinite(grads[name]).all()),"nonzero":int(torch.count_nonzero(grads[name]))} for name in expected_names if (name == "rpb" or name.endswith(".rpb")) and name in grads}
                low_summaries[label]={"gradient_count":len(grads),"expected_gradient_count":len(expected_names),"missing":missing,"unexpected":unexpected,
                    "finite":all(bool(torch.isfinite(v).all()) for v in grads.values()),"rpb":rpb}
            run_report["gradient_summaries"]=low_summaries
            for label,side in (("natten",run["natten"]),("flex",run["flex"])):
                bad=[k for k,v in side["stages"].items() if not bool(torch.isfinite(v).all())]
                run_report.setdefault("nonfinite_stages",{})[label]=bad
            incomplete=any(s["missing"] or s["unexpected"] or not s["finite"] or len(s["rpb"])==0 or any(not x["finite"] or x["nonzero"]==0 for x in s["rpb"].values()) for s in low_summaries.values()) or any(run_report["nonfinite_stages"].values())
            if incomplete: run_report["status"]="diagnostic_incomplete"
            report["low_precision_reports"].append(run_report)
        except Exception as exc:
            report["low_precision_reports"].append({"dtype":dtype_name,"status":"diagnostic_error","error":f"{type(exc).__name__}: {exc}"})
    report["low_precision_status"] = "skipped_baseline_only" if args.baseline_only else [r["status"] for r in report["low_precision_reports"]]
    report["status"] = "baseline_only" if args.baseline_only and primary.get("status")=="baseline_only" else primary.get("status","error")
    save_report(report,args.output)
    if args.verbose or report.get("status") != "pass":
        comparisons = primary.get("comparisons", {})
        param_values = sorted(((key[5:], value.get("max_abs")) for key, value in comparisons.items()
                               if key.startswith("grad.") and key != "grad.input" and isinstance(value, dict)),
                              key=lambda item: item[1] if isinstance(item[1], (int, float)) else float("inf"), reverse=True)
        if param_values:
            print("Largest parameter-gradient differences:")
            print(render_table(("Parameter", "Max absolute Δ"), [[name, _format_metric(value)] for name, value in param_values[:5]]))
        if args.verbose:
            per_param = [value for _, value in param_values if isinstance(value, (int, float))]
            if per_param:
                ordered = sorted(per_param)
                percentile = lambda p: ordered[min(len(ordered)-1, round((len(ordered)-1)*p))]
                print("Parameter-gradient max absolute Δ distribution:")
                print(render_table(("Count", "P10", "Median", "P90", "Max"), [[len(ordered), *[_format_metric(percentile(p)) for p in (0.1, 0.5, 0.9, 1.0)]]]))
        for label, metrics in (("FP64 reference", primary.get("natten_gradient_summary", {})), ("FP64 Flex", primary.get("flex_gradient_summary") or {})):
            if metrics:
                missing = len(metrics.get("missing", []))
                nonfinite = "yes" if not metrics.get("finite", False) else "no"
                print(f"{label}: parameter gradients {metrics.get('gradient_count', 0)}/{metrics.get('parameter_count', 0)}, missing {missing}, nonfinite {nonfinite}")
    return harness_exit_code(primary.get("status", "error"), report["low_precision_reports"])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:
        detail = f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"
        log_path = report_path(None, "attention_error").with_suffix(".log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(traceback.format_exc(), encoding="utf-8")
        print(f"ERROR: {detail}. Details: {log_path}", file=sys.stderr)
        raise SystemExit(1)
