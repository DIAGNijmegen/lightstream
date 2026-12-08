"""M0 CUDA capability probe for captured learned-bias gradients; not NAT parity."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def run_probe(torch, backend, dtype_name):
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    torch.manual_seed(20261206)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = getattr(torch, dtype_name)
    shape = (1, 2, 32, 32)
    # Quantize once so both paths receive exactly the same represented values.
    values = [torch.randn(shape, device="cuda", dtype=dtype) for _ in range(3)]
    values.append(torch.randn((2, 4, 4), device="cuda", dtype=dtype) * 0.05)
    reference = [x.detach().float().requires_grad_(True) for x in values]
    candidate = [x.detach().clone().requires_grad_(True) for x in values]
    upstream = torch.randn(shape, device="cuda", dtype=dtype)
    indices = torch.arange(shape[2], device="cuda")
    q, k, v, bias = reference
    scores = q @ k.transpose(-2, -1) * (shape[-1] ** -0.5)
    scores = scores + bias[:, indices[:, None] % 4, indices[None, :] % 4][None]
    allowed = indices[:, None] >= indices[None, :]
    expected = scores.masked_fill(~allowed, float("-inf")).softmax(-1) @ v
    expected_grads = torch.autograd.grad(expected, reference, upstream.float())

    def causal(batch, head, query, key):
        return query >= key

    learned_bias = candidate[3]

    def score_mod(score, batch, head, query, key):
        return score + learned_bias[head, query % 4, key % 4]

    mask = create_block_mask(causal, B=None, H=None, Q_LEN=32, KV_LEN=32, device="cuda")
    compiled = torch.compile(flex_attention, fullgraph=True)
    actual = compiled(
        *candidate[:3], score_mod=score_mod, block_mask=mask,
        kernel_options={"BACKEND": backend.upper()},
    )
    actual_grads = torch.autograd.grad(actual, candidate, upstream)
    torch.cuda.synchronize()
    rtol, atol = (2e-4, 2e-5) if dtype_name == "float32" else (5e-2, 5e-2)
    comparisons = {}
    for label, left, right in zip(
        ("output", "query_gradient", "key_gradient", "value_gradient", "bias_gradient"),
        (actual, *actual_grads), (expected, *expected_grads),
    ):
        left, right = left.detach().float(), right.detach().float()
        difference = (left - right).abs()
        comparisons[label] = {
            "passed": bool(torch.allclose(left, right, rtol=rtol, atol=atol)),
            "finite": bool(torch.isfinite(left).all()),
            "max_absolute_error": difference.max().item(),
            "reference_max_absolute_value": right.abs().max().item(),
        }
    nonzero_bias_gradient = bool(actual_grads[-1].abs().sum() > 0)
    passed = all(x["passed"] and x["finite"] for x in comparisons.values()) and nonzero_bias_gradient
    return {
        "status": "passed" if passed else "failed", "shape_bhld": shape,
        "bias_shape": (2, 4, 4), "seed": 20261206,
        "tf32_matmul": False, "tf32_cudnn": False,
        "reference": "dense FP32 on identical quantized inputs",
        "rtol": rtol, "atol": atol, "comparisons": comparisons,
        "nonzero_bias_gradient": nonzero_bias_gradient,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("triton", "flash"), default="triton")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "learned_bias_capability_not_nat_parity_or_benchmark",
        "backend_requested": args.backend, "dtype": args.dtype,
        "python": sys.version, "status": "unavailable",
    }
    exit_code = 2
    try:
        import torch
    except ImportError as error:
        result["reason"] = f"PyTorch unavailable: {error}"
    else:
        result.update(torch_version=str(torch.__version__), cuda_build=torch.version.cuda)
        if not torch.cuda.is_available():
            result["reason"] = "CUDA device unavailable"
        elif args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            result["reason"] = "BF16 unsupported on this CUDA device"
        else:
            result["gpu"] = torch.cuda.get_device_name()
            result["compute_capability"] = torch.cuda.get_device_capability()
            try:
                result.update(run_probe(torch, args.backend, args.dtype))
                exit_code = 0 if result["status"] == "passed" else 1
            except Exception as error:
                result.update(status="failed", reason=f"{type(error).__name__}: {error}")
                exit_code = 1
    report = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
