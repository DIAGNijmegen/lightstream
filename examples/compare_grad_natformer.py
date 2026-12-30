"""Compare full and streamed NCHW NAT feature-map gradients.

Examples (choose tile and input sizes appropriate for available memory and geometry)::

    python examples/compare_grad_natformer.py --variant nat_pico --dtype float64 --attention-backend flex --attention-compile eager --tile-size 2560 --input-size 3072
    python examples/compare_grad_natformer.py --variant nat_mini --dtype float32 --attention-backend flex --attention-compile module --tile-size 2560 --input-size 3072

Add --nhwc-reference for the legacy NHWC mapping check; it requires NATTEN.
Use --fresh-tile-statistics to regenerate the tile cache. Measurements are
single-run diagnostics, including compilation and other cold-start overhead.
Pico and nano retain the same depth and receptive field as mini. FP64 can
exhaust GPU memory, especially with dense Flex eager attention; consider the
FP32 module example first. These example sizes are not guaranteed to fit.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from torch import nn

from gradient_comparison import (
    add_common_args, setup, place_engine, begin_measure, end_measure,
    tolerance_difference,
)

VARIANTS = ("nat_pico", "nat_nano", "nat_mini", "nat_tiny", "nat_small", "nat_base")


def _mapped_names(reference: nn.Module) -> dict[str, str]:
    """Map NCHW parameter names to their NHWC counterparts."""
    mapped = {}
    for name, _ in reference.named_parameters():
        if name.startswith("head."):
            continue
        parts = name.split(".")
        if "attn" in parts:
            parts.insert(parts.index("attn") + 1, "attention")
        for index, part in tuple(enumerate(parts)):
            if part in {"norm", "norm1", "norm2"} and index + 1 < len(parts):
                if parts[index + 1] in {"weight", "bias"}:
                    parts.insert(index + 1, "norm")
                break
        if name.endswith(("gamma1", "gamma2")):
            parts.append("weight")
        target = ".".join(parts)
        if target in mapped:
            raise RuntimeError(f"duplicate NCHW counterpart for {name!r}")
        mapped[target] = name
    return mapped


def _linear_shape(tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Adapt pointwise-convolution and NCHW layer-scale shapes to NHWC."""
    if tensor.ndim == 4 and tensor.shape[-2:] == (1, 1) and target.ndim == 2:
        return tensor[:, :, 0, 0]
    if tensor.ndim == 4 and tensor.shape[:1] == (1,) and target.ndim == 1:
        return tensor[0, :, 0, 0]
    return tensor


def _fingerprint(items) -> str:
    """Hash names, shapes, dtypes and tensor bytes one CPU tensor at a time."""
    digest = hashlib.sha256()
    for name, tensor in items:
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}:".encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _parser():
    """Parse options and choose dtype-dependent tolerance defaults."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", "--encoder", choices=VARIANTS, default="nat_mini")
    parser.add_argument("--weights", choices=("auto", "pretrained", "random"), default="auto")
    parser.add_argument("--attention-backend", choices=("auto", "natten", "flex"), default="auto")
    parser.add_argument("--attention-compile", choices=("auto", "eager", "kernel", "module"), default="auto")
    parser.add_argument("--nhwc-reference", action="store_true", help="Also compare the NATTEN NHWC model")
    add_common_args(parser, 2560, 3072, saliency_diagnostics=False)
    parser.add_argument("--tile-cache", type=Path)
    parser.add_argument("--fresh-tile-statistics", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    for name in ("forward", "image-grad", "param-grad", "update"):
        parser.add_argument(f"--{name}-rtol", type=float)
        parser.add_argument(f"--{name}-atol", type=float)
    args = parser.parse_args()
    if args.input_size <= args.tile_size:
        parser.error("--input-size must exceed --tile-size (multi-tile traversal is required)")
    if args.weights == "pretrained" and args.variant in ("nat_pico", "nat_nano"):
        parser.error("pico and nano have no pretrained checkpoints")
    defaults = ((1e-8, 1e-10),) * 3 + ((1e-8, 1e-12),) if args.dtype == "float64" else (
        (2e-4, 2e-5), (5e-4, 5e-5), (1e-3, 1e-5), (1e-3, 1e-7))
    for name, (rtol, atol) in zip(("forward", "image_grad", "param_grad", "update"), defaults):
        for suffix, value in (("rtol", rtol), ("atol", atol)):
            field = f"{name}_{suffix}"
            if getattr(args, field) is None:
                setattr(args, field, value)
    return args


def _models(args, device, dtype):
    """Construct both NCHW models with identical canonical weights."""
    from lightstream.models.nat import nchw as nchw_models
    import lightstream.models as streaming_models

    pretrained = args.weights == "pretrained" or (args.weights == "auto" and args.variant not in ("nat_pico", "nat_nano"))
    options = dict(attention_backend=args.attention_backend, attention_compile=args.attention_compile)
    full = getattr(nchw_models, "nchw_" + args.variant)(pretrained=pretrained, **options)
    stream = getattr(streaming_models, "streaming_" + args.variant)(
        tile_size=args.tile_size, pretrained=False, model_kwargs=options,
        tile_cache_path=args.tile_cache, verbose=args.verbose, saliency=args.input_grad,
        normalize_on_gpu=False, mean=[0, 0, 0], std=[1, 1, 1])
    stream.stream_module.load_state_dict(full.state_dict(), strict=True)
    full_hash = _fingerprint(sorted(full.state_dict().items()))
    stream_hash = _fingerprint(sorted(stream.stream_module.state_dict().items()))
    if full_hash != stream_hash:
        raise RuntimeError("full and streamed NCHW states differ after loading")
    print(f"weights={'pretrained' if pretrained else 'random'} sha256={full_hash} (stream state verified)")
    full.to(device=device, dtype=dtype).eval()
    place_engine(stream, device, dtype).eval()
    reference, mapping = None, None
    if args.nhwc_reference:
        from lightstream.models.nat import nat as nhwc_models
        reference = getattr(nhwc_models, args.variant)(pretrained=False)
        mapping = _mapped_names(reference)
        source, target = dict(full.named_parameters()), dict(reference.named_parameters())
        if set(mapping) != set(source):
            raise RuntimeError(f"NHWC mapping incomplete: {set(mapping) ^ set(source)}")
        with torch.no_grad():
            for nchw_name, nhwc_name in mapping.items():
                target[nhwc_name].copy_(_linear_shape(source[nchw_name], target[nhwc_name]))
        reference.to(device=device, dtype=dtype).eval()
    return full, stream, reference, mapping


def _compare_tensors(label, left, right, rtol, atol):
    """Report one comparison, including missing or mismatched tensors."""
    if (left is None or right is None or left.shape != right.shape
            or left.dtype != right.dtype):
        print(f"{label:35} FAIL MISSING or shape/dtype mismatch")
        return False
    maximum, passed = tolerance_difference(label, left, right, rtol, atol, verbose=False)
    print(
        f"{label:35} {'PASS' if passed else 'FAIL':4} "
        f"max_abs={maximum:.6e} rtol={rtol:g} atol={atol:g}"
    )
    return passed


def _compare_named(label, left, right, mapping, rtol, atol, verbose):
    """Compare every named tensor, report completeness and worst errors."""
    mapping = mapping if mapping is not None else {name: name for name in right}
    complete = set(mapping) == set(right) and set(mapping.values()) == set(left)
    if not mapping:
        print(f"{label}: FAIL no named tensors selected")
    if not complete:
        print(
            f"{label}: FAIL unmapped right={sorted(set(right) - set(mapping))}, "
            f"missing right={sorted(set(mapping) - set(right))}, "
            f"unmapped left={sorted(set(left) - set(mapping.values()))}, "
            f"missing left={sorted(set(mapping.values()) - set(left))}"
        )
    rows, failures = [], 0
    for right_name, left_name in sorted(mapping.items()):
        a, b = left.get(left_name), right.get(right_name)
        if a is None or b is None:
            print(f"    {right_name}: FAIL missing gradient/tensor (left={left_name})")
            failures += 1
            continue
        b = _linear_shape(b, a)
        if a.shape != b.shape or a.dtype != b.dtype:
            print(f"    {right_name}: FAIL shape/dtype mismatch (left={left_name})")
            failures += 1
            continue
        maximum, passed = tolerance_difference(right_name, a, b, rtol, atol, verbose=verbose)
        if not passed:
            print(
                f"    {right_name}: FAIL max_abs={maximum:.6e} "
                f"rtol={rtol:g} atol={atol:g}"
            )
        failures += not passed
        rows.append((maximum, right_name))
    ok = bool(mapping) and complete and failures == 0 and len(rows) == len(mapping)
    maximum = max((x[0] for x in rows), default=float('nan'))
    print(
        f"{label:35} {'PASS' if ok else 'FAIL':4} "
        f"compared={len(rows)}/{len(mapping)} complete={complete} "
        f"failures={failures} max_abs={maximum:.6e} rtol={rtol:g} atol={atol:g}"
    )
    for maximum, name in sorted(rows, reverse=True)[:5]:
        print(f"    {maximum:.6e}  {name}")
    return ok


def _optimizer_deltas(model, lr):
    """Perform an actual SGD step and return its per-parameter deltas."""
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    torch.optim.SGD(model.parameters(), lr=lr).step()
    return {name: p.detach() - before[name] for name, p in model.named_parameters()}


def _attention_modes(full, streamed):
    """Report resolved backend and effective compile modes after execution."""
    from lightstream.core.layers import NeighborhoodAttention2D

    for label, model in (("full", full), ("streamed", streamed)):
        modes = {}
        for module in model.modules():
            if isinstance(module, NeighborhoodAttention2D):
                backend = module.attention_backend
                mode = getattr(module.attention, "effective_compile_mode", "n/a")
                modes[(backend, mode)] = modes.get((backend, mode), 0) + 1
        print(f"  {label}: " + ", ".join(
            f"backend={backend}, effective_compile_mode={mode} ({count} layers)"
            for (backend, mode), count in sorted(modes.items())
        ))


def _rpb_gradients(label, model):
    """Report presence and finiteness of all relative-position-bias gradients."""
    gradients = [(name, p.grad) for name, p in model.named_parameters()
                 if name.endswith("rpb")]
    present = sum(g is not None for _, g in gradients)
    finite = sum(g is not None and bool(torch.isfinite(g).all()) for _, g in gradients)
    ok = bool(gradients) and present == finite == len(gradients)
    if not gradients:
        print(f"  {label} RPB gradients: FAIL no RPB parameters found")
    for name, gradient in gradients:
        if gradient is None:
            print(f"  {label} {name}: FAIL missing RPB gradient")
        elif not bool(torch.isfinite(gradient).all()):
            print(f"  {label} {name}: FAIL nonfinite RPB gradient")
    print(
        f"  {label} RPB gradients: {'PASS' if ok else 'FAIL'} "
        f"(all present and finite): present={present}/{len(gradients)}, "
        f"finite={finite}/{len(gradients)}"
    )
    return ok


def _run(args, device, dtype, full, stream, reference):
    """Run forwards and backward passes with a shared input and upstream gradient."""
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    raw = torch.rand((1, 3, args.input_size, args.input_size), generator=generator, device=device, dtype=dtype)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=dtype)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=dtype)[None, :, None, None]
    normalized = (raw - mean) / std
    print(f"input sha256={_fingerprint([('input', normalized)])}")
    images = [normalized.detach().clone().requires_grad_(args.input_grad) for _ in range(2 + (reference is not None))]
    calls = [("full NCHW", lambda: full(images[0])), ("streamed NCHW", lambda: stream(images[1]))]
    if reference is not None:
        calls.append(("NHWC", lambda: reference.forward_feature_map(images[2]).permute(0, 3, 1, 2)))
    outputs, timings = [], {}
    for name, call in calls:
        start = begin_measure(device)
        outputs.append(call())
        timings[name] = [end_measure(start, device)]
    starts = [(y, x) for y, x, _ in stream.replay_origins]
    step = stream.inspect_image(tuple(images[1].shape)).step
    print(f"Traversal: rows={len({y for y, _ in starts})}, columns={len({x for _, x in starts})}, tiles={len(starts)}, step={step}")
    if args.verbose:
        print(f"  tile starts: {starts}")
    if len(starts) <= 1:
        raise RuntimeError("streaming did not genuinely traverse multiple tiles")
    upstream = torch.randn(outputs[0].shape, generator=generator, device=device, dtype=dtype)
    print(f"upstream sha256={_fingerprint([('upstream', upstream)])}")
    for i, (name, _) in enumerate(calls):
        start = begin_measure(device)
        if i == 1:
            stream.backward(images[i], upstream)
        else:
            outputs[i].backward(upstream)
        timings[name].append(end_measure(start, device))
    print("\nDiagnostic timings / peak total live CUDA allocation (cold, not a benchmark):")
    for name, ((ft, fp), (bt, bp)) in timings.items():
        print(f"  {name}: forward={ft:.3f}s ({fp}), backward={bt:.3f}s ({bp})")
    print("Resolved attention modes:")
    _attention_modes(full, stream.stream_module)
    return images, outputs


def _report(args, full, stream, reference, mapping, images, outputs):
    """Check outputs, input gradients, all named gradients and SGD updates."""
    print("\nComparison                           status / maximum absolute difference")
    pairs = [("full/stream", full, stream.stream_module, None, outputs[0], outputs[1], images[0].grad, getattr(stream, "saliency_map", None))]
    if reference is not None:
        pairs.append(("NHWC/full", reference, full, mapping, outputs[2], outputs[0], images[2].grad, images[0].grad))
        for name, _ in reference.named_parameters():
            if name.startswith("head."):
                print(
                    f"NHWC {name}: SKIPPED "
                    "(classification head excluded from feature-map comparison)"
                )
    ok = _rpb_gradients("full", full)
    ok &= _rpb_gradients("streamed", stream.stream_module)
    if reference is not None:
        ok &= _rpb_gradients("NHWC", reference)
    for label, left, right, names, out_a, out_b, grad_a, grad_b in pairs:
        ok &= _compare_tensors(label + " output", out_a, out_b, args.forward_rtol, args.forward_atol)
        if args.input_grad:
            if grad_b is not None:
                grad_b = grad_b.to(device=grad_a.device, dtype=grad_a.dtype) if grad_a is not None else grad_b
            ok &= _compare_tensors(label + " input gradient", grad_a, grad_b, args.image_grad_rtol, args.image_grad_atol)
        else:
            print(f"{label + ' input gradient':35} SKIPPED (--no-input-grad)")
        left_grad = {n: p.grad for n, p in left.named_parameters() if not (names is not None and n.startswith('head.'))}
        right_grad = {n: p.grad for n, p in right.named_parameters()}
        ok &= _compare_named(label + " parameter gradients", left_grad, right_grad, names, args.param_grad_rtol, args.param_grad_atol, args.verbose)
    deltas = {id(model): _optimizer_deltas(model, args.learning_rate) for model in (full, stream.stream_module, reference) if model is not None}
    for label, left, right, names, *_ in pairs:
        left_delta = deltas[id(left)]
        if names is not None:
            left_delta = {n: v for n, v in left_delta.items() if not n.startswith('head.')}
        ok &= _compare_named(label + " SGD updates", left_delta, deltas[id(right)], names, args.update_rtol, args.update_atol, args.verbose)
    if not ok:
        raise SystemExit(1)
    print("\nAll configured comparisons passed." if args.input_grad else "\nConfigured comparisons passed; input gradients were skipped.")


def main():
    args = _parser()
    device, dtype = setup(args, require_attention=True)
    if args.fresh_tile_statistics:
        if args.tile_cache is None:
            args.tile_cache = Path.cwd() / f"{args.variant}_tile_cache_1_3_{args.tile_size}_{args.tile_size}"
        if args.tile_cache.exists():
            args.tile_cache.unlink()
            print(f"Removed tile cache for fresh statistics: {args.tile_cache}")
    print(f"variant={args.variant}, attention_backend={args.attention_backend}, attention_compile={args.attention_compile}")
    full, stream, reference, mapping = _models(args, device, dtype)
    images, outputs = _run(args, device, dtype, full, stream, reference)
    _report(args, full, stream, reference, mapping, images, outputs)


if __name__ == "__main__":
    main()
