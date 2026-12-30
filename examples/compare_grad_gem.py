from __future__ import annotations
import argparse
import copy
import torch
import torch.nn as nn
from lightstream.core.reducers import AttentionGeMReducer
from lightstream import prepare_streaming
from gradient_comparison import (
    add_common_args,
    setup,
    place_engine,
    measure,
    snapshot,
    report_tensor,
    report_gradients,
    finish_comparison,
)


class TinyAttentionGeMNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False)
        self.attn_logits = nn.Conv2d(32, 1, kernel_size=1, bias=False)
        self.value = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.reducer = AttentionGeMReducer(r_init=3.0)
        self.reducer.r = nn.Parameter(self.reducer.r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.trunk(x)
        logits = self.attn_logits(feat)
        value = self.value(feat)
        return self.reducer(value, logits)


def main():
    parser = argparse.ArgumentParser(
        description="Compare attention GeM streaming and independent reference gradients."
    )
    add_common_args(parser, 32, 320, saliency_diagnostics=False)
    args = parser.parse_args()
    device, dtype = setup(args)
    image = torch.rand(
        (1, 3, args.input_size, args.input_size), device=device, dtype=dtype
    )
    mask = torch.ones(
        (1, args.input_size, args.input_size), device=device, dtype=torch.bool
    )
    backbone = TinyAttentionGeMNet()
    normal = copy.deepcopy(backbone).to(device=device, dtype=dtype)
    engine = place_engine(
        prepare_streaming(
            backbone,
            tile_size=args.tile_size,
            mean=[0, 0, 0],
            std=[1, 1, 1],
            normalize_on_gpu=False,
            saliency=args.input_grad,
            verbose=args.verbose,
        ),
        device,
        dtype,
    )
    stream_output, sf = measure(device, lambda: engine(image, mask=mask))
    stream_leaf = stream_output.detach().requires_grad_()
    ref_image = image.detach().clone().requires_grad_(args.input_grad)
    normal_output, nf = measure(device, lambda: normal(ref_image))
    target = torch.ones((1, 1, 1, 1), device=device, dtype=dtype)
    stream_prob, normal_prob = stream_leaf.sigmoid(), normal_output.sigmoid()
    stream_loss = nn.functional.binary_cross_entropy(stream_prob, target)
    normal_loss = nn.functional.binary_cross_entropy(normal_prob, target)
    print(
        f"stream output={stream_output.detach().flatten().tolist()}, probability={stream_prob.detach().flatten().tolist()}, BCE={stream_loss.item():.12g}"
    )
    print(
        f"normal output={normal_output.detach().flatten().tolist()}, probability={normal_prob.detach().flatten().tolist()}, BCE={normal_loss.item():.12g}"
    )
    ok = report_tensor("Output", stream_output, normal_output)
    ok = report_tensor("Probability", stream_prob, normal_prob) and ok
    upstream = torch.autograd.grad(stream_loss, stream_leaf)[0]
    normal_upstream = torch.autograd.grad(
        normal_loss, normal_output, retain_graph=True
    )[0]
    _, sb = measure(device, lambda: engine.backward(image, upstream, mask=mask))
    _, nb = measure(device, lambda: normal_output.backward(normal_upstream))
    ok = report_gradients(
        normal, snapshot(engine.stream_module), snapshot(normal), verbose=args.verbose
    ) and ok
    if args.input_grad:
        saliency = getattr(engine, "saliency_map", None)
        if saliency is None or ref_image.grad is None:
            ok = False
            print("Input gradient: FAIL MISSING")
        else:
            ok = report_tensor(
                "Input gradient",
                saliency.to(device=device, dtype=dtype),
                ref_image.grad,
            ) and ok
    else:
        print("Input gradient: SKIPPED (--no-input-grad)")
    print(
        f"Backbone timings (seconds): streaming forward={sf:.3f}, backward={sb:.3f}; normal forward={nf:.3f}, backward={nb:.3f}"
    )
    finish_comparison(ok)


if __name__ == "__main__":
    main()
