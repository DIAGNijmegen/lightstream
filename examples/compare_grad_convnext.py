from __future__ import annotations
import argparse
import torch
from gradient_comparison import (
    add_common_args,
    setup,
    place_engine,
    run_comparison,
)
import lightstream.models as streaming_models
from lightstream.core.normalization import freeze_normalization_layers


def main():
    parser = argparse.ArgumentParser(
        description="Compare streaming and ordinary convnext gradients."
    )
    add_common_args(parser, 3200, 4800)
    parser.add_argument("--encoder", default="convnext_atto")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Use random weights instead of pretrained weights",
    )
    args = parser.parse_args()
    device, dtype = setup(args)
    image = torch.rand(
        (1, 3, args.input_size, args.input_size), device=device, dtype=dtype
    )
    target = torch.tensor(50.0, device=device, dtype=dtype)
    network = getattr(streaming_models, "streaming_" + args.encoder)(
        tile_size=args.tile_size,
        pretrained=not args.no_pretrained,
        mean=[0, 0, 0],
        std=[1, 1, 1],
        normalize_on_gpu=False,
        saliency=args.input_grad,
        verbose=args.verbose,
        diagnose_saliency_assembly=args.diagnose_saliency_assembly,
    )
    place_engine(network, device, dtype)
    freeze_normalization_layers(network.stream_module)

    def loss(outputs):
        return sum(
            torch.nn.functional.mse_loss(torch.sigmoid(output.mean()), target)
            for output in outputs
        )

    run_comparison(
        network, image, loss, args, kernel_filter=lambda name, p: p.ndim >= 3
    )


if __name__ == "__main__":
    main()
