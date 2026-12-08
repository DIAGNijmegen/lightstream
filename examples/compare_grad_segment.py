from __future__ import annotations
import argparse
import torch
from gradient_comparison import (
    add_common_args,
    setup,
    place_engine,
    freeze_batchnorm,
    dummy_mask,
    run_comparison,
)
from lightstream.models.segment import streaming_wss


def main():
    parser = argparse.ArgumentParser(
        description="Compare streaming and ordinary WSS gradients."
    )
    add_common_args(parser, 1920, 5120)
    args = parser.parse_args()
    device, dtype = setup(args)
    image = torch.rand(
        (1, 3, args.input_size, args.input_size), device=device, dtype=dtype
    )
    target = torch.tensor(50.0, device=device, dtype=dtype)
    network = streaming_wss(
        encoder="resnet18",
        tile_size=args.tile_size,
        mean=[0, 0, 0],
        std=[1, 1, 1],
        normalize_on_gpu=False,
        saliency=args.input_grad,
        verbose=args.verbose,
        diagnose_saliency_assembly=args.diagnose_saliency_assembly,
    )
    place_engine(network, device, dtype)
    freeze_batchnorm(network.stream_module)

    def loss(outputs):
        return sum(
            torch.nn.functional.mse_loss(torch.sigmoid(output.mean()), target)
            for output in outputs
        )

    run_comparison(
        network,
        image,
        loss,
        args,
        mask=dummy_mask(args.input_size, device),
        name_filter=lambda name, p: name.startswith(
            (
                "decoder1.",
                "decoder2.",
                "decoder3.",
                "att_1.",
                "att_2.",
                "att_3.",
                "tau",
                "temperature",
                "reducer",
                "red",
            )
        )
        or (name.startswith("backbone.") and name.endswith("weight") and p.ndim == 4)
        or name == "r"
        or name.endswith(".r"),
    )


if __name__ == "__main__":
    main()
