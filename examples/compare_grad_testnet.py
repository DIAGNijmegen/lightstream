from __future__ import annotations
import argparse
import torch
from gradient_comparison import (
    add_common_args,
    setup,
    place_engine,
    freeze_batchnorm,
    run_comparison,
)
from lightstream.models.testnet import streaming_testnet


def main():
    parser = argparse.ArgumentParser(
        description="Compare streaming and ordinary TestNet gradients."
    )
    add_common_args(parser, 960, 3520, rtol=1e-7, atol=1e-9)
    args = parser.parse_args()
    device, dtype = setup(args)
    image = torch.rand(
        (1, 3, args.input_size, args.input_size), device=device, dtype=dtype
    )
    target = torch.tensor(50.0, device=device, dtype=dtype)
    network = streaming_testnet(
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

    run_comparison(network, image, loss, args,
                   expected_disconnected=lambda name: ".att_net." in name)


if __name__ == "__main__":
    main()
