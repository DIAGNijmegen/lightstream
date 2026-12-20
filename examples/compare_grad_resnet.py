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
from lightstream.models.resnet.factories import streaming_resnet50


def main():
    parser = argparse.ArgumentParser(
        description="Compare streaming and ordinary ResNet-50 gradients."
    )
    add_common_args(parser, 2560, 3200)
    args = parser.parse_args()
    device, dtype = setup(args)
    image = torch.rand(
        (1, 3, args.input_size, args.input_size), device=device, dtype=dtype
    )
    target = torch.tensor(50.0, device=device, dtype=dtype)
    network = streaming_resnet50(
        tile_size=args.tile_size,
        weights=None,
        model_kwargs={"replace_stride_with_dilation": [False, False, False]},
        mean=[0, 0, 0],
        std=[1, 1, 1],
        normalize_on_gpu=False,
        copy_to_gpu=device.type == "cuda",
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
        kernel_filter=lambda name, p: p.ndim == 4 and "conv" in name,
    )


if __name__ == "__main__":
    main()
