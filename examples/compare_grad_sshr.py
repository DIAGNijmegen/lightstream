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
from lightstream.models.sshr import streaming_sshr


def _assert_input_gradient_parity(
    stream_input_grad: torch.Tensor,
    reference_input_grad: torch.Tensor,
    write_coverage_map: torch.Tensor,
    nonzero_coverage_map: torch.Tensor,
    *,
    rtol: float,
    atol: float,
) -> bool:
    """Diagnose saliency coverage and values without failing normal example runs."""
    if stream_input_grad.shape != reference_input_grad.shape:
        raise AssertionError(
            "Streaming and reference input-gradient shapes differ: "
            f"{tuple(stream_input_grad.shape)} vs {tuple(reference_input_grad.shape)}"
        )
    if write_coverage_map.shape != reference_input_grad.shape:
        raise AssertionError(
            "Saliency coverage and reference input-gradient shapes differ: "
            f"{tuple(write_coverage_map.shape)} vs {tuple(reference_input_grad.shape)}"
        )
    if nonzero_coverage_map.shape != reference_input_grad.shape:
        raise AssertionError(
            "Saliency nonzero coverage and reference input-gradient shapes differ: "
            f"{tuple(nonzero_coverage_map.shape)} vs {tuple(reference_input_grad.shape)}"
        )

    reference_support = reference_input_grad.ne(0)
    missing_nonzero_support = reference_support & ~nonzero_coverage_map
    print(
        "Input gradient spatial coverage: "
        f"reference-supported={reference_support.count_nonzero().item()}, "
        f"stream-written={write_coverage_map.count_nonzero().item()}, "
        f"stream-nonzero-written={nonzero_coverage_map.count_nonzero().item()}, "
        f"reference-supported without nonzero stream write="
        f"{missing_nonzero_support.count_nonzero().item()}"
    )
    coverage_matches = not missing_nonzero_support.any().item()
    try:
        assert coverage_matches, (
            "Streaming saliency replay did not make a nonzero write at every "
            "reference-supported input coordinate; "
            f"missing indices={missing_nonzero_support.nonzero().tolist()[:20]}"
        )
        print("Input gradient nonzero streamed-write coverage: PASS")
    except AssertionError as error:
        print(f"Input gradient nonzero streamed-write coverage: DIAGNOSTIC FAILURE: {error}")

    values_match = True
    try:
        torch.testing.assert_close(
            stream_input_grad[reference_support],
            reference_input_grad[reference_support],
            rtol=rtol,
            atol=atol,
            msg="streamed saliency values differ over reference-supported coordinates",
        )
        print("Input gradient values over reference support: PASS")
    except AssertionError as error:
        values_match = False
        outside_reference_support = stream_input_grad.ne(0) & ~reference_support
        print(
            f"Input gradient values over reference support: DIAGNOSTIC FAILURE: {error}\n"
            "Streamed nonzero values outside reference support: "
            f"count={outside_reference_support.count_nonzero().item()}, "
            f"indices={outside_reference_support.nonzero().tolist()[:20]}"
        )
    return coverage_matches and values_match


def main():
    parser = argparse.ArgumentParser(description="Compare streaming and ordinary SSHR gradients.")
    add_common_args(parser, 3072, 4608)
    args = parser.parse_args()
    device, dtype = setup(args)
    image = torch.rand((1, 3, args.input_size, args.input_size), device=device, dtype=dtype)
    target = torch.tensor(50.0, device=device, dtype=dtype)
    network = streaming_sshr(
        encoder="resnet18",
        tile_size=args.tile_size,
        weights=None,
        reducer_accumulator_dtype=torch.float64,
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
        return sum(torch.nn.functional.mse_loss(torch.sigmoid(output.mean()), target) for output in outputs)

    run_comparison(
        network, image, loss, args, mask=dummy_mask(args.input_size, device),
        coverage=_assert_input_gradient_parity,
        expected_disconnected=lambda name: name.startswith("encoder.m.fc.")
    )


if __name__ == "__main__":
    main()
