"""Stitch one recorded traversal and finalize its terminal reducers."""

import torch

from lightstream.core.geometry import B_DIM, C_DIM
from lightstream.core.outputs import _count_tensors_in_spec, _unflatten_output_structure

from . import planning


def assemble_outputs(assembly, state, evaluate_tile, *, debug_replay):
    """Allocate once per head and finalize reducers before ending the pass."""
    plan = state.plan
    outputs, allocate_non_reducer_outputs = assembly._prepare_forward_outputs(
        image=state.image,
        output_heights=state.output_heights,
        output_widths=state.output_widths,
        result_device=state.result_device,
    )
    last_sides = None
    with torch.no_grad():
        for index, (input_y, input_x, sides) in enumerate(plan):
            last_sides = sides
            state.tiles.append((input_y, input_x, sides))
            planning._log_and_validate_tile_start(input_y, input_x, sides, plan.alignment)
            context = state.tile_context(index, input_y, input_x, sides)
            with state.bindings.tile(context):
                try:
                    tile_outputs = evaluate_tile(context)
                    assembly._resolve_reducer_head_map(tile_outputs)
                finally:
                    clear_tile_references(assembly.reducers)
                allocate_non_reducer_outputs()

                if index == 0:
                    for head_idx, reducer in state.reducer_head_map.items():
                        reducer.start_stream(
                            output_height=state.output_heights[head_idx],
                            output_width=state.output_widths[head_idx],
                            batch_size=state.image.shape[B_DIM],
                            channels=assembly.geometry.tile_output_shapes[head_idx][C_DIM],
                            device=assembly.device,
                            dtype=assembly.dtype,
                            debug_replay=debug_replay,
                        )

                assembly._stitch_forward_outputs(
                    outputs,
                    tile_outputs,
                    input_y,
                    input_x,
                    sides,
                    user_mask=state.active_reducer_mask,
                )
                del tile_outputs

    if not last_sides or not last_sides.bottom or not last_sides.right:
        raise RuntimeError("The forward traversal did not reach the bottom-right image edge")
    planning._log_forward_tile_starts(state.tiles)
    assembly._validate_reducer_head_map_resolved()

    for idx, reducer in state.reducer_head_map.items():
        outputs[idx] = reducer.finish_stream().to(state.result_device)

    public_indices = assembly._public_output_indices()
    assembly._validate_public_output_indices(public_indices)
    expected_flat_outputs = _count_tensors_in_spec(assembly.geometry.output_spec)
    if len(public_indices) != expected_flat_outputs:
        raise RuntimeError(
            f"Public output index count mismatch: expected={expected_flat_outputs}, "
            f"actual={len(public_indices)}; {assembly._public_output_debug_context(public_indices)}"
        )
    assembly._validate_public_forward_outputs(outputs, public_indices)
    materialized_outputs = [outputs[idx] for idx in public_indices]

    output, final_idx = _unflatten_output_structure(materialized_outputs, assembly.geometry.output_spec)
    if final_idx != len(materialized_outputs):
        raise RuntimeError("Output reconstruction did not consume all public heads")
    return output

def clear_tile_references(reducers):
    """Drop adapter identity-discovery references once the slots are known."""
    for reducer in reducers:
        reducer._last_inputs = None
        reducer._last_output = None


def release_reducer(reducer, payload):
    """Free one adapter's image data even if it never produced a public head."""
    try:
        reducer.bind_run_state(payload)
        reducer.release_slide_state()
    finally:
        clear_tile_references((reducer,))


def bind_reducers(state, reducers):
    """Keep replay statistics separate from lifecycle coordinates."""
    for reducer in reducers:
        payload = reducer.new_run_state()
        state.reducer_states[reducer] = payload
        state.cleanup.callback(release_reducer, reducer, payload)
        reducer.bind_run_state(payload)
