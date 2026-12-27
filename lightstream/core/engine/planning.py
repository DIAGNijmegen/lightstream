"""Live tile sizing using supplied geometry, independent of measurement hooks.

The compatibility callers still supply measured data; later analytical sizing
can provide the same inputs without running the measurement hooks.

Forward uses output sizes, input step, grid and aligned origins. Normal
backward replay uses recorded forward origins. When those are unavailable,
multi-head backward recomputes planning; single-head backward uses its own
gradient-grid sizing and internal alignment. Configuration and cache
restoration also request internal alignment. Edge origins and flags remain in
ImageTilePlan, while the shared tile_grid supplies grid counts.
"""
from dataclasses import dataclass
import logging
import math

import torch

from lightstream.core.geometry import tile_grid, Sides, H_DIM, W_DIM, clipped_placement, head_output_window
from lightstream.core.layers.conv import StreamingConv2d
from lightstream.core.layers.upsample import StreamingUpsample2d
from lightstream.core.geometry import _ntuple

_triple = _ntuple(3)
logger = logging.getLogger(__name__)


def compute_internal_safe_input_step(tile_shape, geometry, modules):
    """Bound the input tile step using forward and backward support losses.

    Parameters
    ----------
    tile_shape : sequence of int
        NCHW input tile shape in input pixels.
    geometry : object
        Supplied geometry, including module statistics and gradient losses.
    modules : iterable
        Installed layers whose saved losses constrain the step.

    Returns
    -------
    tuple of int
        Maximum height and width steps in input pixels, each at least one.

    Notes
    -----
    Convolution and upsample losses live in their own grids. Upsampling
    forward loss is in its output grid and bilinear backward input loss is in
    its input grid. Both are converted to full input pixels before comparison
    with the global backward-safe span.
    """
    candidates_h = []
    candidates_w = []

    for mod in modules:
        if isinstance(mod, StreamingConv2d):
            if not hasattr(mod, "grad_lost") or mod.grad_lost is None:
                continue
            stride = torch.tensor(_triple(mod.stride))
            output_stride = mod.output_stride * stride
            step_h = tile_shape[H_DIM] - int(mod.grad_lost.top + mod.grad_lost.bottom) * int(output_stride[1])
            step_w = tile_shape[W_DIM] - int(mod.grad_lost.left + mod.grad_lost.right) * int(output_stride[2])
            if step_h > 0 and step_w > 0:
                candidates_h.append(step_h)
                candidates_w.append(step_w)
        elif isinstance(mod, StreamingUpsample2d):
            stats = geometry.module_stats.get(mod, {})
            forward_lost = stats.get("lost")
            backward_input_lost = stats.get(
                "upsample_backward_input_lost",
                getattr(mod, "upsample_backward_input_lost", None),
            )
            pre_upsample_output_stride = torch.as_tensor(
                getattr(mod, "pre_upsample_output_stride", torch.tensor([1, 1, 1])),
                dtype=torch.long,
            )
            post_upsample_output_stride = torch.as_tensor(
                getattr(
                    mod,
                    "post_upsample_output_stride",
                    getattr(mod, "output_stride", torch.tensor([1, 1, 1])),
                ),
                dtype=torch.long,
            )

            upsample_candidates_h = []
            upsample_candidates_w = []
            if forward_lost is not None:
                step_h = tile_shape[H_DIM] - int(forward_lost.top + forward_lost.bottom) * int(
                    post_upsample_output_stride[1]
                )
                step_w = tile_shape[W_DIM] - int(forward_lost.left + forward_lost.right) * int(
                    post_upsample_output_stride[2]
                )
                if step_h > 0 and step_w > 0:
                    candidates_h.append(step_h)
                    candidates_w.append(step_w)
                    upsample_candidates_h.append(step_h)
                    upsample_candidates_w.append(step_w)
            if backward_input_lost is not None:
                step_h = tile_shape[H_DIM] - int(backward_input_lost.top + backward_input_lost.bottom) * int(
                    pre_upsample_output_stride[1]
                )
                step_w = tile_shape[W_DIM] - int(backward_input_lost.left + backward_input_lost.right) * int(
                    pre_upsample_output_stride[2]
                )
                if step_h > 0 and step_w > 0:
                    candidates_h.append(step_h)
                    candidates_w.append(step_w)
                    upsample_candidates_h.append(step_h)
                    upsample_candidates_w.append(step_w)
            if upsample_candidates_h and upsample_candidates_w:
                logger.debug(
                    "Upsample safe tile step: %s",
                    {
                        "module": mod,
                        "forward_lost": forward_lost,
                        "backward_input_lost": backward_input_lost,
                        "pre_upsample_output_stride": pre_upsample_output_stride,
                        "post_upsample_output_stride": post_upsample_output_stride,
                        "safe_tile_step": (
                            min(upsample_candidates_h),
                            min(upsample_candidates_w),
                        ),
                    },
                )

    # Fallback to global backward-safe span if per-layer stats are unavailable
    grad_safe_h = tile_shape[H_DIM] - geometry.tile_gradient_lost.top - geometry.tile_gradient_lost.bottom
    grad_safe_w = tile_shape[W_DIM] - geometry.tile_gradient_lost.left - geometry.tile_gradient_lost.right
    candidates_h.append(int(grad_safe_h))
    candidates_w.append(int(grad_safe_w))

    return max(1, min(candidates_h)), max(1, min(candidates_w))


def module_alignment_stats(geometry, module):
    """Get the upstream and local spatial strides for one internal layer.

    Parameters
    ----------
    geometry : object
        Supplied per-module statistics.
    module : torch.nn.Module
        Layer whose geometry or stride attributes are used for alignment.

    Returns
    -------
    torch.Tensor, torch.Tensor
        Upstream stride and module stride, both integer (1, height, width)
        vectors.
    """
    stats = geometry.module_stats.get(module, {})

    stride = stats.get("stride")
    if stride is None:
        stride = getattr(module, "stride", 1)
        if stride is None:
            stride = getattr(module, "kernel_size", 1)
    stride = torch.as_tensor(_triple(stride), dtype=torch.long)

    output_stride = stats.get("output_stride")
    if output_stride is None:
        output_stride = getattr(module, "output_stride", torch.tensor([1, 1, 1]))
    output_stride = torch.as_tensor(_triple(output_stride), dtype=torch.long)

    return output_stride, stride


def compute_internal_alignment(modules, alignment_stats):
    """Compute the common input lattice for internal downsampling layers.

    Parameters
    ----------
    modules : iterable
        Installed layers whose effective strides constrain the lattice.
    alignment_stats : callable
        Return upstream and local strides for a layer.

    Returns
    -------
    tuple of int
        Least common multiples of effective height and width strides for
        downsampling convolutions and pools.

    Notes
    -----
    A head can be upsampled to stride one while earlier layers still require
    their sampling phase to be preserved across adjacent input tiles.
    """

    align_h = 1
    align_w = 1
    alignment_modules = (
        StreamingConv2d,
        torch.nn.Conv2d,
        torch.nn.MaxPool2d,
        torch.nn.AvgPool2d,
    )
    for module in modules:
        if not isinstance(module, alignment_modules):
            continue

        output_stride, stride = alignment_stats(module)
        if int(stride[1]) <= 1 and int(stride[2]) <= 1:
            continue

        effective_h = int(output_stride[1]) * int(stride[1])
        effective_w = int(output_stride[2]) * int(stride[2])
        align_h = math.lcm(align_h, max(1, effective_h))
        align_w = math.lcm(align_w, max(1, effective_w))

    return align_h, align_w


def compute_multi_output_input_step(
    geometry, valid_output_heights, valid_output_widths, safe_step,
    internal_alignment, include_grad_safe=True,
):
    """Choose an input step compatible with all measured output heads.

    Parameters
    ----------
    geometry : object
        Supplied output shapes and strides.
    safe_step, internal_alignment : callable
        Supply the backward-safe span and internal input lattice.
    valid_output_heights, valid_output_widths : sequence of int
        Per-head valid tile extents, in each head's output pixels.
    include_grad_safe : bool, optional
        Include the backward-safe input span alongside output coverage limits.

    Returns
    -------
    tuple of int
        Height and width steps in full input pixels, rounded to the joint
        output and internal stride lattice and bounded below by one lattice unit.
    """
    step_candidates_h = [
        valid_output_heights[idx] * int(geometry.output_stride_per_output[idx][1])
        for idx in range(len(geometry.tile_output_shapes))
    ]
    step_candidates_w = [
        valid_output_widths[idx] * int(geometry.output_stride_per_output[idx][2])
        for idx in range(len(geometry.tile_output_shapes))
    ]

    # Extra safety from backward statistics (input gradient valid region)
    if include_grad_safe:
        grad_safe_h, grad_safe_w = safe_step()
        step_candidates_h.append(int(grad_safe_h))
        step_candidates_w.append(int(grad_safe_w))

    align_h = 1
    align_w = 1
    for stride in geometry.output_stride_per_output:
        align_h = math.lcm(align_h, int(stride[1]))
        align_w = math.lcm(align_w, int(stride[2]))

    internal_align_h, internal_align_w = internal_alignment()
    align_h = math.lcm(align_h, internal_align_h)
    align_w = math.lcm(align_w, internal_align_w)

    valid_input_height = max(align_h, (min(step_candidates_h) // align_h) * align_h)
    valid_input_width = max(align_w, (min(step_candidates_w) // align_w) * align_w)
    return valid_input_height, valid_input_width


def compute_valid_output_sizes(geometry):
    """Remove the measured border losses from each head's output tile extent.

    Parameters
    ----------
    geometry : object
        Supplied output shapes and border losses.

    Returns
    -------
    list of int, list of int
        Valid heights and widths in flattened statistics-output order, each
        expressed in its head's own grid.
    """
    valid_output_heights = [
        geometry.tile_output_shapes[idx][H_DIM] - geometry.tile_output_lost_all[idx].top - geometry.tile_output_lost_all[idx].bottom
        for idx in range(len(geometry.tile_output_shapes))
    ]
    valid_output_widths = [
        geometry.tile_output_shapes[idx][W_DIM] - geometry.tile_output_lost_all[idx].left - geometry.tile_output_lost_all[idx].right
        for idx in range(len(geometry.tile_output_shapes))
    ]
    return valid_output_heights, valid_output_widths


def compute_full_output_sizes(geometry, input_tile_shape, image):
    """Infer the full spatial size of every measured output head.

    Parameters
    ----------
    geometry : object
        Supplied output shapes, strides and size transforms.
    input_tile_shape : sequence of int
        NCHW input tile shape in input pixels.
    image : object
        Object with an NCHW shape supplying the full height and width.

    Returns
    -------
    list of int, list of int
        Full heights and widths in flattened statistics-output order.

    Notes
    -----
    Replays the captured padding, kernel, dilation, and stride sequence to
    retain each layer's phase. When size transforms are unavailable, uses
    the measured tile extent and the input-size delta at total output stride.
    """
    transforms_per_output = geometry.output_size_transforms_per_output
    output_heights = []
    output_widths = []
    for idx, tile_shape in enumerate(geometry.tile_output_shapes):
        transforms = (
            transforms_per_output[idx]
            if transforms_per_output is not None and idx < len(transforms_per_output)
            else None
        )
        if transforms is None:
            output_heights.append(
                (image.shape[H_DIM] - input_tile_shape[H_DIM])
                // int(geometry.output_stride_per_output[idx][1])
                + tile_shape[H_DIM]
            )
            output_widths.append(
                (image.shape[W_DIM] - input_tile_shape[W_DIM])
                // int(geometry.output_stride_per_output[idx][2])
                + tile_shape[W_DIM]
            )
            continue

        height, width = int(image.shape[H_DIM]), int(image.shape[W_DIM])
        for transform in transforms:
            if "scale_factor" in transform:
                scale_h, scale_w = transform["scale_factor"]
                height *= scale_h
                width *= scale_w
                continue
            kernel_h, kernel_w = transform["kernel_size"]
            dilation_h, dilation_w = transform["dilation"]
            padding_h, padding_w = transform["padding"]
            stride_h, stride_w = transform["stride"]
            height = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
            width = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
        output_heights.append(height)
        output_widths.append(width)
    return output_heights, output_widths


def compute_valid_input_step(
    geometry, valid_output_heights, valid_output_widths, multi_step,
    safe_step, internal_alignment,
):
    """Choose a step between adjacent input tiles from measured support.

    Parameters
    ----------
    geometry : object
        Supplied output shapes and strides.
    multi_step, safe_step, internal_alignment : callable
        Supply multi-head step, backward-safe span and input lattice.
    valid_output_heights, valid_output_widths : sequence of int
        Valid output-tile extents for each measured head, in head pixels.

    Returns
    -------
    tuple of int
        Height and width steps in input pixels, respecting backward support
        and the internal sampling lattice.
    """
    if len(geometry.tile_output_shapes) > 1:
        return multi_step(
            valid_output_heights,
            valid_output_widths,
            include_grad_safe=True,
        )

    valid_input_height = max(
        1,
        valid_output_heights[0] * int(geometry.output_stride_per_output[0][1]),
    )
    valid_input_width = max(
        1,
        valid_output_widths[0] * int(geometry.output_stride_per_output[0][2]),
    )
    grad_safe_h, grad_safe_w = safe_step()
    valid_input_height = min(valid_input_height, int(grad_safe_h))
    valid_input_width = min(valid_input_width, int(grad_safe_w))

    internal_align_h, internal_align_w = internal_alignment()
    align_h = math.lcm(int(geometry.output_stride_per_output[0][1]), internal_align_h)
    align_w = math.lcm(int(geometry.output_stride_per_output[0][2]), internal_align_w)
    valid_input_height = max(align_h, (valid_input_height // align_h) * align_h)
    valid_input_width = max(align_w, (valid_input_width // align_w) * align_w)
    return valid_input_height, valid_input_width


@dataclass(frozen=True)
class ImageTilePlan:
    """Describe a grid of input-image tile origins.

    Attributes
    ----------
    image_height, image_width : int
        Full image dimensions in pixels.
    tile_height, tile_width : int
        Input tile dimensions in pixels.
    valid_input_height, valid_input_width : int
        Nominal vertical and horizontal steps between tiles.
    n_rows, n_cols : int
        Number of rows and columns in the traversal.
    alignment : tuple of int
        Required vertical and horizontal origin alignment in input pixels.
    """
    image_height: int
    image_width: int
    tile_height: int
    tile_width: int
    valid_input_height: int
    valid_input_width: int
    n_rows: int
    n_cols: int
    alignment: tuple[int, int]

    @staticmethod
    def clipped_placement(y: int, x: int, source_height: int, source_width: int,
                          output_height: int, output_width: int):
        """Return source and destination crop slices for a dense head."""
        return clipped_placement(y, x, source_height, source_width, output_height, output_width)

    @staticmethod
    def head_output_window(tile_y: int, tile_x: int, stride, tile_shape, sides: Sides, output_shape):
        """Locate a head's tile in its global output domain."""
        return head_output_window(tile_y, tile_x, stride, tile_shape, sides, output_shape)

    def __iter__(self):
        """Yield the planned input tile locations and boundary flags.

        Yields
        ------
        y, x : int
            Tile origin in full input-image pixels.
        sides : Sides
            Flags for tile edges touching the image boundary.
        """
        align_h, align_w = self.alignment
        for row in range(self.n_rows):
            for col in range(self.n_cols):
                y, x = row * self.valid_input_height, col * self.valid_input_width
                sides = Sides(col == 0, row == 0, x + self.tile_width >= self.image_width,
                              y + self.tile_height >= self.image_height)
                if sides.bottom:
                    edge = max(self.image_height - self.tile_height, 0)
                    y = min(math.ceil(edge / align_h) * align_h, max(self.image_height - 1, 0))
                if sides.right:
                    edge = max(self.image_width - self.tile_width, 0)
                    x = min(math.ceil(edge / align_w) * align_w, max(self.image_width - 1, 0))
                yield int(0 if sides.top else y), int(0 if sides.left else x), sides


def bind_image(image, tile_shape, output_sizes, input_step, alignment):
    """Compute the bound head sizes and aligned traversal in input pixels."""
    tile_height = tile_shape[H_DIM]
    tile_width = tile_shape[W_DIM]

    output_heights, output_widths = output_sizes
    valid_input_height, valid_input_width = input_step
    n_rows, n_cols = tile_grid(
        image_height=image.shape[H_DIM],
        image_width=image.shape[W_DIM],
        tile_height=tile_height,
        tile_width=tile_width,
        valid_input_height=valid_input_height,
        valid_input_width=valid_input_width,
    )
    internal_alignment = alignment
    plan = ImageTilePlan(
        image_height=int(image.shape[H_DIM]), image_width=int(image.shape[W_DIM]),
        tile_height=tile_height, tile_width=tile_width,
        valid_input_height=valid_input_height, valid_input_width=valid_input_width,
        n_rows=n_rows, n_cols=n_cols, alignment=internal_alignment,
    )
    return plan, output_heights, output_widths


def _log_and_validate_tile_start(input_y, input_x, sides, internal_alignment):
    """Log one tile origin and check its interior sampling phase.

    Parameters
    ----------
    input_y, input_x : int
        Tile origin in full input pixels.
    sides : Sides
        Image boundaries touched by the tile; bottom/right starts may snap.
    internal_alignment : tuple of int
        Height and width lattice multiples.

    Raises
    ------
    AssertionError
        If a start on a non-snapped axis lies off the required lattice.
    """
    align_h, align_w = internal_alignment
    logger.debug(
        "Forward tile start: y=%s, x=%s, sides=%s, internal_alignment=(%s, %s)",
        input_y,
        input_x,
        sides,
        align_h,
        align_w,
    )
    if not sides.bottom:
        assert input_y % align_h == 0, (
            f"Non-bottom-edge tile y-start {input_y} is not a multiple of " f"internal alignment {align_h}"
        )
    if not sides.right:
        assert input_x % align_w == 0, (
            f"Non-right-edge tile x-start {input_x} is not a multiple of " f"internal alignment {align_w}"
        )

def _tile_start_list(tile_iter):
    """Materialize the ordered origins for tile traversal diagnostics.

    Parameters
    ----------
    tile_iter : iterable
        Entries of the form (input_y, input_x, sides).

    Returns
    -------
    list of tuple of int
        Ordered (y, x) starts in full input pixels.
    """
    return [(int(input_y), int(input_x)) for input_y, input_x, _ in tile_iter]

def _log_forward_tile_starts(tile_iter):
    """Log the forward run's recorded input tile origins.

    Notes
    -----
    Reads the active run's tile list and emits a DEBUG message.
    """
    logger.debug("forward tile starts: %s", _tile_start_list(tile_iter))

def _log_backward_tile_starts(tile_iter):
    """Log the input tile origins selected for backward replay.

    Parameters
    ----------
    tile_iter : iterable
        Planned replay entries (input_y, input_x, sides).
    """
    logger.debug("backward tile starts: %s", _tile_start_list(tile_iter))
