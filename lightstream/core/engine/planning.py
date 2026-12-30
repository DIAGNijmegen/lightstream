"""Bind analytical head dimensions, image lattice and tile origins for replay."""
from dataclasses import dataclass
import logging
import math
from typing import Mapping

import torch

from lightstream.core.geometry import Lost, tile_grid, Sides, H_DIM, W_DIM, clipped_placement, head_output_window


logger = logging.getLogger(__name__)


@dataclass
class ModelTileGeometry:
    """Group bound spatial grids and the public output structure.

    Attributes
    ----------
    tile_output_shapes, tile_output_lost_all : list
        Shape and invalid border widths for each flattened output head.
    output_stride_per_output : list of torch.Tensor
        Input-relative stride vectors for the corresponding output heads.
    required_input_alignment : tuple of int
        Required vertical and horizontal tile-origin alignment in input pixels.
    output_spec : tuple
        Structure used to reconstruct the model's public outputs.
    """
    tile_output_shape: torch.Size | None = None
    tile_output_shapes: list[torch.Size] | None = None
    tile_output_lost_all: list[Lost] | None = None
    output_stride_per_output: list[torch.Tensor] | None = None
    output_metadata: tuple[Mapping[str, object], ...] = ()
    required_input_alignment: tuple[int, int] = (1, 1)
    requires_aligned_input: bool = False
    output_spec: tuple | None = None
    base_output_stride: torch.Tensor | None = None
    output_stride: torch.Tensor | None = None
    tile_output_lost: Lost | None = None
    tile_gradient_lost: Lost | None = None


def compute_valid_output_sizes(geometry):
    """Remove the planned border losses from each head's output tile extent.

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
    """Bind the tile traversal to a live image without changing head order.

    Parameters
    ----------
    image : object
        Input with an NCHW shape.
    tile_shape : tuple of int
        Prepared NCHW tile dimensions.
    output_sizes : tuple of lists of int
        Full-image heights and widths in each output head's own grid.
    input_step, alignment : tuple of int
        Nominal step and origin period, each in vertical and horizontal input pixels.

    Returns
    -------
    ImageTilePlan, list of int, list of int
        Traversal, output heights and output widths in their original order.
    """
    tile_height = tile_shape[H_DIM]
    tile_width = tile_shape[W_DIM]

    output_heights, output_widths = output_sizes
    valid_input_height, valid_input_width = input_step
    n_rows, n_cols = tile_grid(
        image_height=image.shape[H_DIM],
        image_width=image.shape[W_DIM],
        tile_height=tile_height,
        tile_width=tile_width,
        step_height=valid_input_height,
        step_width=valid_input_width,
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
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("forward tile starts: %s", _tile_start_list(tile_iter))

def _log_backward_tile_starts(tile_iter):
    """Log the input tile origins selected for backward replay.

    Parameters
    ----------
    tile_iter : iterable
        Planned replay entries (input_y, input_x, sides).
    """
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("backward tile starts: %s", _tile_start_list(tile_iter))


@dataclass(frozen=True)
class ImageInspection:
    """Read-only image geometry without image tensors or retained tile outputs.

    ``output_sizes`` and windows are in flattened internal head order, including
    reducer inputs. Windows are half-open valid output rectangles before
    overlap ownership and user masks are applied.
    """

    plan: ImageTilePlan
    output_sizes: tuple
    strides: tuple
    losses: tuple
    tile_output_sizes: tuple

    @property
    def step(self):
        """Return the nominal height and width step in input pixels."""
        return self.plan.valid_input_height, self.plan.valid_input_width

    def windows(self, y, x, sides):
        """Return valid half-open (top, left, bottom, right) head windows.

        The input origin and sides must come from this plan or its recorded
        replay traversal. The final tile may be smaller than the prepared tile.
        Windows can overlap; execution assigns each output position once.
        """
        height = min(self.plan.tile_height, self.plan.image_height - y)
        width = min(self.plan.tile_width, self.plan.image_width - x)
        shapes = dict(self.tile_output_sizes)[(height, width)]
        result = []
        for (out_h, out_w), (tile_h, tile_w), stride, loss in zip(
                self.output_sizes, shapes, self.strides, self.losses):
            top = y // stride[0] + (0 if sides.top else loss[0])
            left = x // stride[1] + (0 if sides.left else loss[1])
            bottom = min(out_h, y // stride[0] + tile_h - (0 if sides.bottom else loss[2]))
            right = min(out_w, x // stride[1] + tile_w - (0 if sides.right else loss[3]))
            result.append((top, left, bottom, right))
        return tuple(result)
