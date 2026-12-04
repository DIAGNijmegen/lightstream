"""Image-space tile traversal, independent of engine state."""
from dataclasses import dataclass
import math
from lightstream.core.geometry import Sides, clipped_placement, head_output_window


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
