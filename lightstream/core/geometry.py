import collections.abc as container_abcs
from itertools import repeat
from typing import NamedTuple, Union

from dataclasses import dataclass

B_DIM = 0
C_DIM = 1
H_DIM = 2
W_DIM = 3


# inspired by torch/nn/modules/utils.py
def _ntuple(n):
    def parse(x, default=0):
        if isinstance(x, container_abcs.Iterable):
            if len(x) == n:
                return x
            elif len(x) == n - 1:
                return tuple([default, *x])
            else:
                return tuple(repeat(x[0], n))
        return tuple(repeat(x, n))

    return parse


_triple = _ntuple(3)


# Utility named tuples, makes code more readable
class Sides(NamedTuple):
    left: int
    top: int
    right: int
    bottom: int


@dataclass
class Box:
    y: int
    height: int
    x: int
    width: int
    sides: Union[Sides, None]


class IOShape(NamedTuple):
    batch: int
    channels: int
    height: int
    width: int


@dataclass
class Lost:
    top: int
    left: int
    bottom: int
    right: int

    def __str__(self):
        return "Lost(top:%2.1f, left:%2.1f, bottom:%2.1f, right:%2.1f)" % (self.top, self.left, self.bottom, self.right)


def _new_value_indices(data_shape, data_indices, old_value_indices):
    """
    This helper functions assumes we reconstruct feature maps and
    gradients in tiles from top-left to bottom-right. Using current tile
    index and old_value_indices it finds the relative indices of `data`
    which are unique for this tile (not earlier seen in other tiles).
    """
    rel_top, rel_bottom, rel_left, rel_right = 0, 0, 0, 0

    old_values_y = old_value_indices.y
    old_values_x = old_value_indices.x
    old_values_height = old_value_indices.height

    # Check if new row
    if data_indices.x == 0:
        old_values_y = old_values_height
        old_values_height = data_indices.y + data_shape[H_DIM]
        old_values_x = 0

    # Check x-axis:
    # If this gradient is exactly on the border of old_value_indices
    # everything is new.
    if data_indices.x == old_values_x:
        rel_left = 0
        rel_right = data_shape[W_DIM]

    # If data_indices has some overlap with old_value_indices, trim unique
    # indices.
    else:
        assert old_values_x - data_indices.x >= 0, "Misses data in x-axis!"
        rel_left = old_values_x - data_indices.x
        rel_right = data_shape[W_DIM]

    # Check y-axis:
    # Equal to column logic (see above)
    if data_indices.y == old_values_y:
        rel_top = 0
        rel_bottom = data_shape[H_DIM]
    else:
        assert old_values_y - data_indices.y >= 0, "We miss data in y-axis"
        rel_top = old_values_y - data_indices.y
        rel_bottom = data_shape[H_DIM]

    # Update old-value-indices
    old_values_x += rel_right - rel_left

    assert rel_top >= 0, f"We miss data in y-axis before: {data_indices}"
    assert rel_left >= 0, f"We miss data in x-axis before: {data_indices}"

    new_value_indices = Box(rel_top, rel_bottom - rel_top, rel_left, rel_right - rel_left, None)
    old_value_indices = Box(int(old_values_y), int(old_values_height), int(old_values_x), 0, None)

    return new_value_indices, old_value_indices

def tile_grid(image_height, image_width, tile_height, tile_width, step_height, step_width):
    """Return the number of tile rows and columns for an image."""
    import math
    rows = math.ceil(float(max(1, image_height - tile_height)) / step_height) + 1
    cols = math.ceil(float(max(1, image_width - tile_width)) / step_width) + 1
    return (1 if image_height <= tile_height else rows,
            1 if image_width <= tile_width else cols)


def clipped_placement(y, x, source_height, source_width, output_height, output_width):
    """Return source and destination slices for a tile clipped to an output."""
    top, left = max(0, -y), max(0, -x)
    bottom = max(0, y + source_height - output_height)
    right = max(0, x + source_width - output_width)
    destination = (slice(y + top, y + source_height - bottom),
                   slice(x + left, x + source_width - right))
    source = (slice(top, source_height - bottom), slice(left, source_width - right))
    if destination[0].stop <= destination[0].start or destination[1].stop <= destination[1].start:
        return None
    return source, destination


def head_output_window(tile_y, tile_x, stride, tile_shape, sides, output_shape):
    """Locate a head's tile in its output domain, snapping to image edges."""
    y, x = tile_y // int(stride[-2]), tile_x // int(stride[-1])
    if sides.bottom:
        y = max(int(output_shape[-2]) - int(tile_shape[-2]), 0)
    if sides.right:
        x = max(int(output_shape[-1]) - int(tile_shape[-1]), 0)
    return int(y), int(x)


def claim_output_region(dst_box, user_mask, claimed_boxes, output_size, device):
    """Claim previously unowned positions in a half-open output-pixel rectangle.

    ``claimed_boxes`` is updated in traversal order even where the user mask is
    false, so all heads use first-claim ownership independent of tissue masks.
    The returned boolean mask lives on ``device`` and retains mask batch axes.
    """
    import torch

    y0, y1, x0, x1 = map(int, dst_box)
    if output_size is None or not (0 <= y0 <= y1 <= output_size[0] and 0 <= x0 <= x1 <= output_size[1]):
        raise ValueError(f"Reducer region {dst_box} is outside output size {output_size}")
    shape = (y1 - y0, x1 - x0)
    if user_mask is None:
        effective = torch.ones(shape, dtype=torch.bool, device=device)
    else:
        if tuple(user_mask.shape[-2:]) != shape:
            raise ValueError("Reducer mask must match the tile's spatial dimensions")
        effective = user_mask.to(device=device, dtype=torch.bool).clone()
    for top, bottom, left, right in claimed_boxes:
        iy0, iy1, ix0, ix1 = max(y0, top), min(y1, bottom), max(x0, left), min(x1, right)
        if iy0 < iy1 and ix0 < ix1:
            effective[..., iy0-y0:iy1-y0, ix0-x0:ix1-x0] = False
    claimed_boxes.append((y0, y1, x0, x1))
    return effective
