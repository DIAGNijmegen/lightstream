"""Pure helpers for structured outputs and reducer mask slicing."""
import torch

# Compatibility aliases for callers of the former engine helper module.
from lightstream.core.outputs import (
    _count_tensors_in_spec,
    _flatten_output_structure,
    _unflatten_output_structure,
)


def _normalize_reducer_mask(mask: torch.Tensor | None, image: torch.Tensor) -> torch.Tensor | None:
    """Normalize a reducer mask while retaining each sample's domain.

    Parameters
    ----------
    mask : torch.Tensor or None
        Shared H,W mask, per-sample N,H,W mask, or N,C,H,W mask.
    image : torch.Tensor
        NCHW image providing the expected batch size.

    Returns
    -------
    torch.Tensor or None
        Boolean H,W mask or N,1,H,W mask; None remains None.

    Raises
    ------
    ValueError
        If the rank is unsupported or the batch dimension differs from image.
    """
    if mask is None:
        return None
    if mask.ndim == 2:
        return mask.to(dtype=torch.bool)
    if mask.ndim == 3:
        if mask.shape[0] != image.shape[0]:
            raise ValueError(
                f"3D mask shape {tuple(mask.shape)} must be [N,H,W] with N={image.shape[0]}; "
                "H/W must align with the reducer/reduced feature spatial domain."
            )
        return mask.to(dtype=torch.bool).unsqueeze(1)
    if mask.ndim == 4:
        if mask.shape[0] != image.shape[0]:
            raise ValueError(
                f"4D mask shape {tuple(mask.shape)} must be [N,C,H,W] with N={image.shape[0]}; "
                "H/W must align with the reducer/reduced feature spatial domain."
            )
        return mask.to(dtype=torch.bool).any(dim=1, keepdim=True)
    raise ValueError(f"mask must be 2D [H,W], 3D [N,H,W], or 4D [N,C,H,W], got shape={tuple(mask.shape)}")


def _slice_reducer_mask(
    mask: torch.Tensor | None,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    context: str,
    expected_shape: tuple[int, int],
) -> torch.Tensor | None:
    """Extract the mask region corresponding to a tile and output window.

    Parameters
    ----------
    mask : torch.Tensor or None
        Optional spatial mask selecting the reducer domain.
    y0 : int
        Inclusive vertical boundary.
    y1 : int
        Exclusive vertical boundary.
    x0 : int
        Inclusive horizontal boundary.
    x1 : int
        Exclusive horizontal boundary.
    context : str
        Description included in validation diagnostics.
    expected_shape : tuple of int
        Expected height and width of the sliced region.

    Returns
    -------
    torch.Tensor or None
        View of the requested spatial region, or None for an absent mask.

    Raises
    ------
    ValueError
        If the region is outside the mask or does not match expected_shape.
    """
    if mask is None:
        return None

    y0, y1, x0, x1 = int(y0), int(y1), int(x0), int(x1)
    mask_h, mask_w = int(mask.shape[-2]), int(mask.shape[-1])
    if y0 < 0 or x0 < 0 or y1 > mask_h or x1 > mask_w or y1 < y0 or x1 < x0:
        raise ValueError(
            f"Reducer mask slice {context} ({y0}:{y1}, {x0}:{x1}) is outside mask bounds "
            f"{tuple(mask.shape[-2:])}. The mask must align with the reducer/reduced feature spatial domain, "
            "not necessarily the original input image."
        )

    sliced = mask[..., y0:y1, x0:x1]
    if tuple(sliced.shape[-2:]) != tuple(expected_shape):
        raise ValueError(
            f"Reducer mask slice {context} produced shape {tuple(sliced.shape)}, expected {tuple(expected_shape)}. "
            "The mask must align with the reducer/reduced feature spatial domain, not necessarily the original input image."
        )
    return sliced
