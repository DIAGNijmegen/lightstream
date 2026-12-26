"""Shared traversal of public model output structures.

Dictionary keys use sorted order for compatibility with existing head indices.
The same specification and paths apply to runtime tensors and FX nodes.
Lists and tuples retain their container type. Paths use dots for dictionary
keys, brackets for sequence indices, and ``output`` for a root leaf.
Reconstruction uses the saved specification and returns the next flat index.
"""

import torch


def _flatten_output_structure(output, include_paths=False, _path="", *, leaf_type=torch.Tensor):
    """Flatten tensors while optionally retaining stable structure paths.

    Dictionary keys are kept in the existing sorted order and sequence indices
    use bracket notation, so enabling paths never changes flattening order.
    """
    if isinstance(output, leaf_type):
        result = ([output], ("tensor", None))
        return (*result, [_path or "output"]) if include_paths else result
    if isinstance(output, (tuple, list)):
        flat = []
        child_specs = []
        paths = []
        for index, value in enumerate(output):
            child = _flatten_output_structure(
                value, include_paths=include_paths, _path=f"{_path}[{index}]", leaf_type=leaf_type
            )
            child_flat, child_spec = child[:2]
            flat.extend(child_flat)
            child_specs.append(child_spec)
            if include_paths:
                paths.extend(child[2])
        kind = "tuple" if isinstance(output, tuple) else "list"
        result = (flat, (kind, child_specs))
        return (*result, paths) if include_paths else result
    if isinstance(output, dict):
        flat = []
        child_specs = []
        paths = []
        for key in sorted(output.keys()):
            child_path = str(key) if not _path else f"{_path}.{key}"
            child = _flatten_output_structure(
                output[key], include_paths=include_paths, _path=child_path, leaf_type=leaf_type
            )
            child_flat, child_spec = child[:2]
            flat.extend(child_flat)
            child_specs.append((key, child_spec))
            if include_paths:
                paths.extend(child[2])
        result = (flat, ("dict", child_specs))
        return (*result, paths) if include_paths else result
    raise TypeError(f"Unsupported output type for streaming: {type(output)}")


def _unflatten_output_structure(flat, spec, index=0):
    """Reconstruct nested outputs from flat tensors and a saved specification.

    Parameters
    ----------
    flat : list of torch.Tensor
        Flat sequence of output tensors.
    spec : tuple
        Saved nested-output structure specification.
    index : int
        Current position in the flattened tensor sequence.
    """
    kind, child_specs = spec
    if kind == "tensor":
        return flat[index], index + 1
    if kind in {"tuple", "list"}:
        values = []
        for child in child_specs:
            value, index = _unflatten_output_structure(flat, child, index)
            values.append(value)
        return (tuple(values) if kind == "tuple" else values), index
    if kind == "dict":
        values = {}
        for key, child in child_specs:
            value, index = _unflatten_output_structure(flat, child, index)
            values[key] = value
        return values, index
    raise TypeError(f"Unsupported output spec kind: {kind}")


def _count_tensors_in_spec(spec) -> int:
    """Count tensor leaves in a saved nested-output specification.

    Parameters
    ----------
    spec : tuple
        Saved nested-output structure specification.
    """
    kind, child_specs = spec
    if kind == "tensor":
        return 1
    if kind in {"tuple", "list"}:
        return sum(_count_tensors_in_spec(child) for child in child_specs)
    if kind == "dict":
        return sum(_count_tensors_in_spec(child) for _, child in child_specs)
    raise TypeError(f"Unsupported output spec kind: {kind}")
