"""Check shared output traversal against native and FX model outputs."""

import pytest

import torch
from torch import nn
from torch.fx import Graph, GraphModule

from lightstream.core.analytical_geometry.tracer import trace_calls
from lightstream.core.defaults import production_registry
from lightstream.core.engine import streaming_engine, tiled_forward
from lightstream.core.outputs import (
    _count_tensors_in_spec,
    _flatten_output_structure,
    _unflatten_output_structure,
)
from lightstream.core.reducers import MeanReducer


pytestmark = pytest.mark.cpu_safe


def test_nested_output_round_trip_and_compatibility_aliases():
    tensors = [torch.tensor(i) for i in range(4)]
    output = {"z": tensors[3], "a": [tensors[0], (tensors[1], {"name": tensors[2]})]}
    flat, spec, paths = _flatten_output_structure(output, include_paths=True)
    assert paths == ["a[0]", "a[1][0]", "a[1][1].name", "z"]
    assert all(actual is expected for actual, expected in zip(flat, tensors))
    assert _count_tensors_in_spec(spec) == 4
    rebuilt, end = _unflatten_output_structure(flat, spec)
    assert end == 4
    assert list(rebuilt) == ["a", "z"]
    assert isinstance(rebuilt["a"], list) and isinstance(rebuilt["a"][1], tuple)
    assert rebuilt["a"][1][1]["name"] is tensors[2]
    assert streaming_engine._flatten_output_structure is _flatten_output_structure
    assert tiled_forward._unflatten_output_structure is _unflatten_output_structure
    assert tiled_forward._count_tensors_in_spec is _count_tensors_in_spec


def test_root_tensor_path_and_round_trip():
    value = torch.tensor(1)
    flat, spec, paths = _flatten_output_structure(value, include_paths=True)
    assert paths == ["output"]
    assert _count_tensors_in_spec(spec) == 1
    rebuilt, end = _unflatten_output_structure(flat, spec)
    assert rebuilt is value and end == 1

def test_fx_and_native_mixed_head_paths_match():
    root = nn.Module()
    root.add_module("pool", MeanReducer())
    graph = Graph()
    image = graph.placeholder("image")
    detail = graph.call_method("sigmoid", (image,))
    pooled = graph.call_module("pool", (image,))
    graph.output({"pooled": pooled, "dense": [image, (detail,)]})
    trace = trace_calls(GraphModule(root, graph), production_registry())
    native = {"pooled": torch.zeros(1), "dense": [torch.zeros(1), (torch.zeros(1),)]}
    flat, spec, paths = _flatten_output_structure(native, include_paths=True)
    assert paths == ["dense[0]", "dense[1][0]", "pooled"]
    assert trace.heads == ("image", "sigmoid", "image")
    assert trace.paths == tuple(paths)
    assert trace.output_spec == spec
    assert len(flat) == _count_tensors_in_spec(trace.output_spec)
