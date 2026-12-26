"""CUDA-only direct metadata references for analytical preparation."""

import pytest
import torch
from torch import nn
from torch.fx import Proxy

from lightstream.core.outputs import _flatten_output_structure
from lightstream.core.reducers import FusedAttentionGeMReducer

pytestmark = pytest.mark.cuda


class MetadataModel(nn.Module):
    def __init__(self, fused):
        super().__init__()
        self.projection = nn.Conv2d(3, 3, 3, padding=1)
        self.fused = fused
        self.reducer = FusedAttentionGeMReducer() if fused else None
        if fused:
            self.payload_maps = nn.ModuleList(
                nn.Conv2d(3, 3 if index < 3 else 1, 1) for index in range(6)
            )
        self.reject_real = False

    def forward(self, image, mask=None):
        if self.reject_real and not isinstance(image, Proxy):
            raise AssertionError("analytical setup executed a real model forward")
        feature = self.projection(image)
        if self.fused:
            return {"dense": feature, "pooled": self.reducer(
                *(layer(feature) for layer in self.payload_maps), mask=mask)}
        return (feature, {"detail": torch.sigmoid(feature)})


def _freeze(value):
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


@pytest.mark.parametrize("fused", [False, True], ids=["multi_output", "fused_mask"])
@pytest.mark.parametrize("tile_size", [8, 12])
def test_analytical_setup_matches_independent_cuda_metadata(fused, tile_size):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required; no CPU fallback")
    from lightstream import _streaming_setup

    # Reducers create buffers during construction, so set the default device
    # before constructing either model; every explicit input is also CUDA.
    with torch.device("cuda"):
        reference = MetadataModel(fused).eval().double()
        model = MetadataModel(fused).eval().double()
    assert all(t.device.type == "cuda" for t in (*reference.parameters(), *reference.buffers(),
                                                  *model.parameters(), *model.buffers()))
    model.reject_real = True
    engine = _streaming_setup._prepare_analytical(model, tile_size)
    try:
        plan = engine.analytical_plan
        trace = engine.analytical_trace
        assert isinstance(engine.analytical_cache, dict)
        for height, width in ((tile_size, tile_size), (tile_size + 5, tile_size + 7)):
            image = torch.randn((1, 3, height, width), device="cuda", dtype=torch.float64)
            mask = torch.ones((1, 1, height, width), device="cuda", dtype=torch.bool)
            payloads = []
            handle = None
            slots = []
            if fused:
                projected = []

                def remember(module, args, result):
                    projected.append(result)

                # The reference observes actual reducer operands, independently
                # of the traced grouping and without retaining module hooks.
                slots = [layer.register_forward_hook(remember) for layer in reference.payload_maps]

                def capture(module, args, kwargs):
                    payloads.extend(args)
                    assert kwargs["mask"] is mask
                handle = reference.reducer.register_forward_pre_hook(capture, with_kwargs=True)
            try:
                with torch.no_grad():
                    output = reference(image, mask=mask)
            finally:
                if handle is not None:
                    handle.remove()
                for hook in slots:
                    hook.remove()
            public, spec, paths = _flatten_output_structure(output, include_paths=True)
            assert all(value.device.type == "cuda" and value.dtype == torch.float64 for value in public)
            assert _freeze(trace.output_spec) == _freeze(spec)
            if fused:
                assert paths == ["dense", "pooled"]
                assert trace.head_groups == ((0,), (1, 2, 3, 4, 5, 6))
                assert trace.paths == ("dense", *(f"pooled[{i}]" for i in range(6)))
                assert len(projected) == len(payloads) == 6
                assert all(expected is received for expected, received in zip(projected, payloads))
                targets = {node.name: node.target for node in trace.graph.graph.nodes}
                assert tuple(targets[name] for name in trace.heads[1:]) == tuple(
                    f"payload_maps.{index}" for index in range(6)
                )
                actual = (public[0], *payloads)
            else:
                assert paths == ["[0]", "[1].detail"]
                assert trace.head_groups == ((0,), (1,))
                assert trace.paths == tuple(paths)
                actual = tuple(public)
            assert plan.output_sizes((height, width)) == tuple(tuple(t.shape[-2:]) for t in actual)
            if height == tile_size:
                assert tuple((grid.channels, grid.height, grid.width)
                             for grid in plan.geometry.output_grids) == tuple(tuple(t.shape[1:]) for t in actual)
    finally:
        engine.restore_analytical()
