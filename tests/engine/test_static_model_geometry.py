"""Data-only checks for the static model geometry boundary."""

import ast
from dataclasses import fields
from pathlib import Path

import pytest

from lightstream.core.analytical_geometry.model_geometry import CallGeometry, GridGeometry, ModelGeometry
from lightstream.core.analytical_geometry.rules import Spatial
from lightstream.core.engine.tile_cache import CACHE_VERSION
from lightstream.core.geometry import Lost
from lightstream.core.legacy_tile_schema import LEGACY_TILE_CACHE_VERSION


pytestmark = pytest.mark.cpu_safe


def test_static_plan_distinguishes_shared_target_calls_and_grid_strides():
    input_grid = GridGeometry(32, 32, 3, (1, 1), (0, 0), Lost(0, 0, 0, 0), "NCHW")
    output_grid = GridGeometry(16, 16, 3, (2, 2), (0, 0), Lost(1, 1, 1, 1), "NCHW")
    first = CallGeometry("shared", "block.conv", (input_grid,), output_grid)
    second = CallGeometry("shared_1", "block.conv", (input_grid,), output_grid)
    plan = ModelGeometry(
        calls=(first, second),
        input_grids=(input_grid,),
        output_grids=(output_grid,),
        output_paths=("output",),
        output_spec=("tensor", None),
        required_input_alignment=(2, 2),
        safe_step=(28, 28),
    )

    assert GridGeometry is Spatial
    assert plan.calls[0].target == plan.calls[1].target
    assert plan.calls[0].call_id != plan.calls[1].call_id
    assert plan.calls[0].inputs[0].stride == (1, 1)
    assert plan.calls[0].output.stride == (2, 2)
    assert plan.safe_step == ((16 - 1 - 1) * 2, (16 - 1 - 1) * 2)
    assert {field.name for field in fields(plan)}.isdisjoint(
        {"image", "image_shape", "callbacks", "gradients", "run_state"}
    )


def test_legacy_version_has_one_source_and_analytical_imports_no_engine():
    assert CACHE_VERSION == LEGACY_TILE_CACHE_VERSION == 2
    root = Path(__file__).resolve().parents[2] / "lightstream" / "core" / "analytical_geometry"
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith("lightstream.core.engine") for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("lightstream.core.engine")
                assert not (node.level >= 2 and (node.module or "").startswith("engine"))


def test_static_plan_rejects_live_metadata():
    grid = GridGeometry(8, 8, 1, (1, 1), (0, 0), Lost(0, 0, 0, 0), "NCHW")
    with pytest.raises(TypeError, match="only data values"):
        CallGeometry("call", "target", (grid,), grid, (("callback", lambda: None),))
    with pytest.raises(TypeError, match="only data values"):
        ModelGeometry((), (grid,), (grid,), ("output",), ("tensor", None),
                      output_size_transforms=((object(),),))


def test_static_plan_rejects_duplicate_call_ids_and_mutable_metadata():
    grid = GridGeometry(8, 8, 1, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    first = CallGeometry("same", "shared", (grid,), grid)
    second = CallGeometry("same", "shared", (grid,), grid)
    with pytest.raises(ValueError, match="call IDs must be unique"):
        ModelGeometry((first, second), (grid,), (grid,), ("output",), ("tensor", None))
    with pytest.raises(TypeError, match="only data values"):
        CallGeometry("call", "target", (grid,), grid, (("mutable", []),))


def test_output_spec_is_snapshotted_from_existing_list_representation():
    grid = GridGeometry(8, 8, 1, (1, 1), (0, 0), Lost(0, 0, 0, 0))
    children = [("tensor", None)]
    plan = ModelGeometry((), (grid,), (grid,), ("[0]",), ("list", children))
    children.append(("tensor", None))
    assert plan.output_spec == ("list", (("tensor", None),))


def test_plan_snapshots_input_border_values():
    lost = Lost(1, 2, 3, 4)
    grid = GridGeometry(8, 8, 1, (1, 1), (0, 0), lost)
    call = CallGeometry("call", "target", (grid,), grid)
    plan = ModelGeometry((call,), (grid,), (grid,), ("output",), ("tensor", None))
    lost.top = 7
    assert plan.input_grids[0].lost.top == 1
    assert plan.calls[0].inputs[0].lost.top == 1


def test_probe_compatibility_export_and_layer_import_boundary():
    from lightstream.core.engine.statistics_probe import StatisticsProbe as engine_probe
    from lightstream.core.layers.statisticsprobe import StatisticsProbe as layer_probe

    assert engine_probe is layer_probe
    root = Path(__file__).resolve().parents[2] / "lightstream" / "core" / "layers"
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith("lightstream.core.engine") for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("lightstream.core.engine")
                assert not (node.level >= 2 and (node.module or "").startswith("engine"))
