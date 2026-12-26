"""Focused persistence checks; rank ownership is established by real Gloo tests."""

import copy
import json
import os

import pytest
import torch

from lightstream._tile_cache_store import TileCacheStore


pytestmark = pytest.mark.cpu_safe


def test_failed_atomic_publish_preserves_previous_cache_and_cleans_temp(tmp_path, monkeypatch):
    path = tmp_path / "geometry.cache"
    path.write_bytes(b"previous cache")
    store = TileCacheStore(path, {"version": 2})

    def fail_publish(source, destination):
        assert destination == path
        assert os.path.exists(source)
        assert path.read_bytes() == b"previous cache"
        raise OSError("injected atomic publish failure")

    monkeypatch.setattr(os, "replace", fail_publish)
    with pytest.raises(OSError, match="injected atomic publish failure"):
        store.save({"engine_cache_version": 2})
    assert path.read_bytes() == b"previous cache"
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_atomic_save_retains_format_and_does_not_mutate_supplied_geometry(tmp_path):
    path = tmp_path / "geometry.cache"
    metadata = {"version": 2, "tile_shape": (1, 3, 8, 8)}
    geometry = {"engine_cache_version": 2, "net_stats": {}}
    store = TileCacheStore(path, metadata)
    store.save(geometry)
    saved = torch.load(path, weights_only=False)
    assert saved == {**geometry, "tile_cache_metadata": metadata}
    assert "tile_cache_metadata" not in geometry
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


@pytest.mark.parametrize("contents", [b"not a pickle", b"", b"PK\x03\x04broken archive",
                                       b"\x80\x02K\x01.", b"\x80\x02K\x02."])
def test_corrupt_cache_is_a_miss(tmp_path, contents):
    path = tmp_path / "geometry.cache"
    path.write_bytes(contents)
    assert TileCacheStore(path, {}).load() is None




def test_analytical_data_round_trip_preserves_tuple_types_and_input(tmp_path):
    path = tmp_path / "plan.cache"
    store = TileCacheStore(path, {})
    payload = {"schema": 1, "plan": ((1, True, None, 2.5), ("shape", (8, 10))),
               "fingerprint": ("trace",), "digest": "abc"}
    original = copy.deepcopy(payload)
    store.save_analytical(payload)
    assert payload == original
    assert store.load_analytical() == original
    assert type(store.load_analytical()["plan"]) is tuple
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_analytical_replace_failure_preserves_previous_and_input(tmp_path, monkeypatch):
    path = tmp_path / "plan.cache"
    path.write_bytes(b"old")
    store = TileCacheStore(path, {})
    payload = {"plan": ((1, 2),)}
    original = copy.deepcopy(payload)
    def fail(source, destination):
        assert path.read_bytes() == b"old" and os.path.exists(source)
        raise OSError("replacement interrupted")
    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replacement interrupted"):
        store.save_analytical(payload)
    assert payload == original and path.read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_analytical_serialization_failure_preserves_previous(tmp_path, monkeypatch):
    path = tmp_path / "plan.cache"
    path.write_bytes(b"old")
    store = TileCacheStore(path, {})
    payload = {"plan": (1, 2)}
    def fail(*args, **kwargs):
        raise ValueError("serialization interrupted")
    monkeypatch.setattr(json, "dumps", fail)
    with pytest.raises(ValueError, match="serialization interrupted"):
        store.save_analytical(payload)
    assert payload == {"plan": (1, 2)} and path.read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


@pytest.mark.parametrize("contents", [b"", b"not json", b'["tuple", [1]]',
                                       b'["dict", [["x", 1], ["x", 2]]]', b"NaN"])
def test_analytical_corrupt_data_is_a_miss(tmp_path, contents):
    path = tmp_path / "plan.cache"
    path.write_bytes(contents)
    assert TileCacheStore(path, {}).load_analytical() is None


@pytest.mark.parametrize("method", ["load", "load_analytical"])
def test_absence_is_a_miss_but_open_errors_propagate(tmp_path, monkeypatch, method):
    from pathlib import Path
    path = tmp_path / "missing.cache"
    store = TileCacheStore(path, {})
    assert getattr(store, method)() is None
    def fail_open(self, *args, **kwargs):
        raise PermissionError("permission denied")
    monkeypatch.setattr(Path, "open", fail_open)
    with pytest.raises(PermissionError, match="permission denied"):
        getattr(store, method)()


@pytest.mark.parametrize("method", ["load", "load_analytical"])
def test_unrelated_io_error_propagates(tmp_path, monkeypatch, method):
    from pathlib import Path
    store = TileCacheStore(tmp_path / "cache", {})
    def fail_open(self, *args, **kwargs):
        raise OSError("device error")
    monkeypatch.setattr(Path, "open", fail_open)
    with pytest.raises(OSError, match="device error"):
        getattr(store, method)()


def test_analytical_store_rejects_objects_without_changing_old_file(tmp_path):
    path = tmp_path / "plan.cache"
    path.write_bytes(b"old")
    with pytest.raises(ValueError, match="primitive"):
        TileCacheStore(path, {}).save_analytical({"unsafe": object()})
    assert path.read_bytes() == b"old"
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_partial_write_failure_preserves_destination_and_cleans_temp(tmp_path):
    path = tmp_path / "geometry.cache"
    path.write_bytes(b"previous")
    store = TileCacheStore(path, {})

    def interrupted(stream):
        stream.write(b"partial")
        raise OSError("partial write interrupted")

    with pytest.raises(OSError, match="partial write interrupted"):
        store._publish(interrupted)
    assert path.read_bytes() == b"previous"
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_malformed_legacy_metadata_is_a_miss(tmp_path, monkeypatch):
    from lightstream._tile_cache_store import engine_cache
    path = tmp_path / "legacy.cache"
    path.write_bytes(b"placeholder")
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {
        "tile_cache_metadata": {"version": torch.tensor([2, 2])},
    })
    monkeypatch.setattr(engine_cache, "is_valid", lambda cache: True)
    assert TileCacheStore(path, {"version": 2}).load() is None


def test_legacy_unrelated_deserialization_runtime_error_propagates(tmp_path, monkeypatch):
    path = tmp_path / "legacy.cache"
    path.write_bytes(b"placeholder")
    def fail(*args, **kwargs):
        raise RuntimeError("unrelated device failure")
    monkeypatch.setattr(torch, "load", fail)
    with pytest.raises(RuntimeError, match="unrelated device failure"):
        TileCacheStore(path, {}).load()


def test_legacy_invalid_protocol_is_a_miss(tmp_path, monkeypatch):
    path = tmp_path / "legacy.cache"
    path.write_bytes(b"placeholder")
    def fail(*args, **kwargs):
        raise RuntimeError("Invalid protocol version: 2")
    monkeypatch.setattr(torch, "load", fail)
    assert TileCacheStore(path, {}).load() is None
