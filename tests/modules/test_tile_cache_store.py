"""Focused persistence checks; rank ownership is established by real Gloo tests."""

import os

import pytest
import torch

from lightstream._tile_cache_store import TileCacheStore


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


@pytest.mark.parametrize("contents", [b"not a pickle", b"", b"PK\x03\x04broken archive"])
def test_corrupt_cache_is_a_miss(tmp_path, contents):
    path = tmp_path / "geometry.cache"
    path.write_bytes(contents)
    assert TileCacheStore(path, {}).load() is None


