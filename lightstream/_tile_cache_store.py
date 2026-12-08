"""Validate and atomically persist tile geometry."""
from __future__ import annotations

import copy
import os
import tempfile
from pathlib import Path

import torch
from lightstream.core.engine import tile_cache as engine_cache


class TileCacheStore:
    """Store measured geometry at one path, used by the primary rank only.

    Loading reads trusted cache files. Saving replaces the file atomically.
    """

    def __init__(self, path: Path, metadata: dict):
        self.path = Path(path)
        self.metadata = metadata

    def load(self):
        """Return compatible cached geometry, or None for absent/stale files."""
        if not self.path.exists():
            return None
        try:
            cache = torch.load(self.path, map_location="cpu", weights_only=False)
            if (engine_cache.is_valid(cache)
                    and cache.get("tile_cache_metadata") == self.metadata):
                return cache
        except Exception:
            pass
        print(f"Warning: ignoring stale or invalid tile cache {self.path}")
        return None

    def save(self, cache):
        """Atomically replace the cache with geometry and validation metadata."""
        cache = dict(cache)
        cache["tile_cache_metadata"] = copy.deepcopy(self.metadata)
        fd, name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=self.path.parent)
        os.close(fd)
        try:
            torch.save(cache, name)
            os.replace(name, self.path)
        finally:
            if os.path.exists(name):
                os.unlink(name)
