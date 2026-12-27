"""Validate and atomically persist tile geometry."""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path


class TileCacheStore:
    """Read primitive plan data and replace the managed file atomically."""

    def __init__(self, path: Path, metadata: dict | None = None):
        self.path = Path(path)

    def load_analytical(self):
        """Read a primitive-only analytical payload, or None if absent/corrupt.

        Geometry schema and compatibility are validated by analytical geometry.
        I/O failures other than absence propagate unchanged.
        """
        try:
            with self.path.open("r", encoding="utf-8") as stream:
                raw = json.load(stream, parse_constant=_reject_constant)
            result = _decode_data(raw)
            if type(result) is not dict:
                raise ValueError("analytical cache root must be a mapping")
            return result
        except FileNotFoundError:
            return None
        except (ValueError, UnicodeError, RecursionError):
            print(f"Warning: ignoring malformed analytical cache {self.path}")
            return None

    def save_analytical(self, cache):
        """Atomically store immutable primitive plan data without pickle."""
        if type(cache) is not dict:
            raise ValueError("analytical cache root must be a mapping")
        payload = json.dumps(_encode_data(cache), ensure_ascii=True, allow_nan=False,
                             separators=(",", ":")).encode("utf-8")
        self._publish(lambda stream: stream.write(payload))

    def _publish(self, writer):
        """Write and close a same-directory temporary before atomic replacement."""
        fd, name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=self.path.parent)
        try:
            try:
                stream = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
            with stream:
                writer(stream)
            os.replace(name, self.path)
        finally:
            try:
                os.unlink(name)
            except FileNotFoundError:
                pass



def _reject_constant(value):
    raise ValueError(f"non-finite analytical cache value: {value}")


def _encode_data(value, active=None):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) not in (tuple, dict):
        raise ValueError("analytical cache requires primitive tuples and mappings")
    active = set() if active is None else active
    if id(value) in active:
        raise ValueError("cyclic analytical cache data")
    active.add(id(value))
    try:
        if type(value) is tuple:
            return ["tuple", [_encode_data(item, active) for item in value]]
        if any(type(key) is not str for key in value):
            raise ValueError("analytical cache keys must be strings")
        return ["dict", [[key, _encode_data(value[key], active)] for key in sorted(value)]]
    finally:
        active.remove(id(value))


def _decode_data(value):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is not list or len(value) != 2 or type(value[1]) is not list:
        raise ValueError("invalid analytical cache data")
    tag, items = value
    if tag == "tuple":
        return tuple(_decode_data(item) for item in items)
    if tag == "dict":
        result = {}
        for item in items:
            if (type(item) is not list or len(item) != 2 or type(item[0]) is not str
                    or item[0] in result):
                raise ValueError("invalid analytical cache mapping")
            result[item[0]] = _decode_data(item[1])
        return result
    raise ValueError("invalid analytical cache tag")
