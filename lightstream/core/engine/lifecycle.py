"""Bound lifecycle callbacks for explicit image, pass and tile scopes.

Create bindings when installation changes, and retain the same bindings and image
scope until delayed replay finishes. The two traversals share the recorded plan
and close their callbacks through the same image owner.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple

from .planning import ImageTilePlan
from lightstream.core.geometry import Sides
from lightstream.core.layers.conv import StreamingConv2d
from lightstream.core.layers.upsample import StreamingUpsample2d
from lightstream.core.layers.layer_norm import StreamingChannelLayerNorm
from lightstream.core.layers.layer_scale import StreamingLayerScale
from lightstream.core.layers.neighborhood_attention import StreamingNeighborhoodAttention2D


class FrozenBox(NamedTuple):
    """Immutable input-image pixel coordinates and real boundary flags."""

    y: int
    height: int
    x: int
    width: int
    sides: Sides | None


@dataclass(frozen=True)
class TileContext:
    """One shared tile description, with an immutable snapshot of its box.

    ``index`` identifies the tile within the plan's traversal. Coordinates are
    in input-image pixels; ``phase`` identifies the current pass.
    """

    plan: ImageTilePlan
    phase: str
    index: int
    input_box: FrozenBox

    def __post_init__(self):
        box = self.input_box
        sides = None if box.sides is None else Sides(*box.sides)
        object.__setattr__(self, "input_box", FrozenBox(
            box.y, box.height, box.x, box.width, sides
        ))


class LifecycleBindings:
    """Snapshot optional callbacks from an installed module traversal.

    Supply the installation's modules once; rebuild this object after enabling
    or disabling layers. Each scope keeps its own successful starts so that
    nested scopes and delayed replay do not overwrite each other's state.
    An end-only participant starts implicitly when reached; a rejected begin
    is never paired, and participants after it are not reached.
    """

    def __init__(self, modules):
        modules = tuple(modules)
        self._image = self._bind(modules, "image")
        self._pass = self._bind(modules, "pass")
        self._tile = self._bind(modules, "tile")

    @staticmethod
    def _bind(modules, name):
        pairs = []
        for module in modules:
            begin = getattr(module, f"begin_{name}", None)
            end = getattr(module, f"end_{name}", None)
            if begin is not None or end is not None:
                if (begin is not None and not callable(begin)) or (end is not None and not callable(end)):
                    raise TypeError(f"Lifecycle callbacks for {name} must be callable")
                pairs.append((begin, end))
        return tuple(pairs)

    @staticmethod
    def _note_cleanup(primary, error):
        """Record cleanup failures when supported without risking the primary."""
        try:
            add_note = getattr(primary, "add_note", None)
            if add_note is not None:
                add_note(f"Lifecycle cleanup failed: {error!r}")
        except BaseException:
            pass

    @staticmethod
    @contextmanager
    def _scope(pairs, *args):
        started = []
        primary = None
        try:
            for begin, end in pairs:
                if begin is not None:
                    begin(*args)
                if end is not None:
                    started.append(end)
            yield
        except BaseException as error:
            primary = error
            raise
        finally:
            cleanup_error = None
            for end in reversed(started):
                try:
                    end(*args)
                except BaseException as error:
                    if primary is not None:
                        LifecycleBindings._note_cleanup(primary, error)
                    elif cleanup_error is None:
                        cleanup_error = error
                    else:
                        LifecycleBindings._note_cleanup(cleanup_error, error)
            if primary is None and cleanup_error is not None:
                raise cleanup_error

    def image(self, plan):
        """Open an image scope; retain it across any delayed replay."""
        return self._scope(self._image, plan)

    def pass_(self, plan, phase):
        """Open a forward or backward pass scope."""
        return self._scope(self._pass, plan, phase)

    def tile(self, context):
        """Open a tile scope shared by all participating callbacks."""
        return self._scope(self._tile, context)


BACKWARD_STREAMING_MODULE_TYPES = (
    StreamingConv2d,
    StreamingUpsample2d,
    StreamingChannelLayerNorm,
    StreamingLayerScale,
    StreamingNeighborhoodAttention2D,
)


def _is_backward_streaming_module(module):
    """Return True for streaming modules that need backward tile location state."""
    return isinstance(module, BACKWARD_STREAMING_MODULE_TYPES)


def bind_lifecycle(model):
    """Discover optional callbacks and legacy location consumers once."""
    modules = tuple(model.modules())
    locations = tuple(
        layer for layer in modules
        if _is_backward_streaming_module(layer) and not hasattr(layer, "begin_tile")
    )
    return LifecycleBindings(modules), locations
