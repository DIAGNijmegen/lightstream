"""Tile-independent public geometry analysis and explicit plan binding."""

from dataclasses import dataclass, field

from .binding import bind_calls
from .cache import encode_analytical_cache
from .cache_fingerprint import geometry_fingerprint
from .requirements import TileRequirements, derive_requirements
from .tracer import trace_calls


def tile_pair(tile_size):
    """Normalize scalar and explicit (height, width) requests in input pixels."""
    if type(tile_size) is int:
        tile_size = (tile_size, tile_size)
    if (type(tile_size) is not tuple or len(tile_size) != 2 or
            any(type(n) is not int or n <= 0 for n in tile_size)):
        raise ValueError("tile_size must be a positive integer or a positive (height, width) tuple")
    return tile_size


@dataclass(frozen=True)
class GeometryAnalysis:
    """Reusable analytical requirements for one resolved model.

    The live trace retains its module bindings. Keep the analysis locally and
    persist only the data-only cache returned by ``for_tile``. Repeat analysis
    after a topology, configuration, training mode or registry change.
    """

    requirements: TileRequirements
    _trace: object = field(repr=False, compare=False)
    _calls: tuple = field(repr=False, compare=False)
    _channels: int = field(repr=False)
    _identity: tuple = field(repr=False)

    @property
    def minimum_tile_size(self):
        """Return the smallest legal height and width in input pixels."""
        return self.requirements.minimum_tile_size

    @property
    def minimum_square_tile_size(self):
        """Return the exact smallest legal square extent in input pixels."""
        return self.requirements.minimum_square_tile_size

    @property
    def required_input_alignment(self):
        """Return the common replay-origin period in input pixels."""
        return self.requirements.required_input_alignment

    @property
    def tile_multiple(self):
        """Return the physical tile divisibility constraint on both axes."""
        return self.requirements.tile_multiple

    def explain(self):
        """Explain each lower bound and the preceding blocked dimension."""
        return self.requirements.explain()

    def for_tile(self, tile_size, *, report=None):
        """Produce a data-only analytical cache for the given tile.

        Parameters
        ----------
        tile_size : int or tuple of int
            Positive square extent or (height, width) in input pixels.
        report : callable, optional
            Receive a single string with the minimum, limiting calls, head
            crops and safe step after validation. Pass ``print`` to display
            it. The report uses this binding's grids and leaves the cache
            data unchanged.

        Returns
        -------
        dict
            Validated plan consumable as ``tile_cache`` by streaming preparation.
        """
        if report is not None and not callable(report):
            raise TypeError("report must be callable or None")
        tile = tile_pair(tile_size)
        self.requirements.check(tile)
        return encode_analytical_cache(self._trace, self._calls, tile, self._channels,
                                       _analysis=self, _report=report)


def analyze_geometry(model, *, channels=3, registry=None):
    """Resolve the minimum and alignment for every spatial head, without a tile.

    Parameters
    ----------
    model : torch.nn.Module or callable
        FX-traceable module or zero-argument factory, in its intended mode.
    channels : int, optional
        Number of input channels on the NCHW image grid.
    registry : OperatorRegistry, optional
        Private registrations or the standard production registry.

    Returns
    -------
    GeometryAnalysis
        Live analysis reusable for several tile choices. No layer installation
        or numerical probes are performed.
    """
    from torch import nn
    from lightstream.core.defaults import production_registry

    if type(channels) is not int or channels <= 0:
        raise ValueError("channels must be a positive integer")
    if not isinstance(model, nn.Module):
        if not callable(model):
            raise TypeError("expected a module or zero-argument factory")
        model = model()
    if not isinstance(model, nn.Module):
        raise TypeError("model factory must return an nn.Module")
    trace = trace_calls(model, production_registry() if registry is None else registry)
    calls = bind_calls(trace)
    requirements = derive_requirements(calls, trace.image, trace.heads, trace.paths, trace.head_groups)
    identity = geometry_fingerprint(trace, calls, channels)
    return GeometryAnalysis(requirements, trace, calls, channels, identity)
