"""Forward propagation over normalized, registered spatial calls.

The caller resolves FX calls and constants before entering this module.  This
module only handles grids and data-only size instructions; it never runs the
model. Terminal reducers are represented by their grouped payload head IDs.
"""

from dataclasses import dataclass, field, replace
from math import lcm

from lightstream.core.geometry import Lost
from .errors import InvalidTileError, UnsupportedGeometryError
from .model_geometry import CallGeometry, ModelGeometry, _require_data, _snapshot_grid
from .operators.base import Operand, OperatorContext, SpatialOperand
from .requirements import TileRequirements
from .spatial import Spatial, _OMITTED_PHASE


@dataclass(frozen=True)
class ForwardCall:
    """One normalized invocation and its resolved registration.

    ``input_ids`` lists unique spatial references in first-occurrence order,
    including references nested in args or kwargs. Repeated references remain
    repeated in those argument trees. Constant tensor values must already be
    replaced with their static shape descriptors. Configuration is transient
    and may contain a module; neither it nor the registration enters the plan.
    """

    call_id: str
    target: str
    args: tuple
    kwargs: tuple
    input_ids: tuple[str, ...]
    configuration: object
    registration: object


def _references(value):
    if isinstance(value, Operand):
        yield value.binding_id
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _references(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _references(item)


def _pair(value, description):
    if (type(value) is not tuple or len(value) != 2
            or any(type(item) is not int or item <= 0 for item in value)):
        raise ValueError(f"{description} must be a positive integer height-width pair")
    return value


def _valid_grid(grid, call_id):
    if type(grid) is not Spatial:
        raise TypeError(f"{call_id}: provider must return an exact Spatial grid")
    if type(grid.lost) is not Lost:
        raise TypeError(f"{call_id}: borders must be exact Lost data")
    if any(type(value) is not int for value in (grid.height, grid.width, grid.channels,
            grid.lost.top, grid.lost.left, grid.lost.bottom, grid.lost.right)):
        raise TypeError(f"{call_id}: grid extents, channels and borders must be integers")
    _pair(grid.stride, f"{call_id} stride")
    if (type(grid.origin) is not tuple or len(grid.origin) != 2 or
            any(type(value) is not int for value in grid.origin)):
        raise TypeError(f"{call_id}: origin must be a signed integer pair")
    if (type(grid.layout) is not str or len(grid.layout) != 4
            or set(grid.layout) != set("NCHW")):
        raise ValueError(f"{call_id}: invalid grid layout")
    if (type(grid.phase) is not tuple or len(grid.phase) != 2 or
            any(type(value) is not int for value in grid.phase)):
        raise TypeError(f"{call_id}: phase must be a signed integer pair")
    if type(grid.resampled) is not bool:
        raise TypeError(f"{call_id}: resampled must be a boolean")
    if (grid.channels <= 0 or grid.lost.top < 0 or grid.lost.bottom < 0
            or grid.lost.left < 0 or grid.lost.right < 0):
        raise ValueError(f"{call_id}: invalid channels or negative borders")
    if (grid.height <= 0 or grid.width <= 0
            or grid.lost.top + grid.lost.bottom >= grid.height
            or grid.lost.left + grid.lost.right >= grid.width):
        raise InvalidTileError(f"{call_id}: output grid has no valid spatial interior")


def build_forward_plan(calls, image_id, tile_size, channels, heads, paths,
                       output_spec, reducer_groups):
    """Propagate tile grids and record data-only instructions for image sizes.

    Parameters
    ----------
    calls : iterable of ForwardCall
        Topologically ordered spatial calls, excluding terminal reducers.
    image_id : str
        Binding ID of the image placeholder.
    tile_size : tuple of int
        Height and width of the configured input tile in input pixels.
    channels : int
        Number of image channels.
    heads, paths : tuple of str
        Internal spatial output bindings and their corresponding paths.
    output_spec : tuple
        Public output structure. Reducers may have multiple internal heads.
    reducer_groups : tuple of tuple of int
        Internal head indices grouped in public output order.

    Returns
    -------
    ModelGeometry
        Static tile geometry and serializable local size instructions.
    """
    _pair(tile_size, "tile_size")
    if type(channels) is not int or channels <= 0:
        raise ValueError("channels must be a positive integer")
    if not isinstance(image_id, str) or not image_id:
        raise ValueError("image_id must be a nonempty string")
    heads, paths, groups = tuple(heads), tuple(paths), tuple(tuple(g) for g in reducer_groups)
    if not heads or len(heads) != len(paths):
        raise ValueError("each internal head must have a path")
    if tuple(index for group in groups for index in group) != tuple(range(len(heads))):
        raise ValueError("reducer groups must partition heads in public output order")
    if any(not group for group in groups):
        raise ValueError("reducer groups cannot be empty")
    initial = Spatial(*tile_size, channels, (1, 1), (0, 0), Lost(0, 0, 0, 0),
                      phase=(0, 0))
    values = {image_id: initial}
    records, instructions = [], []
    alignment = (1, 1)
    for call in calls:
        if not call.call_id or call.call_id in values:
            raise ValueError(f"duplicate or empty call ID: {call.call_id!r}")
        references = tuple(dict.fromkeys(_references((call.args, call.kwargs))))
        if references != tuple(call.input_ids):
            raise ValueError(f"{call.call_id}: input IDs must match spatial references in occurrence order")
        if not references or any(name not in values for name in references):
            raise ValueError(f"{call.call_id}: unbound spatial input")
        identity = call.registration.cache_identity
        _require_data(identity)
        context = OperatorContext(call.target, call.call_id, call.args, call.kwargs,
                                  tuple(SpatialOperand(name, _snapshot_grid(values[name])) for name in references),
                                  call.configuration)
        result = call.registration.geometry.forward(context)
        output = result.output
        if type(output) is Spatial and output.phase is _OMITTED_PHASE:
            # Validate the other fields before computing the legacy displacement.
            _valid_grid(replace(output, phase=(0, 0)), call.call_id)
            if (len(references) != 1 or output.stride != values[references[0]].stride
                    or output.resampled != values[references[0]].resampled):
                raise UnsupportedGeometryError(
                    call.target, call.call_id, "omitted phase for an ambiguous spatial transform",
                    "return Spatial with an explicit phase for resampling or multiple inputs",
                )
            source = values[references[0]]
            output = replace(output, phase=tuple(
                source.phase[i] + output.origin[i] - source.origin[i] for i in range(2)
            ))
            result = replace(result, output=output)
        _valid_grid(result.output, call.call_id)
        _require_data(result.size_metadata)
        local_alignment = _pair(result.alignment, f"{call.call_id} alignment")
        alignment = tuple(lcm(a, b) for a, b in zip(alignment, local_alignment))
        records.append(CallGeometry(call.call_id, call.target,
                                    tuple(values[name] for name in references), result.output,
                                    (("size_metadata", result.size_metadata),
                                     ("alignment", local_alignment))))
        instructions.append((call.call_id, call.target, references, identity, result.size_metadata))
        values[call.call_id] = _snapshot_grid(result.output)
    if any(head not in values for head in heads):
        raise ValueError("unbound output head")
    outputs = tuple(values[head] for head in heads)
    for group in groups:
        source = outputs[group[0]]
        if source.layout != "NCHW":
            raise ValueError("output heads require NCHW layout")
        for index in group[1:]:
            other = outputs[index]
            if (other.layout != "NCHW" or other.stride != source.stride or other.phase != source.phase or
                    (other.origin != source.origin and not (other.resampled or source.resampled))):
                raise ValueError("reducer payloads require aligned NCHW grids")
            if (other.height, other.width) != (source.height, source.width):
                if other.resampled or source.resampled:
                    raise InvalidTileError(f"{paths[index]}: resampled reducer payload extents differ; choose an aligned tile size")
                raise ValueError("reducer payloads require matching extents")
    return ModelGeometry(tuple(records), (initial,), outputs, paths, output_spec,
                         groups, ((image_id, heads), *instructions),
                         required_input_alignment=alignment)


@dataclass(frozen=True)
class BoundForwardPlan:
    """Transient executable binding of a static plan to resolved providers."""

    geometry: ModelGeometry
    providers: tuple
    # Cache validation already recovered these limits. They stay on the live binding.
    requirements: TileRequirements | None = field(default=None, repr=False, compare=False)

    def output_sizes(self, image_size):
        """Evaluate each graph call once for an image and return internal sizes."""
        image_size = _pair(image_size, "image_size")
        header, *instructions = self.geometry.output_size_transforms
        image_id, heads = header
        sizes = {image_id: image_size}
        for instruction, provider in zip(instructions, self.providers):
            call_id, _, inputs, _, metadata = instruction
            try:
                input_sizes = tuple(sizes[name] for name in inputs)
            except KeyError as error:
                raise ValueError(f"{call_id}: unbound size input {error.args[0]!r}") from error
            sizes[call_id] = _pair(provider.output_size(input_sizes, metadata),
                                   f"{call_id} output size")
        try:
            outputs = tuple(sizes[head] for head in heads)
        except KeyError as error:
            raise ValueError(f"unbound output size {error.args[0]!r}") from error
        for group in self.geometry.reducer_groups:
            if any(outputs[index] != outputs[group[0]] for index in group[1:]):
                raise ValueError("reducer payloads require matching image sizes")
        return outputs


def bind_forward_plan(geometry, calls):
    """Rebind decoded size instructions to the matching resolved call sites.

    Each call ID, target, spatial input order and registration identity must
    match the cached data. Provider configuration fingerprinting is the cache
    validator's responsibility, before this binding step.
    """
    calls = tuple(calls)
    _validate_forward_calls(geometry, calls)
    return BoundForwardPlan(geometry, tuple(call.registration.geometry for call in calls))


def _validate_forward_calls(geometry, calls):
    """Check call identities without constructing a disposable binding."""
    instructions = geometry.output_size_transforms
    if not instructions or len(instructions) - 1 != len(calls):
        raise ValueError("forward plan does not match resolved call count")
    for instruction, call in zip(instructions[1:], calls):
        call_id, target, inputs, identity, _ = instruction
        if (call_id, target, inputs, identity) != (
                call.call_id, call.target, tuple(call.input_ids), call.registration.cache_identity):
            raise ValueError(f"{call.call_id}: cached forward call identity mismatch")


def plan_resolved_trace(trace, tile_size, channels, geometry=None):
    """Prepare or rebind forward geometry from a resolved symbolic trace.

    Returns the bound plan and normalized calls, including their registrations.
    A supplied cached geometry must first be validated by the cache owner against
    the trace and provider configurations. No model execution is performed.
    """
    from .binding import bind_calls

    calls = bind_calls(trace)
    if geometry is None:
        geometry = build_forward_plan(
            calls, trace.image, tile_size, channels, trace.heads, trace.paths,
            trace.output_spec, trace.head_groups,
        )
    return bind_forward_plan(geometry, calls), calls
