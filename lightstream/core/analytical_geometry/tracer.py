"""Registry-driven FX capture for analytical planning.

This capture records symbolic structure only. It never invokes a module with a
real image. Providers are resolved once per call, while geometry propagation
and cache serialization belong to later preparation stages.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from inspect import Parameter, signature

from torch import nn
from torch.fx import Graph, GraphModule, Node, Tracer
from torch.fx.proxy import TraceError

from lightstream.core.analytical_geometry.operators.base import Operand
from lightstream.core.outputs import _flatten_output_structure
from lightstream.core.reducers.base import AdditiveReducer


@dataclass(frozen=True)
class TraceCall:
    """One FX call site, with symbolic operand references and resolved rule."""

    call_id: str
    target: str
    kind: str
    args: tuple
    kwargs: tuple
    registration: object


@dataclass(frozen=True)
class ResolvedTrace:
    """Call records and public paths with internal reducer payload groups.

    ``heads`` are binding IDs for spatial outputs, grouped in public output
    order. ``mask`` identifies the optional model mask placeholder. The graph
    remains available for topology and constant-attribute fingerprinting; it
    is transient and must not be stored in a data-only geometry cache.
    """

    graph: GraphModule
    calls: tuple
    image: str
    mask: str | None
    heads: tuple
    paths: tuple
    output_spec: tuple
    head_groups: tuple


class _ConstantCleanupTracer(Tracer):
    """Give each capture its own FX constant names without copying live layers."""

    def __init__(self):
        super().__init__()
        self._fresh_attributes = []
        self._next_constant = 0

    def get_fresh_qualname(self, prefix):
        """Reserve a trace-local attribute before FX names the node and its uses."""
        # FX can choose different suffixes across captures. The generated name
        # also becomes a binding ID in dependent operands. Allocate it once at
        # the source, without rewriting genuine model paths in the fingerprint.
        while True:
            name = f"_lightstream_fx_constant{self._next_constant}"
            self._next_constant += 1
            if not hasattr(self.root, name):
                self._fresh_attributes.append(name)
                return name

    def trace_module(self, model):
        """Let the graph capture lifted constants before releasing them on the model."""
        try:
            return GraphModule(model, self.trace(model))
        finally:
            # Even a failed trace can have stashed a tensor (e.g. buffer[0]).
            # Leaving it on the root changes the next FX target and cache key.
            for name in self._fresh_attributes:
                if hasattr(model, name):
                    delattr(model, name)


class _RegistryTracer(_ConstantCleanupTracer):
    """Honor registered leaf rules while expanding registered composites."""

    def __init__(self, registry):
        super().__init__()
        self.registry = registry
        self.leaf_rules = defaultdict(deque)

    def is_leaf_module(self, module, module_qualified_name):
        rule = self.registry.resolve_module(module)
        self.leaf_rules[module_qualified_name].append(rule)
        if isinstance(module, AdditiveReducer):
            return True
        if rule is not None:
            return rule.leaf
        return super().is_leaf_module(module, module_qualified_name)


def _reference(value):
    """Preserve nested call arguments and repeated references by binding ID."""
    if isinstance(value, Node):
        return Operand(value.name)
    if isinstance(value, tuple):
        return tuple(_reference(item) for item in value)
    if isinstance(value, list):
        return [_reference(item) for item in value]
    if isinstance(value, dict):
        return {key: _reference(item) for key, item in value.items()}
    return value


def _target_name(target):
    if isinstance(target, str):
        return target
    module = getattr(target, "__module__", None)
    name = getattr(target, "__qualname__", getattr(target, "__name__", repr(target)))
    return f"{module}.{name}"


def _opaque_root(model):
    """Represent an opaque root as one call without entering its forward body."""
    wrapper = nn.Module()
    wrapper.add_module("root", model)
    graph = Graph()
    args, kwargs = [], {}
    for parameter in signature(model.forward).parameters.values():
        if parameter.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
            raise ValueError(
                "Opaque root has variadic inputs; wrap it in a module with an explicit signature"
            )
        if parameter.default is Parameter.empty:
            value = graph.placeholder(parameter.name)
        else:
            value = graph.placeholder(parameter.name, default_value=parameter.default)
        if parameter.kind is Parameter.KEYWORD_ONLY:
            kwargs[parameter.name] = value
        else:
            args.append(value)
    result = graph.call_module("root", tuple(args), kwargs)
    graph.output(result)
    return GraphModule(wrapper, graph)


def trace_calls(model, registry):
    """Trace and resolve a model using an explicit operator registry.

    Parameters
    ----------
    model : torch.nn.Module
        Model whose Python forward is symbolically traced, without tensor data.
    registry : OperatorRegistry
        Explicit call rules and module leaf decisions.

    Returns
    -------
    ResolvedTrace
        Transient call-site records, paths and reducer payload groups.

    Raises
    ------
    ValueError
        If symbolic control flow, a primitive, reducer placement or shared
        specialized module cannot be represented before installation.
    """
    tracer = _RegistryTracer(registry)
    root_rule = registry.resolve_module(model)
    try:
        if root_rule is not None and root_rule.leaf:
            graph = _opaque_root(model)
            tracer.leaf_rules["root"].append(root_rule)
        else:
            graph = tracer.trace_module(model)
    except TraceError as error:
        raise ValueError(
            f"Cannot symbolically trace model {type(model).__qualname__}: {error}. "
            "Replace data-dependent control flow with a supported static operation."
        ) from error
    nodes = tuple(graph.graph.nodes)
    placeholders = [node for node in nodes if node.op == "placeholder"]
    images = [node for node in placeholders if node.target != "mask"]
    masks = [node for node in placeholders if node.target == "mask"]
    if len(images) != 1 or len(masks) > 1:
        raise ValueError("Analytical tracing requires one image input and at most one mask input")
    output = next(node for node in nodes if node.op == "output")
    public, spec, paths = _flatten_output_structure(output.args[0], include_paths=True, leaf_type=Node)
    reducers = {node for node in nodes if node.op == "call_module"
                and isinstance(graph.get_submodule(node.target), AdditiveReducer)}
    reducer_targets = [node.target for node in reducers]
    if len(set(reducer_targets)) != len(reducer_targets):
        raise ValueError("Each analytical reducer instance must belong to one public output")
    calls = []
    specialized = {}
    for node in nodes:
        if node.op in ("placeholder", "get_attr", "output"):
            continue
        if node.op == "call_module":
            rule = tracer.leaf_rules[node.target].popleft()
        elif node.op == "call_function":
            rule = registry.resolve_function(node.target)
        elif node.op == "call_method":
            rule = registry.resolve_method(node.target)
        else:
            raise ValueError(f"Unsupported FX node {node.name}: {node.op} {node.target}")
        if rule is None:
            raise ValueError(f"Unsupported FX node {node.name}: {node.op} {_target_name(node.target)}; register a geometry provider")
        if node.op == "call_module" and rule.streaming_layer is not None:
            if node.target in specialized:
                raise ValueError(f"Shared spatial module {node.target} at {specialized[node.target]} and {node.name} cannot be safely installed at multiple call sites; use separate module instances")
            specialized[node.target] = node.name
        calls.append(TraceCall(node.name, _target_name(node.target), node.op,
                               _reference(node.args),
                               tuple((key, _reference(value)) for key, value in node.kwargs.items()), rule))
    heads, head_paths, groups = [], [], []
    for node, path in zip(public, paths):
        if node in reducers:
            if public.count(node) != 1 or any(user is not output for user in node.users):
                raise ValueError(f"{node.name}: reducers must be distinct terminal outputs")
            payload = node.args
            mask = node.kwargs.get("mask")
            if masks and any(value is masks[0] for value in payload):
                raise ValueError(f"{node.name}: mask cannot be a reducer payload; pass it only by mask keyword")
            if mask is not None and (not masks or mask is not masks[0]):
                raise ValueError(f"{node.name}: pass the model mask input directly to the terminal reducer")
            if any(key != "mask" for key in node.kwargs):
                raise ValueError(f"{node.name}: unsupported reducer keyword argument")
        else:
            payload = (node,)
        if not payload or any(not isinstance(value, Node) for value in payload):
            raise ValueError(f"{path}: expected spatial tensor inputs")
        start = len(heads)
        heads.extend(value.name for value in payload)
        groups.append(tuple(range(start, len(heads))))
        head_paths.extend([path] if len(payload) == 1 else
                          [f"{path}[{index}]" for index in range(len(payload))])
    if not heads:
        raise ValueError("Analytical tracing requires at least one output")
    for node in reducers:
        if node not in public:
            raise ValueError(f"{node.name}: reducers must be distinct terminal outputs")
    if masks:
        for user in masks[0].users:
            if user not in reducers or user.kwargs.get("mask") is not masks[0]:
                raise ValueError(f"{user.name}: mask is only supported at terminal reducers")
    return ResolvedTrace(graph, tuple(calls), images[0].name,
                         masks[0].name if masks else None, tuple(heads),
                         tuple(head_paths), spec, tuple(groups))
