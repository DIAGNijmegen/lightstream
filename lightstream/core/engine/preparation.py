"""Inactive transactional installation for resolved analytical calls.

Call-local bindings are supplied by the caller; this module does not trace,
compute geometry, or activate the public engine. Each replacement is created
before any model registration is changed.
"""

from torch import nn
from torch.fx import Node

from lightstream.core.outputs import _flatten_output_structure
from lightstream.core.reducers.adapter import ReducerAdapter


def _paths(root):
    """List all registered paths, including aliases, while rejecting cycles."""
    result = []

    def visit(module, path, ancestors):
        if id(module) in ancestors:
            raise ValueError(f"Cyclic module registration at {path or '<root>'}")
        result.append((path, module))
        for name, child in module._modules.items():
            if child is not None:
                visit(child, f"{path}.{name}" if path else name, ancestors | {id(module)})

    visit(root, "", set())
    return result


def _snapshot(paths):
    """Capture module attributes and mutable registration dictionaries."""
    snapshots = []
    seen = set()
    for _, module in paths:
        if id(module) in seen:
            continue
        seen.add(id(module))
        attrs = module.__dict__.copy()
        mutable = [(value, value.copy()) for value in attrs.values()
                   if isinstance(value, (dict, set))]
        snapshots.append((module, attrs, mutable))
    return snapshots


def _recover(snapshots):
    """Restore module attributes without replacing existing hook dictionaries."""
    for module, attrs, mutable in snapshots:
        for original, contents in mutable:
            original.clear()
            original.update(contents)
        module.__dict__.clear()
        module.__dict__.update(attrs)

def _parent(root, path):
    parts = path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent._modules[part]
    return parent, parts[-1]


class InstallationTransaction:
    """Install resolved specialized layers atomically and restore them later.

    ``bindings`` maps call IDs to the exact geometry objects expected by each
    layer. Shared registrations require the same layer and binding object;
    equality of arbitrary geometry objects is not assumed to be safe. A
    synthetic opaque-root call named ``root`` resolves to the model itself.
    Callers must use the root returned by each operation. Providers must not
    mutate tensor contents or external state during construction; such effects
    cannot be rolled back by this registration transaction.
    """

    def __init__(self, model, trace, bindings):
        self.original = model
        self.trace = trace
        self.bindings = bindings
        self.root = model
        self._installed = False
        self._changes = []

    def install(self):
        """Preflight aliases, construct replacements, then commit registrations."""
        if self._installed:
            raise RuntimeError("layers are already installed")
        paths = _paths(self.original)
        by_path = dict(paths)
        requirements = {}
        for call in self.trace.calls:
            layer_type = call.registration.streaming_layer
            if call.kind == "call_module" and self.trace.graph is not None:
                try:
                    traced = self.trace.graph.get_submodule(call.target)
                except AttributeError as error:
                    raise ValueError(f"Stale traced module path {call.target!r}") from error
                actual = by_path.get(call.target)
                if traced is not actual and not (call.target == "root" and traced is self.original):
                    raise ValueError(f"Stale traced module identity at {call.target!r}")
            if call.kind != "call_module" or layer_type is None:
                continue
            path = call.target
            if (path == "root" and self.trace.graph is not None
                    and self.trace.graph.get_submodule(path) is self.original):
                path = ""
            if path not in by_path:
                raise ValueError(f"Resolved module path {path!r} is not registered")
            if call.call_id not in self.bindings:
                raise ValueError(f"Missing installation binding for {call.call_id}")
            module = by_path[path]
            binding = self.bindings[call.call_id]
            previous = requirements.get(id(module))
            if previous is not None and (previous[1] is not layer_type or previous[2] is not binding):
                raise ValueError(f"Conflicting installation requirements for alias at {path or '<root>'}")
            requirements[id(module)] = (module, layer_type, binding)
        # Installing both an ancestor and descendant would make traversal order
        # change ownership of the descendant. Reject before constructing layers.
        selected = {path for path, module in paths if id(module) in requirements}
        for path in selected:
            if any(path != other and (not other or path.startswith(other + ".")) for other in selected):
                raise ValueError(f"Overlapping specialized module paths at {path}")
        replacements = {}
        snapshots = _snapshot(paths)
        try:
            for key, (module, layer_type, binding) in requirements.items():
                replacement = layer_type.from_reference(module, binding)
                if not isinstance(replacement, nn.Module):
                    raise TypeError("from_reference must return an nn.Module")
                replacements[key] = replacement
        except BaseException:
            _recover(snapshots)
            raise
        changes = []
        try:
            for path, module in paths:
                if id(module) not in replacements:
                    continue
                replacement = replacements[id(module)]
                if not path:
                    self.root = replacement
                else:
                    parent, name = _parent(self.original, path)
                    changes.append((parent, name, module, replacement))
                    parent._modules[name] = replacement
        except BaseException:
            for parent, name, module, _ in reversed(changes):
                parent._modules[name] = module
            self.root = self.original
            _recover(snapshots)
            raise
        self._changes = changes
        self._snapshots = snapshots
        self._installed = True
        return self.root

    def bindings_for_outputs(self):
        """Return public output paths, adapters and ordered payload bindings.

        Dense outputs have no adapter. Repeated head identifiers remain
        repeated; groups refer to the public order, not registration order.
        """
        if not self._installed:
            raise RuntimeError("layers are not installed")
        output = next(node for node in self.trace.graph.graph.nodes if node.op == "output")
        leaves, _, public_paths = _flatten_output_structure(output.args[0], include_paths=True, leaf_type=Node)
        if len(leaves) != len(self.trace.head_groups):
            raise ValueError("trace output groups do not match public outputs")
        indices = tuple(index for group in self.trace.head_groups for index in group)
        if (len(self.trace.paths) != len(self.trace.heads) or
                indices != tuple(range(len(self.trace.heads)))):
            raise ValueError("trace output groups must partition heads in order")
        records = []
        seen_adapters = set()
        for leaf, path, group in zip(leaves, public_paths, self.trace.head_groups):
            adapter = None
            if leaf.op == "call_module":
                target = str(leaf.target)
                # FX wraps opaque roots even when no replacement is needed.
                # A child genuinely named "root" still resolves on its parent.
                opaque_root = (
                    target == "root" and self.trace.graph.get_submodule(target) is self.original
                )
                candidate = self.root if opaque_root else self.root.get_submodule(target)
                if isinstance(candidate, ReducerAdapter):
                    adapter = candidate
            expected = tuple(value.name for value in leaf.args) if adapter is not None else (leaf.name,)
            actual = tuple(self.trace.heads[index] for index in group)
            if expected != actual:
                raise ValueError(f"trace payload mapping disagrees at {path}")
            expected_paths = (path,) if len(group) == 1 else tuple(f"{path}[{i}]" for i in range(len(group)))
            if tuple(self.trace.paths[index] for index in group) != expected_paths:
                raise ValueError(f"trace payload paths disagree at {path}")
            if adapter is not None:
                if id(adapter) in seen_adapters:
                    raise ValueError(f"reducer occurs more than once at {path}")
                seen_adapters.add(id(adapter))
            records.append((path, adapter, actual,
                            tuple(self.trace.paths[index] for index in group)))
        return tuple(records)

    def restore(self):
        """Restore original registrations and retain current specialized state."""
        if not self._installed:
            raise RuntimeError("layers are not installed")
        replacements = {}
        for parent, name, original, replacement in self._changes:
            replacements[id(replacement)] = (replacement, original)
        if self.root is not self.original:
            replacements[id(self.root)] = (self.root, self.original)
        try:
            for replacement, original in replacements.values():
                if replacement is not original and replacement.to_reference() is not original:
                    raise ValueError("to_reference must restore the original module object")
        except BaseException:
            _recover(self._snapshots)
            raise
        finally:
            for parent, name, original, _ in reversed(self._changes):
                parent._modules[name] = original
            self.root = self.original
            self._changes = []
            self._snapshots = []
            self._installed = False
        return self.root
