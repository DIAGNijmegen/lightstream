"""Contracts for specialized layers, independent of engine initialization.

A specialized layer supplies ``reference_type``, ``from_reference(module,
geometry)`` and ``to_reference()``. Inheritance is optional. Implementations
must preserve the reference module's state, parameters, buffers, sharing,
device, dtype, mode and custom autograd behavior during conversion.

Lifecycle methods are optional and must be absent when unused. Their signatures
are ``begin_image(plan)``, ``end_image(plan)``, ``begin_pass(plan, phase)``,
``end_pass(plan, phase)``, ``begin_tile(context)`` and ``end_tile(context)``.
The plan describes the image; phase identifies forward or backward replay; the
context describes one tile. Binding and dispatch belong to the engine.
"""

from abc import ABC, abstractmethod


class StreamingLayer(ABC):
    """Optional base for conversion between native and specialized layers.

    Subclasses declare ``reference_type`` and implement both conversion methods.
    Other classes can satisfy the same contract without inheriting this base.
    No lifecycle callback is inherited: implement only callbacks needed by the
    layer, with the signatures documented in this module.
    """

    reference_type = None

    @classmethod
    @abstractmethod
    def from_reference(cls, module, geometry):
        """Construct from a native module and its geometry.

        Parameters
        ----------
        module : torch.nn.Module
            Native module whose parameter and buffer identities must be retained.
        geometry : object
            Geometry associated with this installation.

        Returns
        -------
        StreamingLayer
            Specialized counterpart of the native module.
        """
        raise NotImplementedError

    @abstractmethod
    def to_reference(self):
        """Restore the native module while preserving its state and sharing.

        Returns
        -------
        torch.nn.Module
            Native counterpart of this specialized layer.
        """
        raise NotImplementedError
