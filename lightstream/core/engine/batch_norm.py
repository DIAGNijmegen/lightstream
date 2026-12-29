"""Transactional fixed-statistics policy for streamed BatchNorm modules."""

import warnings

from torch import nn


class FrozenBatchNorm:
    """Pin BatchNorm modes and affine flags while retaining original identities."""

    def __init__(self, model):
        self.modules = tuple(module for module in model.modules()
                             if isinstance(module, nn.modules.batchnorm._BatchNorm))
        for module in self.modules:
            if (not module.track_running_stats or module.running_mean is None
                    or module.running_var is None
                    or tuple(module.running_mean.shape) != (module.num_features,)
                    or tuple(module.running_var.shape) != (module.num_features,)):
                raise ValueError(
                    "BatchNorm requires tracked running_mean and running_var for streaming. "
                    "Enable track_running_stats and supply valid running statistics before preparation."
                )
        self.saved = tuple((module, module.training,
                            tuple((parameter, parameter.requires_grad, parameter.grad)
                                  for parameter in (module.weight, module.bias)
                                  if parameter is not None))
                           for module in self.modules)
        self.warned = False
        self.active = False
        self.pin()

    def pin(self):
        """Freeze affine parameters and clear stale gradients before optimizer steps."""
        for module, _, parameters in self.saved:
            module.training = False
            for parameter, _, _ in parameters:
                parameter.requires_grad_(False)
                parameter.grad = None
        self.active = True

    def guard(self):
        """Reject direct mutations before either pass, without scanning other modules."""
        if not self.active:
            return
        for module, _, parameters in self.saved:
            current = tuple(parameter for parameter in (module.weight, module.bias) if parameter is not None)
            if (len(current) != len(parameters)
                    or any(value is not saved[0] for value, saved in zip(current, parameters))
                    or module.training or not module.track_running_stats
                    or module.running_mean is None or module.running_var is None
                    or any(parameter.requires_grad for parameter, _, _ in parameters)
                    or any(parameter.grad is not None for parameter, _, _ in parameters)):
                raise RuntimeError(
                    "Frozen BatchNorm was changed during streaming. Restore eval mode, "
                    "tracked running statistics and frozen affine parameters with no gradients."
                )

    def train(self, mode):
        """Keep BatchNorm fixed after a recursive engine training request."""
        if self.active:
            if mode and self.modules and not self.warned:
                warnings.warn("BatchNorm statistics and affine parameters remain frozen during streaming.",
                              UserWarning, stacklevel=3)
                self.warned = True
            self.pin()

    def restore(self, *, failed=False):
        """Restore original modes and gradient flags; failed setup restores stale gradients."""
        if not self.active and not failed:
            return
        for module, mode, parameters in self.saved:
            module.training = mode
            for parameter, requires_grad, gradient in parameters:
                parameter.requires_grad_(requires_grad)
                if failed:
                    parameter.grad = gradient
        self.active = False
