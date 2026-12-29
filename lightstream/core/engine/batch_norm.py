"""Transactional fixed-statistics policy for streamed BatchNorm modules."""

import warnings

import torch
from torch import nn


class FrozenBatchNorm:
    """Pin BatchNorm modes and affine flags while retaining original identities."""

    def __init__(self, model):
        self.modules = tuple(module for module in model.modules()
                             if isinstance(module, nn.modules.batchnorm._BatchNorm))
        affine = {id(parameter) for module in self.modules
                  for parameter in (module.weight, module.bias) if parameter is not None}
        for module in model.modules():
            if not isinstance(module, nn.modules.batchnorm._BatchNorm) and any(
                    parameter is not None and id(parameter) in affine
                    for parameter in module._parameters.values()):
                raise ValueError("BatchNorm affine parameters cannot be shared with another module. Untie them before preparation.")
        self.validate_statistics()
        self.saved = tuple((module, module.training,
                            tuple((parameter, parameter.requires_grad)
                                  for parameter in (module.weight, module.bias)
                                  if parameter is not None))
                           for module in self.modules)
        self.gradients = tuple((parameter, parameter.grad)
                               for _, _, parameters in self.saved
                               for parameter, _ in parameters)
        self.warned = False
        self.active = False
        self.refresh_buffers()
        self.pin()

    def validate_statistics(self):
        """Require usable, versioned statistics before changing policy state."""
        for module in self.modules:
            mean, variance = module.running_mean, module.running_var
            if (not module.track_running_stats or mean is None or variance is None
                    or tuple(mean.shape) != (module.num_features,)
                    or tuple(variance.shape) != (module.num_features,)):
                raise ValueError("BatchNorm requires tracked running_mean and running_var for streaming. Enable track_running_stats and supply valid running statistics before preparation.")
            if (not mean.is_floating_point() or not variance.is_floating_point()
                    or mean.device != variance.device or mean.dtype != variance.dtype
                    or mean.is_inference() or variance.is_inference()
                    or not bool(torch.isfinite(mean).all())
                    or not bool(torch.isfinite(variance).all())
                    or bool((variance < 0).any())):
                raise ValueError("BatchNorm requires finite running_mean and nonnegative finite running_var with version counters. Supply valid running statistics before preparation.")

    def refresh_buffers(self):
        """Record buffer identity and version after a controlled move or restoration."""
        self.buffers = tuple((module.running_mean, module.running_mean._version,
                              module.running_var, module.running_var._version)
                             for module in self.modules)

    def move_snapshot(self):
        """Copy statistics only for an explicitly requested module move."""
        return tuple((module.running_mean.detach().clone(), module.running_var.detach().clone())
                     for module in self.modules)

    def validate_move(self, snapshot):
        """Ensure a module transformation only cast or moved the statistics."""
        for module, originals in zip(self.modules, snapshot):
            for current, original in zip((module.running_mean, module.running_var), originals):
                if (current is None or current.shape != original.shape
                        or not torch.equal(current, original.to(device=current.device, dtype=current.dtype))):
                    raise RuntimeError("Frozen BatchNorm statistics changed during a device or dtype move.")
        self.validate_statistics()

    def commit(self):
        """Release rollback-only gradient references after installation commits."""
        self.gradients = ()

    def pin(self):
        """Freeze affine parameters and clear stale gradients before optimizer steps."""
        for module, _, parameters in self.saved:
            module.training = False
            for parameter, _ in parameters:
                parameter.requires_grad_(False)
                parameter.grad = None
        self.active = True

    def guard(self, *, allow_buffer_change=False):
        """Reject direct mutations before either pass, without scanning other modules."""
        if not self.active:
            return
        refreshed = False
        changed = any(module.running_mean is not mean or module.running_var is not variance
                      or mean._version != mean_version or variance._version != variance_version
                      for module, (mean, mean_version, variance, variance_version)
                      in zip(self.modules, self.buffers))
        if changed and allow_buffer_change:
            # Module.to() replaces buffers when changing dtype or device. Accept
            # that controlled transition only before an image, not same-device
            # replacement or mutation of the original storage.
            moved = all(
                current is original and original._version == version
                or (current is not None and current is not original
                    and original._version == version
                    and (current.device != original.device or current.dtype != original.dtype)
                    and tuple(current.shape) == tuple(original.shape)
                    and torch.equal(current, original.to(device=current.device, dtype=current.dtype)))
                for module, (mean, mean_version, variance, variance_version)
                in zip(self.modules, self.buffers)
                for current, original, version in (
                    (module.running_mean, mean, mean_version),
                    (module.running_var, variance, variance_version)))
            if moved:
                self.validate_statistics()
                self.refresh_buffers()
                refreshed = True
        for (module, _, parameters), (mean, mean_version, variance, variance_version) in zip(self.saved, self.buffers):
            current = tuple(parameter for parameter in (module.weight, module.bias) if parameter is not None)
            if (len(current) != len(parameters)
                    or any(value is not saved[0] for value, saved in zip(current, parameters))
                    or module.training or not module.track_running_stats
                    or module.running_mean is not mean or module.running_var is not variance
                    or mean._version != mean_version or variance._version != variance_version
                    or any(parameter.requires_grad or parameter.grad is not None for parameter, _ in parameters)):
                raise RuntimeError("Frozen BatchNorm was changed during streaming. Restore eval mode, tracked running statistics and frozen affine parameters with no gradients; prepare again if buffers changed.")

        return refreshed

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
            for parameter, requires_grad in parameters:
                parameter.requires_grad_(requires_grad)
        if failed:
            for parameter, gradient in self.gradients:
                parameter.grad = gradient
            self.gradients = ()
        self.active = False
