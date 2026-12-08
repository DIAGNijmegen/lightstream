"""Lightning lifecycle adapter for streamed PyTorch models."""
from collections.abc import Callable
from typing import Any

import lightning as L
import torch
from lightning.pytorch.utilities.types import STEP_OUTPUT, OptimizerLRScheduler

from lightstream.core.normalization import freeze_normalization_layers, unfreeze_streaming_network


class LightningStreamingModule(L.LightningModule):
    """Prepare a streaming engine at Lightning setup and synchronize execution.

    Parameters
    ----------
    engine_factory : callable
        Zero-argument factory returning a prepared StreamingEngine during setup.
    """

    def __init__(self, *, engine_factory: Callable):
        super().__init__()
        if not callable(engine_factory):
            raise TypeError("engine_factory must be callable")
        self._engine_factory = engine_factory
        self._streaming_engine = None
        self._tile_size = None

    @property
    def stream_network(self):
        """Streaming engine, available once setup has completed."""
        if self._streaming_engine is None:
            raise RuntimeError(
                "The streaming engine has not been prepared; Lightning setup must run first"
            )
        return self._streaming_engine

    @property
    def tile_size(self):
        """Configured tile size, available after setup for a factory."""
        return self._tile_size

    def setup(self, stage: str | None = None) -> None:
        """Prepare after the distributed strategy is initialized.

        Parameters
        ----------
        stage : str, optional
            Lightning lifecycle stage.
        """
        if self._streaming_engine is not None:
            return
        from lightstream.core.engine.streaming_engine import StreamingEngine
        self._streaming_engine = self._engine_factory()
        if not isinstance(self._streaming_engine, StreamingEngine):
            self._streaming_engine = None
            raise TypeError("engine_factory must return a StreamingEngine")
        self._tile_size = self._streaming_engine.tile_shape[-1]

    def _prepare_start_for_streaming(self) -> None:
        engine = self.stream_network
        engine.device = self.device
        engine.mean = engine.mean.to(self.device, non_blocking=True)
        engine.std = engine.std.to(self.device, non_blocking=True)
        precision = self.trainer.precision
        if precision in ["16-mixed", "16", "16-true"]:
            engine.dtype = torch.float16
        elif precision in ["bf16-mixed", "bf16", "bf16-true"]:
            engine.dtype = torch.bfloat16
        else:
            engine.dtype = next((p.dtype for p in engine.stream_module.parameters() if p.is_floating_point()), self.dtype)

    def on_train_epoch_start(self) -> None:
        """Freeze normalization layers before streaming an epoch."""
        self.freeze_normalization_layers()

    def on_train_start(self):
        """Synchronize streaming tensors before training."""
        self._prepare_start_for_streaming()

    def on_validation_start(self):
        """Synchronize streaming tensors before validation."""
        self._prepare_start_for_streaming()

    def on_test_start(self):
        """Synchronize streaming tensors before testing."""
        self._prepare_start_for_streaming()

    def on_predict_start(self):
        """Synchronize streaming tensors before prediction."""
        self._prepare_start_for_streaming()

    def forward(self, x, mask=None):
        """Run the engine on an image.

        Parameters
        ----------
        x : torch.Tensor
            Input image in NCHW format.
        mask : torch.Tensor, optional
            Spatial mask for reducer-aware models.

        Returns
        -------
        torch.Tensor or tuple or list or dict
            Streamed model output.
        """
        return self.stream_network(x, mask=mask)

    def backward_streaming(self, image, grad, mask=None):
        """Replay tiles to calculate gradients for the streaming model.

        Parameters
        ----------
        image : torch.Tensor
            Input used for the streaming forward pass.
        grad : torch.Tensor or tuple or list or dict
            Gradient of the streaming output.
        mask : torch.Tensor, optional
            Spatial reducer mask.
        """
        self.stream_network.backward(image, grad, mask=mask)

    def training_step(self, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        """Implement the task-specific training step in a subclass."""
        raise NotImplementedError

    def configure_optimizers(self) -> OptimizerLRScheduler:
        """Configure optimizers in a subclass."""
        raise NotImplementedError

    def disable_streaming_hooks(self):
        """Disable streaming layer hooks."""
        self.stream_network.disable()

    def enable_streaming_hooks(self):
        """Enable streaming layer hooks."""
        self.stream_network.enable()

    def freeze_normalization_layers(self) -> None:
        """Freeze normalization layers in the streaming engine."""
        freeze_normalization_layers(self.stream_network)

    def unfreeze_streaming_network(self):
        """Unfreeze the streaming network."""
        unfreeze_streaming_network(self.stream_network)

    def configure_tile_stride(self):
        """Calculate the output-aligned tile stride.

        Returns
        -------
        numpy.ndarray
            Tile stride for image padding or cropping.
        """
        geometry = self.stream_network.geometry
        stride = self.tile_size - (geometry.tile_gradient_lost.left + geometry.tile_gradient_lost.right)
        stride = stride // geometry.output_stride[-1]
        stride *= geometry.output_stride[-1]
        return stride.detach().cpu().numpy()
