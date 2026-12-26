"""Classification policy layered over the Lightning streaming adapter."""

from collections.abc import Callable
from lightning.pytorch.utilities.types import STEP_OUTPUT
from lightstream.pl.module import LightningStreamingModule
from typing import Any
import torch
import torch.distributed as dist
from torch import Tensor

# TODO: Write control flow when lightstream is turned off
# TODO: Add torchmetric collections as parameters (dependency injections)


class StreamingClassifier(LightningStreamingModule):
    """Train a streaming feature extractor and classification head.

    Parameters
    ----------
    engine_factory : callable
        Zero-argument factory returning a prepared streaming engine at setup.
    head : torch.nn.Module
        Classification head applied to streamed features.
    loss_fn : callable
        Loss accepting logits and targets.
    accumulate_grad_batches : int, default=2
        Number of manual-optimization batches between optimizer steps.
    """
    def __init__(
        self, *, engine_factory: Callable, head: torch.nn.Module,
        loss_fn: Callable, accumulate_grad_batches: int = 2,
    ):
        super().__init__(engine_factory=engine_factory)
        self.head = head
        self.loss_fn = loss_fn
        self.accumulate_grad_batches = accumulate_grad_batches # manual optimization, so do gradient accumulation here

        self.automatic_optimization=False

    def forward_head(self, x):
        """Apply the classification head.

        Parameters
        ----------
        x : torch.Tensor
            Stitched backbone features.

        Returns
        -------
        torch.Tensor
            Classification logits.
        """
        return self.head(x)

    def forward(self, x):
        """Classify an NCHW image using streamed features.

        Parameters
        ----------
        x : torch.Tensor
            Input image.

        Returns
        -------
        torch.Tensor
            Classification logits.

        Notes
        -----
        Outside inference mode, call ``stream_network.release_slide_state()``
        when discarding a result that will not be replayed.
        """
        fmap = self.stream_network(x)
        out = self.forward_head(fmap)
        return out

    def training_step(self, batch: Any, batch_idx: int, *args: Any, **kwargs: Any) -> tuple[Any, Any, Any]:
        """Accumulate and synchronize gradients for one image/target batch.

        Parameters
        ----------
        batch : tuple of torch.Tensor
            Input images and target labels.
        batch_idx : int
            Index used to schedule manual optimizer steps.
        *args, **kwargs
            Additional Lightning hook arguments.

        Returns
        -------
        torch.Tensor
            Loss divided by the accumulation interval.
        """
        image, target = batch

        str_output = self.stream_network(image)

        # let leaf tensor require grad when training with streaming
        str_output.requires_grad = self.training

        logits = self.forward_head(str_output)

        loss = self.loss_fn(logits, target)
        loss = loss / self.accumulate_grad_batches

        self.backward_streaming(loss, image, str_output)
        self.distribute_gradients()
        self.optimizer_step_if_needed(batch_idx)

        output = {}
        output["train_loss"] = loss

        self.log_dict(output, prog_bar=True, on_step=True,  on_epoch=True, sync_dist=True,)
        return loss

    def backward_streaming(self, loss: Tensor, image: Tensor, str_output: Tensor) -> None:
        """Differentiate the head and replay the backbone tiles.

        Parameters
        ----------
        loss : torch.Tensor
            Scaled classification loss.
        image : torch.Tensor
            Original input image.
        str_output : torch.Tensor
            Leaf features whose gradient drives tile replay.
        """
        if self.trainer.num_devices > 1:
            with self.trainer.strategy.model.no_sync():
                self.manual_backward(loss)
        else:
            self.manual_backward(loss)
        self.stream_network.backward(image, str_output.grad)


    def distribute_gradients(self):
        """Average manually accumulated gradients across distributed ranks."""
        if self.trainer.num_devices > 1:
            for p in self.parameters():
                if p.requires_grad and p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(dist.get_world_size())

    def optimizer_step_if_needed(self, batch_idx: int):
        """Step and clear gradients at the accumulation boundary.

        Parameters
        ----------
        batch_idx : int
            Current training batch index.
        """
        opts = self.optimizers()
        if not isinstance(opts, (list, tuple)):
            opts = [opts]

        for opt in opts:
            # accumulate gradients of N batches
            if (batch_idx + 1) % self.accumulate_grad_batches == 0:
                opt.step()
                opt.zero_grad()

    def validation_step(self, batch: Any, batch_idx: int, *args: Any, **kwargs: Any) -> STEP_OUTPUT:
        """Log classification loss for a validation batch.

        Parameters
        ----------
        batch : tuple of torch.Tensor
            Input images and target labels.
        batch_idx : int
            Validation batch index.
        *args, **kwargs
            Additional Lightning hook arguments.
        """
        image, target = batch

        features = self.stream_network(image)
        # Validation consumes only the stitched features. Release before the
        # head or loss can fail, including under Lightning's no_grad context.
        self.stream_network.release_slide_state()
        logits = self.forward_head(features)

        loss = self.loss_fn(logits, target)

        output = {}

        output["val_loss"] = loss

        self.log_dict(output, prog_bar=True, on_step=False,  on_epoch=True, sync_dist=True,)

    def configure_optimizers(self):
        """Create the template optimizer.

        Returns
        -------
        torch.optim.AdamW
            Optimizer over the backbone and head parameters.
        """
        opt = torch.optim.AdamW(self.parameters(), lr=1e-4, weight_decay=1e-5)
        return opt




