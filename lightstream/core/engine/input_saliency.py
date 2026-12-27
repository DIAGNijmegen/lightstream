"""Compatibility delegates for the existing streaming-engine hook entry points."""

from .saliency import backward_saliency_hook, initialize_input_saliency, register_input_saliency_hook

__all__ = ["InputSaliencyMixin", "initialize_input_saliency"]


class InputSaliencyMixin:
    """Expose the legacy hook methods until engine inheritance is retired."""

    def _register_input_saliency_hook(self):
        """Install the observer belonging to the current streaming model."""
        register_input_saliency_hook(self)

    def _backward_saliency_hook(self, module, grad_in, grad_out, is_bias=False, change_grad=True):
        """Preserve direct assembly callers and their positional hook signature."""
        return backward_saliency_hook(self, module, grad_in, grad_out, is_bias, change_grad)

