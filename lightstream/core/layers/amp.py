"""AMP decorator compatibility for the supported PyTorch versions."""
try:
    from torch.amp import custom_fwd, custom_bwd
except ImportError:
    from torch.cuda.amp import custom_fwd as _cuda_custom_fwd
    from torch.cuda.amp import custom_bwd as _cuda_custom_bwd

    def custom_fwd(*, device_type, **kwargs):
        if device_type != "cuda":
            raise ValueError("The legacy AMP decorators only support CUDA")
        return _cuda_custom_fwd(**kwargs)

    def custom_bwd(*, device_type, **kwargs):
        if device_type != "cuda":
            raise ValueError("The legacy AMP decorators only support CUDA")
        return lambda function: _cuda_custom_bwd(function, **kwargs)
