"""Guard real public model checks before builders or Lightning setup can run."""

import pytest
import torch


@pytest.fixture(autouse=True)
def public_model_device(request):
    """Place factory-created modules and inputs on CUDA, including nested builders."""
    if request.node.get_closest_marker("cuda") is None:
        yield
        return
    if not torch.cuda.is_available():
        pytest.fail("public model checks require CUDA")
    with torch.device("cuda"):
        yield
