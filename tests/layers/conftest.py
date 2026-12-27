"""Guard layer checks before any native or streaming model can execute."""

import pytest
import torch


@pytest.fixture(autouse=True)
def layer_device(request):
    """Keep the original factories and generated upstreams on the same GPU."""
    if request.node.get_closest_marker("cpu_safe"):
        yield
        return
    if request.node.get_closest_marker("cuda") is None:
        pytest.fail("Every layer test must declare cpu_safe or cuda")
    if not torch.cuda.is_available():
        pytest.fail("Layer execution requires CUDA. Use -m cpu_safe for metadata checks.")
    with torch.device("cuda"):
        yield
