"""Use CUDA for every reducer calculation, including the native oracle."""

import pytest
import torch


@pytest.fixture(autouse=True)
def reducer_device(request):
    """Keep data-only checks independent of CUDA and reject missing hardware."""
    if request.node.get_closest_marker("cpu_safe"):
        yield
        return
    if not torch.cuda.is_available():
        pytest.fail("Reducer execution requires CUDA. Select -m cpu_safe for data checks.")
    # Constructors create parameters and buffers as well as input tensors.
    with torch.device("cuda"):
        yield
