# Installation

Start at the root of the checked-out revision. An editable installation keeps the code and these guides in sync. Use the same interpreter for every command in a section.

## Create an environment

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` in Bash or `.\.venv\Scripts\Activate.ps1` in PowerShell. Use [the PyTorch installer](https://pytorch.org/get-started/locally/) to choose the wheel for your platform and driver. Install torch first, then install this checkout.

```sh
python -m pip install -e .
python -m pip check
python -c "from importlib.metadata import version; print(version('lightstream'), version('torch'))"
```

A CPU installation supports package inspection, symbolic geometry and data checks. For the audited default selection in a development environment, add the test dependencies. The selection includes opt-in distributed cases that skip unless enabled.

```sh
python -m pip install -e ".[test]" matplotlib
python -m pytest -ra -m cpu_safe
```

## Check CUDA before creating a network

Use a CUDA-enabled environment for every neural example. This check creates a single tensor and reports the active device.

```python
import torch

if not torch.cuda.is_available():
    raise SystemExit("Select a CUDA build of PyTorch and expose a GPU")
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
print(torch.ones(1, device="cuda").device)
```

Expect a device such as `cuda:0`. If CUDA is unavailable, compare the Python environment, driver, wheel and visible devices. A missing torchvision operator often means the torch and torchvision builds target different runtimes. Install a matching pair before loading a backbone.

Run [the first prediction and training step](quickstart.md) in this environment. It uses random weights and needs no external data.

## Add only what your example uses

| Example | Extra installation in the active environment |
| --- | --- |
| [ResNet](../models/resnet.md) or segmentation encoders | Install torchvision alongside the matching torch wheel. |
| [ConvNeXt and InceptionNeXt](../models/convnext.md) | `python -m pip install timm` |
| [Lightning classification](../tutorials/classification.md) | `python -m pip install lightning` |
| [Large slide readers](../tutorials/dataloading.md) | Install the native libvips library and then `python -m pip install pyvips`. |
| [Neighborhood attention](../models/nat.md) | Choose Flex or use the pinned `nat` extra in its own CUDA environment. |

For [local documentation](../developer_guide/contributing.md), install `python -m pip install -e ".[docs]"` and run `python -m mkdocs build --strict`. Use `python -m mkdocs serve` for a local preview. See [testing](../testing.md) for focused checks and expected outcomes.
