# Image loading and normalization

A reader supplies a full image. The engine selects overlapping crops from it. Keep RGB channels in order and convert the array from height, width, channels to batch, channels, height, width exactly once.

## Build a batch

This data-only example requires PyTorch. Replace the synthetic HWC tensor with your decoded image. The two paths show how to avoid dividing by 255 twice.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

pixels = torch.randint(0, 256, (67, 83, 3), dtype=torch.uint8)
rgb = pixels.permute(2, 0, 1).contiguous()
dataset = TensorDataset(rgb.unsqueeze(0), torch.tensor([1]))
image, label = next(iter(DataLoader(dataset, batch_size=1)))
assert image.shape == (1, 3, 67, 83) and label.shape == (1,)

mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
normalized = (image.float() / 255 - mean) / std
assert normalized.isfinite().all()
print(image.numel() * image.element_size(), normalized.numel() * normalized.element_size())
```

Expect 16,683 and 66,732 bytes. Pick one of the following pipelines.

- **Raw pixels.** Supply `image` on the host. With `copy_to_gpu=False` the engine transfers each tile to the model device. The default `normalize_on_gpu=True` casts a private tile, divides by 255, subtracts RGB means and divides by standard deviations. In a plain PyTorch loop set `engine.mean = mean.to(engine.device)` and `engine.std = std.to(engine.device)` for the statistics above. Lightning synchronizes these tensors at the start of each stage. Some factories choose different statistics.
- **Model units.** Supply `normalized` in the weight dtype and set `normalize_on_gpu=False`. Use the same switch for data already standardized by a dataset transform. For values in [0, 1], first apply the expected mean and standard deviation if the checkpoint requires them.

With `copy_to_gpu=True` the entire image moves to the engine device. This can reduce transfers at the cost of more device memory. Lightning can also move batches before the engine sees them. Inspect both settings when estimating peak memory.

## Reading slides with pyvips

Install libvips and pyvips as described in [installation](../getting_started/installation.md). For an existing 8-bit RGB slide at the selected resolution, read the desired level, check the band count and convert the resulting HWC bytes with `torch.frombuffer(bytearray(region.write_to_memory()), dtype=torch.uint8).reshape(region.height, region.width, 3)`. Here `region` denotes the decoded three-band pyvips image. Handle grayscale, alpha, color profiles and higher bit depths explicitly before using this conversion.

A lazy reader can postpone decoding until the first crop. Materializing the whole slide still consumes [host memory](../getting_started/requirements.md). Restrict decoding to the intended region or resolution. Choose crop, rotation and flip once per image and apply the same spatial transform to labels and masks. Optional albumentationsxl pipelines can operate on large images before tensor conversion. Preserve the final image and mask until replay finishes.

## Match the loss grid

For one image per step, collate the image as `(1, 3, H, W)`. For dense segmentation keep class indices in an integer tensor on the output grid. For slide-level pooling, pass a Boolean selection to a terminal reducer. Padding changes the spatial extent, so carry the original coordinates and exclude padded pixels from the loss. See [dense maps and masks](segmentation.md).
