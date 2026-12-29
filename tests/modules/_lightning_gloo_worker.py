"""Two bounded Gloo ranks. Only the explicit CUDA stage permits prediction."""

import json
import os
import sys
import traceback
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.fx import Proxy

from lightstream import prepare_streaming
from lightstream._tile_cache_store import TileCacheStore
from lightstream.core.analytical_geometry.operators.pointwise import PointwiseGeometry
from lightstream.core.defaults import production_registry
from lightstream.core.engine.preparation import InstallationTransaction
from lightstream.core.layers import StreamingConv2d
from lightstream.pl import LightningStreamingModule


class PrivateGeometry(PointwiseGeometry):
    """Count propagation separately from provider rebinding on a hit."""

    version = 1

    def __init__(self, revision):
        super().__init__()
        self.revision = revision
        self.propagations = 0

    def cache_fingerprint(self):
        return ("gloo-pointwise", self.revision)

    def forward(self, context):
        self.propagations += 1
        return super().forward(context)


class Backbone(nn.Module):
    """Permit symbolic analysis only, except on the dedicated CUDA pair."""

    def __init__(self, predict, counts, batch_norm=False):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 3, padding=1)
        self.activation = nn.Identity()
        self.norm = nn.BatchNorm2d(2) if batch_norm else nn.Identity()
        self.predict = predict
        # Keep diagnostics outside the restored module tree. Rollback
        # deliberately restores scalar attributes and registration dictionaries.
        def record(event):
            counts[event] += 1

        self.record = record

    def forward(self, image):
        if isinstance(image, Proxy):
            self.record("traces")
        elif not self.predict or not image.is_cuda:
            self.record("probes")
            raise AssertionError("tensor probe or CPU model execution")
        return self.norm(self.activation(self.conv(image)))


class Predictor(LightningStreamingModule):
    """Retain the original Trainer output-shape assertion on CUDA."""

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        if not batch[0].is_cuda:
            raise AssertionError("prediction requires CUDA")
        result = self(batch[0])
        self.prediction_shape = list(result.shape)
        return result


def observe(stage, rank, counts):
    """Instrument the live store and inject errors after transaction commit."""
    load = TileCacheStore.load_analytical
    save = TileCacheStore.save_analytical
    outputs = InstallationTransaction.bindings_for_outputs

    def read(store):
        counts["reads"] += 1
        if rank:
            raise AssertionError("peer read disk cache")
        if stage == "read-failure":
            raise OSError("injected primary cache read failure")
        return load(store)

    def publish(store, cache):
        counts["writes"] += 1
        if rank:
            raise AssertionError("peer wrote disk cache")
        if stage in ("write-failure", "bn-write-failure"):
            raise OSError("injected primary publication failure")
        return save(store, cache)

    def bind(transaction):
        counts["installs"] += 1
        if not isinstance(transaction.root.conv, StreamingConv2d):
            raise AssertionError("convolution replacement missing")
        if stage == f"install-{rank}":
            raise RuntimeError(f"injected installation failure on rank {rank}")
        return outputs(transaction)

    TileCacheStore.load_analytical = read
    TileCacheStore.save_analytical = publish
    InstallationTransaction.bindings_for_outputs = bind

    if stage == "corrupt-peer":
        broadcast = dist.broadcast_object_list

        def corrupt(payload, *args, **kwargs):
            result = broadcast(payload, *args, **kwargs)
            if rank == 1:
                for item in payload:
                    if isinstance(item, dict):
                        cache = item.get("cache", item)
                        if isinstance(cache, dict) and "digest" in cache:
                            cache["digest"] = "damaged"
            return result

        dist.broadcast_object_list = corrupt


def main():
    """Write one independent result per rank, even for expected failures."""
    path, directory, stage = sys.argv[1:]
    rank = int(os.environ["RANK"])
    torch.set_num_threads(1)
    predict = stage == "cuda-predict"
    counts = {"reads": 0, "writes": 0, "installs": 0, "traces": 0, "probes": 0}
    if predict:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise RuntimeError("two visible CUDA devices are required")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        with torch.device("cuda"):
            source = Backbone(True, counts)
    else:
        source = Backbone(False, counts, batch_norm=stage.startswith("bn-"))
    bn_gradient = None
    if stage.startswith("bn-"):
        bn_gradient = torch.ones_like(source.norm.weight)
        source.norm.weight.grad = bn_gradient
        if stage == f"bn-invalid-{rank}":
            source.norm.running_var[0] = -1
    original = source.conv
    weight = original.weight
    # Change provider identity on both ranks to force regeneration before
    # installation failures. A divergent peer must reject the primary plan.
    revision = 2 if stage.startswith("install-") or stage in (
        "stale", "write-failure", "stale-supplied", "strict-stale",
    ) else 1
    if stage == "mismatch" and rank == 1:
        revision += 1
    provider = PrivateGeometry(revision)
    registry = production_registry()
    registry.register_module(nn.Identity, geometry=provider, leaf=True,
                             module_configuration=lambda module: (), replace=True)

    def build():
        if stage == f"builder-{rank}":
            raise ValueError(f"injected rank-{rank} builder failure")
        return source

    def prepare_engine():
        """Set up rank-local caller options before entering collective preparation."""
        tile_size = 8
        strict = stage in ("strict", "strict-stale")
        cache_path = path
        supplied = None
        if stage == "stale-supplied":
            # Supply identical stale data, independently of the setup protocol.
            # The parent generated this fixture with provider revision one.
            payload = [TileCacheStore(path, {}).load_analytical() if rank == 0 else None]
            dist.broadcast_object_list(payload, src=0)
            supplied = payload[0]
            cache_path = None
        elif rank == 1:
            if stage == "policy":
                strict = True
            elif stage == "different-path":
                cache_path = Path(directory, "peer.json")
            elif stage == "different-source":
                cache_path = None
            elif stage == "different-tile":
                tile_size = 10
        observe(stage, rank, counts)
        return prepare_streaming(
            build, tile_size=tile_size, tile_cache_path=cache_path, tile_cache=supplied,
            registry=registry, cache_only=strict, mean=(0, 0, 0), std=(1, 1, 1), verbose=False,
        )

    with torch.device("cuda" if predict else "cpu"):
        module = Predictor(engine_factory=prepare_engine)
    row = {"rank": rank, "stage": stage, "error": None, "output_shape": None}
    timeout = timedelta(seconds=45)
    try:
        if predict:
            import lightning as L
            from lightning.pytorch.strategies import DDPStrategy
            from torch.utils.data import DataLoader, TensorDataset

            trainer = L.Trainer(
                accelerator="gpu", devices=2,
                strategy=DDPStrategy(process_group_backend="gloo", timeout=timeout),
                logger=False, enable_checkpointing=False, enable_progress_bar=False,
                enable_model_summary=False, limit_predict_batches=1,
            )
            images = torch.rand((2, 3, 16, 16), device="cuda")
            loader = DataLoader(TensorDataset(images), batch_size=1)
            predictions = trainer.predict(module, dataloaders=loader)
            row["output_shape"] = list(predictions[0].shape) if predictions else module.prediction_shape
        else:
            dist.init_process_group("gloo", timeout=timeout)
            module.setup("predict")
            engine = module.stream_network
            grid, = engine.analytical_plan.geometry.output_grids
            height, width = engine.analytical_plan.output_sizes((16, 16))[0]
            row["output_shape"] = [1, grid.channels, height, width]
            row["cache_digest"] = engine.get_tile_cache()["digest"]
            row["provider"] = engine.analytical_plan.providers[-1] is provider
            row["installed"] = isinstance(source.conv, StreamingConv2d)
            if stage.startswith("bn-"):
                row["bn_committed"] = (not source.norm.training
                                       and not source.norm.weight.requires_grad
                                       and source.norm.weight.grad is None
                                       and not engine._batch_norm_policy.gradients)
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
        row["traceback"] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    row.update(counts, propagations=provider.propagations,
               restored=source.conv is original and source.conv.weight is weight)
    if stage.startswith("bn-"):
        row["bn_restored"] = (source.norm.training and source.norm.weight.requires_grad
                              and source.norm.weight.grad is bn_gradient)
    Path(directory, f"{stage}-rank-{rank}.json").write_text(json.dumps(row), encoding="utf-8")


if __name__ == "__main__":
    main()
