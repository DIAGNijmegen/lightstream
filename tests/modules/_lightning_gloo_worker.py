"""Worker launched by torch.distributed.run from the Gloo integration test."""
import json
import os
import sys
import traceback
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def main():
    cache_path, result_dir, stage = sys.argv[1:]
    rank = int(os.environ["RANK"])
    torch.set_num_threads(1)

    from lightstream import prepare_streaming
    from lightstream import _streaming_setup
    from lightstream.core.engine.model_configuration import ModelConfigurationMixin
    from lightstream._tile_cache_store import TileCacheStore
    from lightstream.pl import LightningStreamingModule
    import lightning as L
    import torch.distributed as dist

    counts = {"probes": 0, "measurements": 0, "conversions": 0,
              "cache_loads": 0, "cache_locks": 0}
    original_probe = _streaming_setup.build_metadata
    original_measure = ModelConfigurationMixin._measure_geometry
    original_convert = _streaming_setup._install
    original_load = TileCacheStore.load

    def count_probe(model, tile_size, *args, **kwargs):
        counts["probes"] += 1
        if stage == "rank0-failure" and rank == 0:
            raise ValueError("injected rank-zero probe failure")
        return original_probe(model, tile_size, *args, **kwargs)

    def count_measure(engine):
        counts["measurements"] += 1
        return original_measure(engine)

    def count_convert(model, tile_size, cache, options, **kwargs):
        counts["conversions"] += 1
        return original_convert(model, tile_size, cache, options, **kwargs)

    def count_load(store):
        counts["cache_loads"] += 1
        if rank != 0:
            raise AssertionError("peer attempted to read the tile cache from disk")
        return original_load(store)

    _streaming_setup.build_metadata = count_probe
    ModelConfigurationMixin._measure_geometry = count_measure
    _streaming_setup._install = count_convert
    TileCacheStore.load = count_load
    if stage == "peer-failure":
        original_broadcast = dist.broadcast_object_list

        def corrupt_peer_cache(payload, *args, **kwargs):
            result = original_broadcast(payload, *args, **kwargs)
            response = payload[0] if payload else None
            if (rank == 1 and isinstance(response, dict) and response.get("ok")
                    and "cache" in response):
                payload[0]["cache"]["net_stats"] = {}
            return result

        dist.broadcast_object_list = corrupt_peer_cache

    source = nn.Sequential(nn.Conv2d(3, 2, 3, padding=1))

    class Predictor(LightningStreamingModule):
        def predict_step(self, batch, batch_idx, dataloader_idx=0):
            result = self(batch[0])
            self.prediction_shape = list(result.shape)
            return result

    def build_model():
        if stage == "builder-failure" and rank == 1:
            raise ValueError("injected rank-one builder failure")
        return source

    module = Predictor(engine_factory=lambda: prepare_streaming(
        build_model,
        tile_size=8,
        tile_cache_path=cache_path,
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        verbose=False,
    ))

    error = None
    error_traceback = None
    output_shape = None
    try:
        trainer = L.Trainer(
            accelerator="cpu",
            devices=2,
            strategy="ddp",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            limit_predict_batches=1,
        )
        # Lightning shards predict data across both ranks; provide one item per rank.
        loader = DataLoader(TensorDataset(torch.rand((2, 3, 16, 16))), batch_size=1)
        predictions = trainer.predict(module, dataloaders=loader)
        if predictions:
            output_shape = list(predictions[0].shape)
        if output_shape is None:
            output_shape = getattr(module, "prediction_shape", None)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        error_traceback = traceback.format_exc()

    result = {"rank": rank, "stage": stage, **counts, "error": error,
              "traceback": error_traceback, "output_shape": output_shape}
    Path(result_dir, f"{stage}-rank-{rank}.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
