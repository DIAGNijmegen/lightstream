# Streaming preparation

`prepare_streaming` returns a prepared engine directly. Use named factories
such as `streaming_resnet18` for supported backbones. For Lightning, supply an
`engine_factory` so preparation happens during `setup()`.

::: lightstream.streaming.prepare_streaming

## Lightning adapter

::: pl.module.LightningStreamingModule
