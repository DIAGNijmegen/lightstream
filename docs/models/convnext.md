# ConvNeXt

Named factories such as `streaming_convnext_tiny` return prepared feature
extractors. Their shared helper retains the temporary gamma callback used for
geometry measurement and restores weights before training. Use `pretrained`
to request upstream weights, and `model_kwargs` for upstream model arguments.

::: lightstream.models.convnext.factories.streaming_convnext_tiny
