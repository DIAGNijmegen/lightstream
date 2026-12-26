"""Named validation for pointwise normalization and deterministic replay."""

from lightstream.core.analytical_geometry.errors import UnsupportedGeometryError


def _reject(context, assumption, remedy):
    raise UnsupportedGeometryError(context.target, context.call_id, assumption, remedy)


def validate_batch_norm(context, source):
    """Require NCHW, matching channels and fixed evaluation statistics."""
    module = context.configuration
    if module.training or not module.track_running_stats or module.running_mean is None or module.running_var is None:
        _reject(context, "BatchNorm requires running statistics in eval mode",
                "enable running statistics and switch to evaluation mode")
    if source.layout != "NCHW" or module.num_features != source.channels:
        _reject(context, "BatchNorm requires NCHW and matching channels",
                "use an NCHW grid with num_features matching its channels")


def validate_channel_layer_norm(context, source):
    """Require a channel-only LayerNorm over an NCHW grid."""
    if source.layout != "NCHW" or context.configuration.num_channels != source.channels:
        _reject(context, "ChannelLayerNorm requires NCHW and matching channels",
                "use an NCHW grid with matching num_channels")


def validate_layer_norm(context, source):
    """Require the normalized shape to be the trailing channel axis alone.

    Configuration is the normalized shape, for both module and functional
    calls; the binder must resolve positional and keyword arguments first.
    """
    shape = context.configuration
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    if source.layout[-1:] != "C" or shape != (source.channels,):
        _reject(context, "LayerNorm must reduce only the trailing channel axis",
                "place channels last and normalize exactly the channel dimension")


def validate_dropout(context, source):
    """Reject training dropout, whose random mask cannot be replayed here."""
    if context.configuration.training:
        _reject(context, "Dropout must be in eval mode",
                "switch dropout to evaluation mode before preparing geometry")
