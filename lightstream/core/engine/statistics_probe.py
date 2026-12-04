"""Provide an identity module that marks a location for statistics collection.


"""

import torch


class StatisticsProbe(torch.nn.Identity):
    """Expose an otherwise module-free tensor to streaming statistics hooks.

    The probe is an identity during ordinary execution.  StreamingEngine recognizes
    it as a spatially preserving pointwise module while it gathers tile support,
    allowing support on both sides of Python arithmetic to remain visible.
    """

