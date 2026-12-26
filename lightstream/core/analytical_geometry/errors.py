"""Actionable diagnostics for unsupported analytical geometry."""


class UnsupportedGeometryError(ValueError):
    """Identify the target, invocation, failed assumption and remedy."""

    def __init__(self, target: str, call_id: str, assumption: str, remedy: str):
        self.target = target
        self.call_id = call_id
        self.assumption = assumption
        self.remedy = remedy
        super().__init__(
            f"Unsupported geometry for {target} at call {call_id}: "
            f"{assumption}. Remedy: {remedy}"
        )


class InvalidTileError(ValueError):
    """A tile has no valid spatial interior or aligned replay step."""


class UnsupportedTileError(UnsupportedGeometryError, InvalidTileError):
    """A supported operator needs a larger tile for this invocation."""
