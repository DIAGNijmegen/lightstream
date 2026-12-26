"""Keep unaudited tests visible without selecting them by default."""

import pytest


def _is_unclassified(item):
    """Return whether a collected item lacks an audited device marker."""
    return not any(item.get_closest_marker(name) for name in ("cpu_safe", "cuda", "natten"))


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    """Tag unaudited cases before pytest evaluates its marker expression."""
    for item in items:
        if _is_unclassified(item):
            item.add_marker(pytest.mark.legacy)
