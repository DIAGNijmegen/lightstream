"""Keep unaudited tests visible without selecting them by default."""

import pytest

pytest_plugins = ["pytester"]


def _is_unclassified(item):
    """Return whether a collected item lacks an audited device marker."""
    return not any(item.get_closest_marker(name) for name in ("cpu_safe", "cuda", "natten"))


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    """Tag unaudited cases before pytest evaluates its marker expression."""
    for item in items:
        if _is_unclassified(item):
            item.add_marker(pytest.mark.legacy)


def pytest_ignore_collect(collection_path, config):
    """Avoid importing optional model backends during default CPU collection.

    Other marker expressions retain the original collection behavior. The
    strict real-backend smoke imports its helpers only after CUDA checks.
    """
    optional_modules = {
        "tests/layers/test_streamingneighborhoodattention.py",
        "tests/models/test_streaming_nat_constructor.py",
        "tests/models/test_streaming_nat_variants.py",
    }
    if config.option.markexpr != "cpu_safe":
        return None
    try:
        relative_path = collection_path.relative_to(config.rootpath).as_posix()
    except ValueError:
        return None
    return relative_path in optional_modules or None
