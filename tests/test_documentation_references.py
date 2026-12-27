"""Check static API discovery without loading model code."""

import ast
from pathlib import Path

import pytest
import yaml


@pytest.mark.cpu_safe
def test_generated_api_has_static_package_paths():
    """Check handler options, package boundaries and generated API targets."""
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "mkdocs.yml").read_text(encoding="utf-8"))
    mkdocstrings = next(
        plugin["mkdocstrings"]
        for plugin in config["plugins"]
        if isinstance(plugin, dict) and "mkdocstrings" in plugin
    )
    handler = mkdocstrings["handlers"]["python"]
    # PythonConfig accepts search paths. PythonInputOptions controls inspection.
    assert handler["paths"] == ["."]
    assert "allow_inspection" not in handler
    assert handler["options"]["allow_inspection"] is False

    package = root / "lightstream"
    # The static reader needs a regular package even when Python itself can
    # import a namespace directory. Include siblings such as operators/spatial.
    for directory in sorted({path.parent for path in package.rglob("*.py")}):
        marker = directory / "__init__.py"
        assert marker.is_file(), f"Missing package marker: {marker.relative_to(root)}"

    references = {}
    for page in (root / "docs").rglob("*.md"):
        for line in page.read_text(encoding="utf-8").splitlines():
            if line.startswith("::: lightstream."):
                module, name = line.split()[1].rsplit(".", 1)
                references.setdefault(module, set()).add(name)

    assert references, "No Lightstream API directives found"
    for module, names in sorted(references.items()):
        source = root.joinpath(*module.split(".")).with_suffix(".py")
        if not source.is_file():
            source = root.joinpath(*module.split("."), "__init__.py")
        assert source.is_file(), f"Missing source for {module}"
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        declarations = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        missing = names - declarations
        assert not missing, f"{module} does not declare {sorted(missing)}"
