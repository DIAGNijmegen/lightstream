"""Small shared helpers for readable attention experiment reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence


def render_table(headers: Sequence[object], rows: Sequence[Sequence[object]]) -> str:
    """Render a compact plain-text table without requiring optional packages."""
    values = [[str(value) for value in headers]] + [[str(value) for value in row] for row in rows]
    if not values:
        return ""
    widths = [max(len(row[i]) for row in values) for i in range(len(values[0]))]
    line = "-+-".join("-" * width for width in widths)
    body = [" | ".join(value.ljust(widths[i]) for i, value in enumerate(row)) for row in values]
    return "\n".join([body[0], line, *body[1:]])


def markdown_table(headers: Sequence[object], rows: Sequence[Sequence[object]]) -> str:
    """Render a GitHub-flavored Markdown table."""
    clean = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
    head = [clean(value) for value in headers]
    body = [[clean(value) for value in row] for row in rows]
    return "\n".join([
        "| " + " | ".join(head) + " |",
        "| " + " | ".join("---" for _ in head) + " |",
        *["| " + " | ".join(row) + " |" for row in body],
    ])


def write_csv(path: str | Path, headers: Sequence[object], rows: Sequence[Sequence[object]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def write_json(path: str | Path, report: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
