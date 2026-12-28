"""Build the Colab notebook from the reviewable percent-format source."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "isolation_forest_shadow_training.py"
TARGET = ROOT / "isolation_forest_shadow_training.ipynb"
CELL_MARKER = re.compile(r"^# %%(?:\s+\[(markdown)\])?\s*$")


def _markdown_source(lines: list[str]) -> list[str]:
    source: list[str] = []
    for line in lines:
        if line.startswith("# "):
            source.append(line[2:])
        elif line.startswith("#"):
            source.append(line[1:].lstrip())
        else:
            source.append(line)
    return source


def build_notebook() -> dict[str, object]:
    """Parse percent markers and return a nbformat-compatible notebook."""

    lines = SOURCE.read_text(encoding="utf-8").splitlines(keepends=True)
    cells: list[dict[str, object]] = []
    current_type: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines
        if current_type is None:
            return
        source = (
            _markdown_source(current_lines)
            if current_type == "markdown"
            else current_lines
        )
        cell: dict[str, object] = {
            "cell_type": current_type,
            "metadata": {},
            "source": source,
        }
        if current_type == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
        current_lines = []

    for line in lines:
        marker = CELL_MARKER.match(line.rstrip("\r\n"))
        if marker:
            flush()
            current_type = "markdown" if marker.group(1) else "code"
            continue
        if current_type is not None:
            current_lines.append(line)
    flush()

    if not cells or cells[0]["cell_type"] != "markdown":
        raise ValueError("Expected the source to begin with a markdown cell.")

    return {
        "cells": cells,
        "metadata": {
            "colab": {"name": TARGET.name, "provenance": []},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    """Write the generated notebook and report its cell count."""

    notebook = build_notebook()
    TARGET.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {TARGET} with {len(notebook['cells'])} cells.")


if __name__ == "__main__":
    main()
