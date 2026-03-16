"""CSV and JSON export for Luminary reports.

Provides utilities to serialize share-of-voice data to flat files
for downstream analysis or archival.
"""

from __future__ import annotations

import csv
import json
from datetime import date
from io import StringIO
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flatten_value(value: object) -> str:
    """Convert a value into a CSV-safe string.

    Nested dicts and lists are JSON-encoded so that no data is lost
    in the flat CSV format.
    """
    if isinstance(value, (dict, list)):
        return json.dumps(value, default=str)
    if value is None:
        return ""
    return str(value)


# ---------------------------------------------------------------------------
# Default path generation
# ---------------------------------------------------------------------------

def get_default_export_path(format: str) -> str:
    """Generate a timestamped default export path.

    Returns a path like ``exports/luminary_report_2026-03-16.csv``.
    The ``exports/`` directory is relative to the current working
    directory.
    """
    today = date.today().isoformat()
    ext = format.lower().strip(".")
    return f"exports/luminary_report_{today}.{ext}"


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def export_csv(data: list[dict], output_path: str) -> str:
    """Write *data* to a CSV file at *output_path*.

    - Automatically collects all unique keys across every row to form
      the header, preserving insertion order from the first row and
      appending any keys only found in later rows.
    - Nested dict/list values are JSON-encoded so no information is
      lost in the flat file.

    Returns the resolved absolute path of the written file.
    """
    if not data:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
        return str(path.resolve())

    # Build ordered header from all rows
    seen: set[str] = set()
    fieldnames: list[str] = []
    for row in data:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in data:
            writer.writerow({k: _flatten_value(v) for k, v in row.items()})

    return str(path.resolve())


# ---------------------------------------------------------------------------
# JSON export
# ---------------------------------------------------------------------------

def export_json(data: list[dict], output_path: str) -> str:
    """Write *data* to a pretty-printed JSON file at *output_path*.

    Returns the resolved absolute path of the written file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as fh:
        json.dump(data, fh, indent=2, default=str)
        fh.write("\n")

    return str(path.resolve())
