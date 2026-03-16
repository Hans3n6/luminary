"""Local filesystem (and future S3) object store for raw AI responses.

Stores raw engine responses as JSONL files organized by date and engine:

    data/responses/YYYY-MM-DD/{engine}.jsonl
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path


class ObjectStore:
    """Manages raw response storage on the local filesystem.

    Parameters
    ----------
    base_path:
        Root directory for response files.  Defaults to ``data/responses``.
    """

    def __init__(self, base_path: str | Path = "data/responses") -> None:
        self.base_path = Path(base_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _date_dir(self, d: date) -> Path:
        """Return the directory for a given date, e.g. ``base/2026-03-16/``."""
        return self.base_path / d.isoformat()

    def _engine_file(self, engine: str, d: date) -> Path:
        """Return the JSONL file path for an engine on a given date."""
        return self._date_dir(d) / f"{engine}.jsonl"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_response(self, engine: str, data: dict, date: date) -> Path:
        """Append a response dict as a JSON line to the appropriate JSONL file.

        Creates parent directories as needed.

        Parameters
        ----------
        engine:
            Engine identifier (e.g. ``"chatgpt"``, ``"perplexity"``).
        data:
            The raw response payload to store.
        date:
            The date this response was collected.

        Returns
        -------
        Path
            The path to the JSONL file that was written to.
        """
        file_path = self._engine_file(engine, date)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        with open(file_path, "a", encoding="utf-8") as f:
            line = json.dumps(data, default=str, ensure_ascii=False)
            f.write(line + "\n")

        return file_path

    def load_responses(self, engine: str, date: date) -> list[dict]:
        """Read all response dicts from a JSONL file for the given engine and date.

        Returns an empty list if the file does not exist.
        """
        file_path = self._engine_file(engine, date)
        if not file_path.exists():
            return []

        responses: list[dict] = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    responses.append(json.loads(line))
        return responses

    def list_dates(self) -> list[date]:
        """Return a sorted list of dates that have stored responses.

        Scans subdirectories of ``base_path`` whose names parse as
        ISO-format dates (``YYYY-MM-DD``).
        """
        if not self.base_path.exists():
            return []

        dates: list[date] = []
        for child in self.base_path.iterdir():
            if child.is_dir():
                try:
                    dates.append(date.fromisoformat(child.name))
                except ValueError:
                    # Skip directories that don't match date format
                    continue

        dates.sort()
        return dates
