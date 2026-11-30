"""JSONL trace and metric writers for Quest reference traces."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


class JsonlWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("w", encoding="utf-8")

    def write(self, row: Dict[str, object]) -> None:
        self.handle.write(json.dumps(row, sort_keys=True) + "\n")

    def close(self) -> None:
        self.handle.close()


def write_json(path: str | Path, payload: Dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, object]]) -> None:
    writer = JsonlWriter(path)
    try:
        for row in rows:
            writer.write(row)
    finally:
        writer.close()


def write_csv(path: str | Path, rows: List[Dict[str, object]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row}) if rows else ["metric", "value"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
