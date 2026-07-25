"""Small, explicit IO helpers used by runners and the unchanged downloader."""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_dir(path: os.PathLike[str] | str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


from collections.abc import Mapping
from pathlib import Path
from typing import Any

import math

def clean_json(value: Any, _seen: set[int] | None = None) -> Any:
    if _seen is None:
        _seen = set()

    if isinstance(value, np.ndarray):
        return clean_json(value.tolist(), _seen)

    if isinstance(value, np.generic):
        return clean_json(value.item(), _seen)

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value

    if isinstance(value, Mapping):
        object_id = id(value)
        if object_id in _seen:
            return None

        _seen.add(object_id)
        try:
            return {
                str(key): clean_json(item, _seen)
                for key, item in value.items()
            }
        finally:
            _seen.remove(object_id)

    if isinstance(value, (list, tuple, set)):
        object_id = id(value)
        if object_id in _seen:
            return None

        _seen.add(object_id)
        try:
            return [clean_json(item, _seen) for item in value]
        finally:
            _seen.remove(object_id)

    return value


def save_json(path: os.PathLike[str] | str, payload: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(clean_json(dict(payload)), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_npz(path: os.PathLike[str] | str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as archive:
        return {key: archive[key] for key in archive.files}


def write_csv(path: os.PathLike[str] | str, rows: Sequence[Mapping[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(str(key))
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: clean_json(row.get(key, "")) for key in keys})




