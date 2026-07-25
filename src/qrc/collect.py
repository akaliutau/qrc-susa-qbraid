from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _get(payload: dict[str, Any], *path: str, default: Any = None) -> Any:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def collect_results(runs_dir: str | Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(runs_dir).expanduser().resolve().rglob("result.json")):
        payload = json.loads(path.read_text())
        row = {
            "run_id": payload.get("run_id"),
            "status": payload.get("status"),
            "result_path": str(path),
            "dataset_id": _get(payload, "dataset", "dataset_id"),
            "content_hash_sha256": _get(payload, "dataset", "content_hash_sha256"),
            "symbol": _get(payload, "dataset", "symbol"),
            "model": _get(payload, "experiment", "model"),
            "fold": _get(payload, "experiment", "fold"),
            "selected_config": json.dumps(
                _get(payload, "experiment", "selected_config", default={}), sort_keys=True
            ),
            "train_n": _get(payload, "split", "train_n"),
            "validation_n": _get(payload, "split", "validation_n"),
            "test_n": _get(payload, "split", "test_n"),
            "wall_seconds": _get(payload, "runtime", "wall_seconds"),
            "fit_seconds": _get(payload, "runtime", "fit_seconds"),
            "feature_seconds": _get(payload, "runtime", "feature_seconds"),
            "feature_dim": _get(payload, "runtime", "feature_dim"),
        }
        for prefix, metrics_path in [
            ("val", ("validation_metrics",)),
            ("test", ("test_metrics",)),
            ("anchor", ("anchor_test_metrics",)),
            ("inference", ("inference_vs_ar_ridge",)),
        ]:
            metrics = _get(payload, *metrics_path, default={}) or {}
            for key, value in metrics.items():
                row[f"{prefix}_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


