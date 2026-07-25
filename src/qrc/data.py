from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EPS = 1e-12
REQUIRED_ARRAYS = {
    "X",
    "X_raw",
    "y_log",
    "y_var",
    "y_cls",
    "target_dates",
    "train_idx",
    "val_idx",
    "test_idx",
    "threshold_log_rv",
    "standardizer_mean",
    "standardizer_std",
}


@dataclass(frozen=True)
class Dataset:
    directory: Path
    manifest: dict[str, Any]
    X: np.ndarray
    X_raw: np.ndarray
    y_log: np.ndarray
    y_var: np.ndarray
    y_cls: np.ndarray
    target_dates: pd.DatetimeIndex
    source_train_idx: np.ndarray
    source_val_idx: np.ndarray
    source_test_idx: np.ndarray
    threshold_log_rv: float
    horizon: int
    B_har: np.ndarray
    B_harq: np.ndarray
    G_gate: np.ndarray
    phase_y: np.ndarray
    daily_log_returns: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=float))
    origin_positions: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    phase_names: tuple[str, ...] = ("calm", "onset", "recovery", "persistent")

    @property
    def n(self) -> int:
        return len(self.y_log)

    @property
    def sequence_length(self) -> int:
        return int(self.X_raw.shape[1])

    @property
    def dataset_id(self) -> str:
        return str(self.manifest.get("dataset_id") or self.directory.name)

    @property
    def content_hash(self) -> str | None:
        value = self.manifest.get("content_hash_sha256")
        return None if value is None else str(value)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_manifest_files(directory: Path, manifest: dict[str, Any]) -> None:
    for name, meta in manifest.get("files", {}).items():
        path = directory / meta["path"]
        if not path.exists():
            raise FileNotFoundError(f"Manifest file is missing: {path}")
        observed = sha256_file(path)
        expected = str(meta["sha256"])
        if observed != expected:
            raise ValueError(f"Hash mismatch for {name}: expected={expected}, observed={observed}")


def _read_target_dates(raw: np.ndarray) -> pd.DatetimeIndex:
    values = raw.astype("U") if raw.dtype.kind == "S" else raw.astype(str)
    return pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))


def _build_origin_features(
    directory: Path,
    target_dates: pd.DatetimeIndex,
    horizon: int,
    threshold_log_rv: float,
    y_cls: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    daily_path = directory / "features_daily.csv"
    daily = pd.read_csv(daily_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    required = {
        "date",
        "log_return",
        "abs_log_return",
        "realized_var_1d",
        "rolling_rv_5",
        "rolling_rv_21",
        "drawdown_63",
    }
    missing = required.difference(daily.columns)
    if missing:
        raise KeyError(f"features_daily.csv is missing columns: {sorted(missing)}")

    r4 = np.square(np.square(daily["log_return"].astype(float)))
    daily["rq_5"] = r4.rolling(5, min_periods=1).mean().clip(lower=EPS)
    daily["rq_21"] = r4.rolling(21, min_periods=1).mean().clip(lower=EPS)
    log_rv = np.log(daily["realized_var_1d"].clip(lower=EPS))
    daily["vov_5"] = log_rv.rolling(5, min_periods=2).std().fillna(0.0)
    daily["vov_21"] = log_rv.rolling(21, min_periods=2).std().fillna(0.0)
    if "parkinson_var_1d" in daily:
        daily["range_ratio"] = np.log(daily["parkinson_var_1d"].clip(lower=EPS)) - log_rv
    else:
        daily["range_ratio"] = 0.0

    positions = pd.Series(np.arange(len(daily)), index=daily["date"]).to_dict()
    try:
        target_pos = np.asarray([positions[date] for date in target_dates], dtype=int)
    except KeyError as exc:
        raise KeyError(f"Target date is absent from features_daily.csv: {exc}") from exc
    origin_pos = target_pos - int(horizon)
    if np.any(origin_pos < 0):
        raise ValueError("An origin position predates the daily feature table")

    origin = daily.iloc[origin_pos].reset_index(drop=True).copy()
    origin["har_d"] = np.log(origin["realized_var_1d"].clip(lower=EPS))
    origin["har_w"] = np.log(origin["rolling_rv_5"].clip(lower=EPS))
    origin["har_m"] = np.log(origin["rolling_rv_21"].clip(lower=EPS))
    origin["log_rq_5"] = np.log(origin["rq_5"].clip(lower=EPS))
    origin["log_rq_21"] = np.log(origin["rq_21"].clip(lower=EPS))
    origin["stress_score"] = origin["log_rq_5"] - origin["log_rq_21"]
    origin["jump_score"] = origin["abs_log_return"] / np.sqrt(origin["rolling_rv_21"].clip(lower=EPS))
    origin["lag_inversion"] = origin["har_d"] - origin["har_m"]
    origin["term_slope"] = origin["har_w"] - origin["har_m"]
    origin["curvature"] = origin["har_d"] - 2 * origin["har_w"] + origin["har_m"]
    origin["drawdown_63"] = origin["drawdown_63"].fillna(0.0)
    origin["range_ratio"] = origin["range_ratio"].replace([np.inf, -np.inf], 0.0).fillna(0.0)

    har_cols = ["har_d", "har_w", "har_m"]
    harq_cols = har_cols + [
        "log_rq_5",
        "log_rq_21",
        "stress_score",
        "jump_score",
        "drawdown_63",
    ]
    gate_cols = harq_cols + [
        "lag_inversion",
        "term_slope",
        "curvature",
        "vov_5",
        "vov_21",
        "range_ratio",
    ]
    B_har = origin[har_cols].to_numpy(float)
    B_harq = origin[harq_cols].to_numpy(float)
    G_gate = origin[gate_cols].to_numpy(float)

    origin_stress = (origin["har_d"].to_numpy() >= threshold_log_rv).astype(int)
    phase_y = np.select(
        [
            (origin_stress == 0) & (y_cls == 0),
            (origin_stress == 0) & (y_cls == 1),
            (origin_stress == 1) & (y_cls == 0),
            (origin_stress == 1) & (y_cls == 1),
        ],
        [0, 1, 2, 3],
    ).astype(int)
    daily_log_returns = daily["log_return"].to_numpy(float)
    return B_har, B_harq, G_gate, phase_y, daily_log_returns, origin_pos


def load_dataset(dataset_dir: str | Path, verify_hashes: bool = True) -> Dataset:
    directory = Path(dataset_dir).expanduser().resolve()
    manifest_path = directory / "manifest.json"
    npz_path = directory / "supervised_windows.npz"
    if not manifest_path.exists():
        candidates = sorted(directory.glob("manifest*.json"))
        if not candidates:
            raise FileNotFoundError(f"No manifest JSON found in {directory}")
        manifest_path = candidates[0]
    if not npz_path.exists():
        raise FileNotFoundError(npz_path)

    manifest = json.loads(manifest_path.read_text())
    if verify_hashes:
        _verify_manifest_files(directory, manifest)

    with np.load(npz_path, allow_pickle=True) as payload:
        missing = REQUIRED_ARRAYS.difference(payload.files)
        if missing:
            raise KeyError(f"supervised_windows.npz is missing arrays: {sorted(missing)}")
        arrays = {name: np.asarray(payload[name]) for name in REQUIRED_ARRAYS}

    X = arrays["X"].astype(float)
    X_raw = arrays["X_raw"].astype(float)
    y_log = arrays["y_log"].astype(float).reshape(-1)
    y_var = arrays["y_var"].astype(float).reshape(-1)
    y_cls = arrays["y_cls"].astype(int).reshape(-1)
    train_idx = arrays["train_idx"].astype(int).reshape(-1)
    val_idx = arrays["val_idx"].astype(int).reshape(-1)
    test_idx = arrays["test_idx"].astype(int).reshape(-1)
    target_dates = _read_target_dates(arrays["target_dates"])
    threshold = float(np.asarray(arrays["threshold_log_rv"]).reshape(-1)[0])

    n = len(y_log)
    if X.shape != X_raw.shape or X.shape[0] != n:
        raise ValueError("X, X_raw, and target lengths are inconsistent")
    if not (len(y_var) == len(y_cls) == len(target_dates) == n):
        raise ValueError("Target arrays have inconsistent lengths")
    if np.any(y_var <= 0):
        raise ValueError("y_var must be strictly positive")
    combined = np.concatenate([train_idx, val_idx, test_idx])
    if not np.array_equal(combined, np.arange(n)):
        raise ValueError("Source split indices must be contiguous and cover the full sample")
    if not target_dates.is_monotonic_increasing:
        raise ValueError("target_dates must be monotonic increasing")

    horizon = int(manifest.get("spec", {}).get("horizon", 5))
    B_har, B_harq, G_gate, phase_y, daily_log_returns, origin_positions = (
        _build_origin_features(directory, target_dates, horizon, threshold, y_cls)
    )
    return Dataset(
        directory=directory,
        manifest=manifest,
        X=X,
        X_raw=X_raw,
        y_log=y_log,
        y_var=y_var,
        y_cls=y_cls,
        target_dates=target_dates,
        source_train_idx=train_idx,
        source_val_idx=val_idx,
        source_test_idx=test_idx,
        threshold_log_rv=threshold,
        horizon=horizon,
        B_har=B_har,
        B_harq=B_harq,
        G_gate=G_gate,
        phase_y=phase_y,
        daily_log_returns=daily_log_returns,
        origin_positions=origin_positions,
    )


