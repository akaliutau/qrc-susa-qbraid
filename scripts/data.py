"""Leakage-safe supervised-window construction and cached dataset loading."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

REQUIRED_ARRAYS = {
    "X",
    "y_log",
    "y_var",
    "y_cls",
    "train_idx",
    "val_idx",
    "test_idx",
}


@dataclass(frozen=True)
class DataConfig:
    seed: int = 42
    source: str = "csv"
    symbol: str = "SPY"
    start: str = "2010-01-01"
    end: str = ""
    csv_path: str = ""
    date_column: str = "Date"
    price_column: str = "Close"
    return_column: str = ""
    rv_column: str = ""
    n_days: int = 1200
    sequence_length: int = 12
    horizon: int = 5
    rv_window: int = 3
    val_size: float = 0.20
    test_size: float = 0.25
    regime_quantile: float = 0.70
    require_real: bool = True


def supervised_from_market(market: Mapping[str, Any], cfg: DataConfig) -> dict[str, Any]:
    """Create chronological, train-standardized volatility windows.

    This keeps the original target/split algorithm used by the downloader.
    """

    returns = np.nan_to_num(np.asarray(market["returns"], dtype=float), nan=0.0)
    rv = market.get("rv")
    rv = returns**2 if rv is None else np.asarray(rv, dtype=float)
    rv = np.maximum(np.nan_to_num(rv, nan=0.0), 1e-12)
    if cfg.rv_window > 1:
        rv = np.convolve(rv, np.ones(cfg.rv_window) / cfg.rv_window, mode="same")
    log_rv = np.log(np.maximum(rv, 1e-12))

    length, horizon = cfg.sequence_length, cfg.horizon
    X_raw: list[np.ndarray] = []
    y_log: list[float] = []
    y_var: list[float] = []
    target_positions: list[int] = []
    for end in range(length, len(rv) - horizon + 1):
        future = rv[end : end + horizon]
        target_var = float(np.mean(future))
        X_raw.append(log_rv[end - length : end])
        y_var.append(target_var)
        y_log.append(float(np.log(max(target_var, 1e-12))))
        target_positions.append(end + horizon - 1)

    X_raw_array = np.asarray(X_raw, dtype=float)
    y_log_array = np.asarray(y_log, dtype=float)
    y_var_array = np.asarray(y_var, dtype=float)
    n_rows = len(X_raw_array)
    n_test = max(1, int(round(n_rows * cfg.test_size)))
    n_val = max(1, int(round((n_rows - n_test) * cfg.val_size)))
    n_train = n_rows - n_test - n_val
    if n_train <= 20:
        raise ValueError(f"not enough windows after split: n={n_rows}")

    train_idx = np.arange(0, n_train)
    val_idx = np.arange(n_train, n_train + n_val)
    test_idx = np.arange(n_train + n_val, n_rows)
    mean = float(X_raw_array[train_idx].mean())
    std = float(X_raw_array[train_idx].std() + 1e-12)
    X = np.clip((X_raw_array - mean) / std, -5.0, 5.0)
    threshold = float(np.quantile(y_log_array[train_idx], cfg.regime_quantile))
    y_cls = (y_log_array >= threshold).astype(int)

    dates = np.asarray(market["dates"], dtype=object)
    pos = np.asarray(target_positions, dtype=int)
    target_dates = dates[pos] if len(dates) > int(pos.max()) else pos.astype(object)
    return {
        "X": X,
        "X_raw": X_raw_array,
        "y_log": y_log_array,
        "y_var": y_var_array,
        "y_cls": y_cls,
        "target_dates": target_dates,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "threshold_log_rv": threshold,
        "standardizer_mean": mean,
        "standardizer_std": std,
    }


def capped_indices(data: Mapping[str, np.ndarray], split: str, cap: int = 0) -> np.ndarray:
    idx = np.asarray(data[f"{split}_idx"], dtype=int)
    return idx[:cap] if cap > 0 else idx


@dataclass(frozen=True)
class DateRangeSpec:
    """A contiguous supervised-window range identified by target date and length.

    The date refers to ``target_dates`` in ``supervised_windows.npz`` (the end
    of the forecast horizon), not the first date in the input sequence.
    """

    start_date: str
    length: int

    @classmethod
    def parse(cls, value: "str | DateRangeSpec") -> "DateRangeSpec":
        if isinstance(value, cls):
            return value
        text = str(value).strip()
        if not text:
            raise ValueError("range must be START_DATE,LENGTH")
        try:
            start, length_text = [part.strip() for part in text.rsplit(",", 1)]
        except ValueError as exc:
            raise ValueError(f"invalid range {value!r}; expected START_DATE,LENGTH") from exc
        if not start:
            raise ValueError("range start date must not be empty")
        try:
            length = int(length_text)
        except ValueError as exc:
            raise ValueError(f"invalid range length {length_text!r}") from exc
        if length <= 0:
            raise ValueError("range length must be positive")
        return cls(start_date=start, length=length)


@dataclass(frozen=True)
class SplitSelection:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    custom_ranges: bool
    metadata: dict[str, Any]


def _target_date_text(value: Any) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, np.datetime64):
        return str(np.datetime_as_string(value, unit="D"))
    text = str(value)
    return text[:10] if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-" else text


def _range_indices(data: Mapping[str, np.ndarray], spec: DateRangeSpec, split_name: str) -> np.ndarray:
    dates = np.asarray(data["target_dates"])
    normalized = np.asarray([_target_date_text(value) for value in dates], dtype=object)
    matches = np.flatnonzero(normalized == spec.start_date)
    if len(matches) != 1:
        if len(matches) > 1:
            raise ValueError(f"{split_name} start date {spec.start_date!r} is not unique")
        sorted_dates = sorted(set(str(value) for value in normalized))
        before = max((value for value in sorted_dates if value < spec.start_date), default=None)
        after = min((value for value in sorted_dates if value > spec.start_date), default=None)
        hint = f"; nearest dates are before={before!r}, after={after!r}"
        raise ValueError(f"{split_name} start date {spec.start_date!r} was not found in target_dates{hint}")
    start = int(matches[0])
    stop = start + spec.length
    if stop > len(dates):
        raise ValueError(
            f"{split_name} range {spec.start_date},{spec.length} ends at window {stop - 1}, "
            f"but the dataset has only {len(dates)} windows"
        )
    return np.arange(start, stop, dtype=int)


def _range_metadata(data: Mapping[str, np.ndarray], idx: np.ndarray) -> dict[str, Any]:
    dates = np.asarray(data["target_dates"])
    return {
        "start_index": int(idx[0]),
        "end_index": int(idx[-1]),
        "length": int(len(idx)),
        "start_date": _target_date_text(dates[int(idx[0])]),
        "end_date": _target_date_text(dates[int(idx[-1])]),
    }


