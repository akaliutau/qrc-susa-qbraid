"""Versioned financial dataset generation for Phase 3 benchmark runs.

This module is intentionally separate from the training/evaluation pipeline.  It
creates stable, auditable market datasets that can later be consumed by Stage 1
or stronger baseline scripts without relying on live downloads during judging.

Design goals
------------
* deterministic canonical CSV output;
* explicit source, date range, symbol, split, and target metadata;
* leakage-safe supervised windows compatible with ``phase2_epsqrc.data``;
* file hashes and a collection lock file for reproducibility;
* generated README files documenting schema and reconstruction commands.

Only the Python standard library and NumPy are required.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence

import numpy as np

from .data import DataConfig, supervised_from_market
from .utils import ensure_dir, save_json, write_csv


SCHEMA_VERSION = "finance-dataset-schema-v1"
DEFAULT_PHASE3_END = "2026-07-01"
DEFAULT_EQUITY_SYMBOLS = ("SPY", "QQQ", "IWM", "AAPL", "MSFT", "JPM", "NVDA")


@dataclass(frozen=True)
class FinancialDatasetSpec:
    """Immutable recipe for one versioned financial benchmark dataset."""

    dataset_id: str
    symbol: str
    source: str = "stooq"  # stooq | yahoo | csv | synthetic
    start: str = "2010-01-01"
    end: str = DEFAULT_PHASE3_END
    sequence_length: int = 12
    horizon: int = 5
    rv_window: int = 3
    regime_quantile: float = 0.70
    val_size: float = 0.20
    test_size: float = 0.25
    seed: int = 42
    csv_path: str = ""
    date_column: str = "Date"
    price_column: str = "Close"
    return_column: str = ""
    rv_column: str = ""
    notes: str = ""

    def normalized(self) -> "FinancialDatasetSpec":
        source = self.source.lower().strip()
        if source not in {"stooq", "yahoo", "csv", "synthetic"}:
            raise ValueError(f"unsupported source={self.source!r}; expected stooq|yahoo|csv|synthetic")
        dataset_id = slugify(self.dataset_id or f"{self.symbol}-{source}-{self.start}-{self.end}")
        symbol = self.symbol.strip().upper()
        if not symbol:
            raise ValueError("symbol is required")
        if self.sequence_length <= 1:
            raise ValueError("sequence_length must be > 1")
        if self.horizon <= 0:
            raise ValueError("horizon must be > 0")
        if not (0.0 < self.regime_quantile < 1.0):
            raise ValueError("regime_quantile must be in (0, 1)")
        return replace(self, dataset_id=dataset_id, symbol=symbol, source=source)


# ---------------------------------------------------------------------------
# Small deterministic helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def slugify(value: str) -> str:
    out = []
    for ch in value.lower().strip():
        if ch.isalnum():
            out.append(ch)
        elif ch in {"-", "_", "."}:
            out.append("-")
        else:
            out.append("-")
    slug = "".join(out).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug or "dataset"


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: os.PathLike[str] | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_text(path: os.PathLike[str] | str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")


def parse_float(value: Any) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().replace(",", "")
    if s in {"", "null", "None", "nan", "NaN"}:
        return float("nan")
    return float(s)


def parse_int_or_blank(value: Any) -> int | str:
    x = parse_float(value)
    return "" if not math.isfinite(x) else int(round(x))


def date_to_epoch(date_str: str) -> int:
    if not date_str:
        return int(time.time())
    return int(datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc).timestamp())


# ---------------------------------------------------------------------------
# Downloaders / loaders
# ---------------------------------------------------------------------------


def stooq_symbol(symbol: str) -> str:
    """Map common market symbols to Stooq's daily-download notation."""
    raw = symbol.strip().lower()
    aliases = {
        "^vix": "vix",
        "vix": "vix",
        "^gspc": "^spx",
        "spx": "^spx",
        "sp500": "^spx",
        "dji": "^dji",
        "^dji": "^dji",
        "ndx": "^ndx",
        "^ndx": "^ndx",
    }
    if raw in aliases:
        return aliases[raw]
    # Stooq uses .us for most US equities and ETFs.  Keep explicit suffixes.
    if "." not in raw and raw.replace("-", "").isalpha():
        return f"{raw}.us"
    return raw.replace("-", ".")


def download_stooq_ohlcv(symbol: str, start: str, end: str, timeout: int = 30) -> List[Dict[str, Any]]:
    query_symbol = stooq_symbol(symbol)
    url = "https://stooq.com/q/d/l/?" + urllib.parse.urlencode({"s": query_symbol, "i": "d"})
    req = urllib.request.Request(url, headers={"User-Agent": "EPS-QRC dataset builder/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        text = response.read().decode("utf-8-sig")

    rows = list(csv.DictReader(text.splitlines()))
    if not rows or "Date" not in rows[0] or "Close" not in rows[0]:
        raise RuntimeError(f"Stooq returned no OHLCV rows for {symbol!r} as {query_symbol!r}")

    out: List[Dict[str, Any]] = []
    for row in rows:
        date = row.get("Date", "")
        if start and date < start:
            continue
        if end and date > end:
            continue
        out.append(
            {
                "date": date,
                "symbol": symbol.upper(),
                "open": parse_float(row.get("Open")),
                "high": parse_float(row.get("High")),
                "low": parse_float(row.get("Low")),
                "close": parse_float(row.get("Close")),
                "adjusted_close": "",
                "volume": parse_int_or_blank(row.get("Volume")),
                "source": "stooq",
                "source_symbol": query_symbol,
            }
        )
    return canonical_ohlcv_rows(out)


def download_yahoo_ohlcv(symbol: str, start: str, end: str, timeout: int = 30) -> List[Dict[str, Any]]:
    p1, p2 = date_to_epoch(start), date_to_epoch(end)
    query = urllib.parse.urlencode(
        {
            "period1": p1,
            "period2": p2,
            "interval": "1d",
            "events": "history",
            "includeAdjustedClose": "true",
        }
    )
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "EPS-QRC dataset builder/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    result = payload.get("chart", {}).get("result") or []
    if not result:
        error = payload.get("chart", {}).get("error")
        raise RuntimeError(f"Yahoo returned no chart rows for {symbol!r}: {error}")
    result0 = result[0]
    timestamps = result0.get("timestamp") or []
    quote = (result0.get("indicators", {}).get("quote") or [{}])[0]
    adj = (result0.get("indicators", {}).get("adjclose") or [{}])[0].get("adjclose") or []
    out: List[Dict[str, Any]] = []
    for i, ts in enumerate(timestamps):
        date = datetime.utcfromtimestamp(int(ts)).strftime("%Y-%m-%d")
        row = {
            "date": date,
            "symbol": symbol.upper(),
            "open": parse_float((quote.get("open") or [None] * len(timestamps))[i]),
            "high": parse_float((quote.get("high") or [None] * len(timestamps))[i]),
            "low": parse_float((quote.get("low") or [None] * len(timestamps))[i]),
            "close": parse_float((quote.get("close") or [None] * len(timestamps))[i]),
            "adjusted_close": parse_float(adj[i]) if i < len(adj) else "",
            "volume": parse_int_or_blank((quote.get("volume") or [None] * len(timestamps))[i]),
            "source": "yahoo",
            "source_symbol": symbol.upper(),
        }
        out.append(row)
    return canonical_ohlcv_rows(out)


def load_ohlcv_csv(path: os.PathLike[str] | str, symbol: str, spec: FinancialDatasetSpec) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    out: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        date = row.get(spec.date_column) or row.get(spec.date_column.lower()) or str(i)
        close = parse_float(row.get(spec.price_column) or row.get(spec.price_column.lower()))
        out.append(
            {
                "date": str(date)[:10],
                "symbol": symbol.upper(),
                "open": parse_float(row.get("Open") or row.get("open") or close),
                "high": parse_float(row.get("High") or row.get("high") or close),
                "low": parse_float(row.get("Low") or row.get("low") or close),
                "close": close,
                "adjusted_close": parse_float(row.get("Adj Close") or row.get("adjusted_close")) if ("Adj Close" in row or "adjusted_close" in row) else "",
                "volume": parse_int_or_blank(row.get("Volume") or row.get("volume")),
                "source": "csv",
                "source_symbol": symbol.upper(),
            }
        )
    if spec.start:
        out = [r for r in out if str(r["date"]) >= spec.start]
    if spec.end:
        out = [r for r in out if str(r["date"]) <= spec.end]
    return canonical_ohlcv_rows(out)


def synthetic_ohlcv(symbol: str, start: str, end: str, seed: int) -> List[Dict[str, Any]]:
    """Deterministic synthetic OHLCV data for offline tests only."""
    rng = np.random.default_rng(seed)
    start_dt = datetime.fromisoformat(start or "2010-01-01")
    end_dt = datetime.fromisoformat(end) if end else datetime.fromordinal(start_dt.toordinal() + 1800)
    n_days = max(120, end_dt.toordinal() - start_dt.toordinal() + 1)
    price = 100.0
    rows: List[Dict[str, Any]] = []
    # Calendar-day stepping is acceptable for tests; real benchmarks use downloads.
    for i in range(n_days):
        date = (start_dt.toordinal() + i)
        dt = datetime.fromordinal(date)
        if dt.weekday() >= 5:
            continue
        shock = float(rng.normal(0.0004, 0.012))
        open_ = price
        close = max(1e-6, open_ * math.exp(shock))
        spread = abs(float(rng.normal(0.0, 0.008)))
        high = max(open_, close) * (1.0 + spread)
        low = min(open_, close) * max(1e-6, 1.0 - spread)
        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "symbol": symbol.upper(),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "adjusted_close": close,
                "volume": int(rng.integers(1_000_000, 10_000_000)),
                "source": "synthetic",
                "source_symbol": symbol.upper(),
            }
        )
        price = close
    return canonical_ohlcv_rows(rows)


def canonical_ohlcv_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_date: MutableMapping[str, Dict[str, Any]] = {}
    for row in rows:
        date = str(row.get("date", ""))[:10]
        close = parse_float(row.get("close"))
        if not date or not math.isfinite(close) or close <= 0:
            continue
        canonical = {
            "date": date,
            "symbol": str(row.get("symbol", "")).upper(),
            "open": parse_float(row.get("open")),
            "high": parse_float(row.get("high")),
            "low": parse_float(row.get("low")),
            "close": close,
            "adjusted_close": row.get("adjusted_close", ""),
            "volume": row.get("volume", ""),
            "source": str(row.get("source", "")),
            "source_symbol": str(row.get("source_symbol", row.get("symbol", ""))),
        }
        # Later rows with the same date replace earlier rows; source downloads are already sorted.
        by_date[date] = canonical
    out = [by_date[k] for k in sorted(by_date)]
    if len(out) < 50:
        raise ValueError(f"too few valid OHLCV rows after filtering: {len(out)}")
    return out


# ---------------------------------------------------------------------------
# Feature and supervised dataset construction
# ---------------------------------------------------------------------------


def ohlcv_to_market(rows: Sequence[Mapping[str, Any]], source: str) -> Dict[str, Any]:
    dates = [str(r["date"]) for r in rows]
    close = np.asarray([parse_float(r["close"]) for r in rows], dtype=float)
    returns = np.diff(np.log(np.maximum(close, 1e-12)), prepend=np.log(max(close[0], 1e-12)))
    return {"dates": dates, "prices": close, "returns": returns, "rv": None, "source": source}


def enrich_daily_features(rows: Sequence[Mapping[str, Any]], rv_window: int = 3) -> List[Dict[str, Any]]:
    close = np.asarray([parse_float(r["close"]) for r in rows], dtype=float)
    high = np.asarray([parse_float(r["high"]) for r in rows], dtype=float)
    low = np.asarray([parse_float(r["low"]) for r in rows], dtype=float)
    open_ = np.asarray([parse_float(r["open"]) for r in rows], dtype=float)
    log_return = np.diff(np.log(np.maximum(close, 1e-12)), prepend=np.log(max(close[0], 1e-12)))
    sq_return = log_return**2
    rolling_rv = rolling_mean(sq_return, rv_window)
    rolling_rv_5 = rolling_mean(sq_return, 5)
    rolling_rv_21 = rolling_mean(sq_return, 21)
    rolling_abs_ret_5 = rolling_mean(np.abs(log_return), 5)
    rolling_ret_5 = rolling_mean(log_return, 5)
    drawdown_63 = rolling_drawdown(close, 63)
    parkinson = (np.log(np.maximum(high, 1e-12) / np.maximum(low, 1e-12)) ** 2) / (4.0 * math.log(2.0))
    # Garman-Klass daily variance estimator; clipped because bad OHLC rows can make it negative.
    gk = 0.5 * (np.log(np.maximum(high, 1e-12) / np.maximum(low, 1e-12)) ** 2) - (2.0 * math.log(2.0) - 1.0) * (
        np.log(np.maximum(close, 1e-12) / np.maximum(open_, 1e-12)) ** 2
    )
    gk = np.maximum(np.nan_to_num(gk, nan=0.0), 0.0)

    out: List[Dict[str, Any]] = []
    for i, r in enumerate(rows):
        out.append(
            {
                **dict(r),
                "log_return": float(log_return[i]),
                "abs_log_return": float(abs(log_return[i])),
                "squared_log_return": float(sq_return[i]),
                "realized_var_1d": float(max(sq_return[i], 1e-12)),
                "realized_vol_1d": float(math.sqrt(max(sq_return[i], 1e-12))),
                "rolling_rv": float(max(rolling_rv[i], 1e-12)),
                "rolling_rv_5": float(max(rolling_rv_5[i], 1e-12)),
                "rolling_rv_21": float(max(rolling_rv_21[i], 1e-12)),
                "rolling_abs_return_5": float(rolling_abs_ret_5[i]),
                "rolling_return_5": float(rolling_ret_5[i]),
                "drawdown_63": float(drawdown_63[i]),
                "parkinson_var_1d": float(max(parkinson[i], 1e-12)),
                "garman_klass_var_1d": float(max(gk[i], 1e-12)),
            }
        )
    return out


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return np.asarray(x, dtype=float)
    out = np.empty_like(x, dtype=float)
    csum = np.cumsum(np.insert(np.asarray(x, dtype=float), 0, 0.0))
    for i in range(len(x)):
        start = max(0, i - window + 1)
        out[i] = (csum[i + 1] - csum[start]) / (i - start + 1)
    return out


def rolling_drawdown(close: np.ndarray, window: int) -> np.ndarray:
    out = np.zeros_like(close, dtype=float)
    for i in range(len(close)):
        start = max(0, i - window + 1)
        peak = float(np.max(close[start : i + 1]))
        out[i] = float(close[i] / peak - 1.0) if peak > 0 else 0.0
    return out


def supervised_summary(data: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    return {
        "n_windows": int(len(data["X"])),
        "x_shape": list(data["X"].shape),
        "split_sizes": {k: int(len(data[f"{k}_idx"])) for k in ("train", "val", "test")},
        "class_balance": {k: float(np.mean(data["y_cls"][data[f"{k}_idx"]])) for k in ("train", "val", "test")},
        "threshold_log_rv": float(data["threshold_log_rv"]),
        "target_date_first": str(data["target_dates"][0]) if len(data["target_dates"]) else "",
        "target_date_last": str(data["target_dates"][-1]) if len(data["target_dates"]) else "",
    }


# ---------------------------------------------------------------------------
# Build artifacts
# ---------------------------------------------------------------------------


def load_rows_for_spec(spec: FinancialDatasetSpec) -> List[Dict[str, Any]]:
    spec = spec.normalized()
    if spec.source == "stooq":
        return download_stooq_ohlcv(spec.symbol, spec.start, spec.end)
    if spec.source == "yahoo":
        return download_yahoo_ohlcv(spec.symbol, spec.start, spec.end)
    if spec.source == "csv":
        if not spec.csv_path:
            raise ValueError("csv_path is required when source='csv'")
        return load_ohlcv_csv(spec.csv_path, spec.symbol, spec)
    if spec.source == "synthetic":
        return synthetic_ohlcv(spec.symbol, spec.start, spec.end, seed=spec.seed)
    raise AssertionError(spec.source)


def data_config_from_spec(spec: FinancialDatasetSpec) -> DataConfig:
    return DataConfig(
        seed=spec.seed,
        source="csv",
        symbol=spec.symbol,
        start=spec.start,
        end=spec.end,
        csv_path="",
        date_column=spec.date_column,
        price_column=spec.price_column,
        return_column=spec.return_column,
        rv_column=spec.rv_column,
        n_days=0,
        sequence_length=spec.sequence_length,
        horizon=spec.horizon,
        rv_window=spec.rv_window,
        val_size=spec.val_size,
        test_size=spec.test_size,
        regime_quantile=spec.regime_quantile,
        require_real=(spec.source != "synthetic"),
    )


def build_dataset(spec: FinancialDatasetSpec, out_root: os.PathLike[str] | str, overwrite: bool = False) -> Dict[str, Any]:
    """Build one versioned dataset directory and return its manifest."""
    spec = spec.normalized()
    out_root = ensure_dir(out_root)
    dataset_dir = out_root / spec.dataset_id
    if dataset_dir.exists() and any(dataset_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"dataset directory already exists: {dataset_dir}; pass overwrite=True to replace files")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows_for_spec(spec)
    feature_rows = enrich_daily_features(rows, rv_window=spec.rv_window)
    market = ohlcv_to_market(rows, source=spec.source)
    cfg = data_config_from_spec(spec)
    supervised = supervised_from_market(market, cfg)

    raw_path = dataset_dir / "raw_ohlcv.csv"
    feature_path = dataset_dir / "features_daily.csv"
    npz_path = dataset_dir / "supervised_windows.npz"
    write_csv(raw_path, rows)
    write_csv(feature_path, feature_rows)
    np.savez_compressed(npz_path, **supervised)

    spec_hash = sha256_bytes(canonical_json_bytes(asdict(spec)))
    file_hashes = {
        "raw_ohlcv.csv": sha256_file(raw_path),
        "features_daily.csv": sha256_file(feature_path),
        "supervised_windows.npz": sha256_file(npz_path),
    }
    content_hash = sha256_bytes(canonical_json_bytes({"spec": asdict(spec), "files": file_hashes, "schema": SCHEMA_VERSION}))
    version = f"v1-{content_hash[:12]}"
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": spec.dataset_id,
        "version": version,
        "content_hash_sha256": content_hash,
        "spec_hash_sha256": spec_hash,
        "generated_at_utc": utc_now_iso(),
        "spec": asdict(spec),
        "source": {
            "name": spec.source,
            "symbol": spec.symbol,
            "start": spec.start,
            "end": spec.end,
            "n_raw_rows": len(rows),
            "date_first": rows[0]["date"],
            "date_last": rows[-1]["date"],
        },
        "supervised": supervised_summary(supervised),
        "files": {
            name: {"path": name, "sha256": digest}
            for name, digest in sorted(file_hashes.items())
        },
        "schemas": schema_documentation(),
        "environment": environment(),
        "reproducibility": {
            "command_template": (
                "python dataset-cli.py "
                f"--out-dir {out_root.as_posix()} --source {spec.source} --symbols {spec.symbol} "
                f"--start {spec.start} --end {spec.end} --sequence-length {spec.sequence_length} "
                f"--horizon {spec.horizon} --rv-window {spec.rv_window} --regime-quantile {spec.regime_quantile}"
            ),
            "leakage_policy": "Targets and stress labels use only future returns after each input window; splits are chronological and standardization is fitted on train windows only.",
        },
    }
    # Keep hashes non-circular: manifest.json and README.md are generated control
    # files, while `files` pins the data artifacts used for benchmarking.
    manifest_path = dataset_dir / "manifest.json"
    save_json(manifest_path, manifest)
    write_text(dataset_dir / "README.md", render_dataset_readme(manifest))
    return manifest


def environment() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }


def schema_documentation() -> Dict[str, Any]:
    return {
        "raw_ohlcv.csv": {
            "primary_key": ["symbol", "date"],
            "columns": {
                "date": "ISO-8601 trading date in UTC/exchange-close convention as provided by source.",
                "symbol": "Canonical requested ticker/symbol.",
                "open": "Daily open price; source-adjusted only if source itself serves adjusted OHLC.",
                "high": "Daily high price.",
                "low": "Daily low price.",
                "close": "Daily close price used for log returns and realized-variance targets.",
                "adjusted_close": "Adjusted close when available; blank for sources that do not provide it.",
                "volume": "Daily volume when available.",
                "source": "Data provider used to create this row.",
                "source_symbol": "Provider-specific symbol actually queried.",
            },
        },
        "features_daily.csv": {
            "columns_added_to_raw": {
                "log_return": "log(close_t / close_{t-1}); first row is 0.",
                "abs_log_return": "Absolute daily log return.",
                "squared_log_return": "Daily squared log return.",
                "realized_var_1d": "max(squared_log_return, 1e-12).",
                "realized_vol_1d": "sqrt(realized_var_1d).",
                "rolling_rv": "Trailing mean of squared log return using the configured rv_window.",
                "rolling_rv_5": "Trailing 5-observation realized variance proxy.",
                "rolling_rv_21": "Trailing 21-observation realized variance proxy.",
                "rolling_abs_return_5": "Trailing 5-observation mean absolute return.",
                "rolling_return_5": "Trailing 5-observation mean log return.",
                "drawdown_63": "Current close divided by trailing 63-observation peak minus one.",
                "parkinson_var_1d": "Daily Parkinson high-low variance estimator.",
                "garman_klass_var_1d": "Daily Garman-Klass OHLC variance estimator clipped at zero.",
            }
        },
        "supervised_windows.npz": {
            "arrays": {
                "X": "Train-standardized, clipped input windows of log realized variance, shape=(n_windows, sequence_length).",
                "X_raw": "Unstandardized input windows of log realized variance.",
                "y_log": "Log of the mean future realized variance over the forecast horizon.",
                "y_var": "Mean future realized variance over the forecast horizon.",
                "y_cls": "Stress-regime label: y_log >= train-only regime_quantile threshold.",
                "target_dates": "Date at the end of each forecast horizon.",
                "train_idx": "Chronological train-window indices.",
                "val_idx": "Chronological validation-window indices.",
                "test_idx": "Chronological test-window indices.",
                "threshold_log_rv": "Train-only stress threshold used to create y_cls.",
                "standardizer_mean": "Mean fitted on train X_raw only.",
                "standardizer_std": "Std fitted on train X_raw only.",
            }
        },
    }


def render_dataset_readme(manifest: Mapping[str, Any]) -> str:
    spec = manifest["spec"]
    source = manifest["source"]
    sup = manifest["supervised"]
    file_rows = "\n".join(
        f"| `{name}` | `{info['sha256']}` |" for name, info in sorted(manifest["files"].items())
    )
    raw_cols = manifest["schemas"]["raw_ohlcv.csv"]["columns"]
    raw_schema_rows = "\n".join(f"| `{col}` | {desc} |" for col, desc in raw_cols.items())
    feature_cols = manifest["schemas"]["features_daily.csv"]["columns_added_to_raw"]
    feature_schema_rows = "\n".join(f"| `{col}` | {desc} |" for col, desc in feature_cols.items())
    npz_cols = manifest["schemas"]["supervised_windows.npz"]["arrays"]
    npz_schema_rows = "\n".join(f"| `{col}` | {desc} |" for col, desc in npz_cols.items())
    return f"""# Dataset `{manifest['dataset_id']}`

This directory is an auditable, versioned EPS-QRC Phase 3 financial benchmark dataset.
It is generated, not hand-edited.  Keep `manifest.json` with the files when sharing or
caching results.

## Identity

| Field | Value |
|---|---:|
| Dataset ID | `{manifest['dataset_id']}` |
| Version | `{manifest['version']}` |
| Schema version | `{manifest['schema_version']}` |
| Content hash | `{manifest['content_hash_sha256']}` |
| Source | `{source['name']}` |
| Symbol | `{source['symbol']}` |
| Date range | `{source['date_first']}` to `{source['date_last']}` |
| Raw rows | {source['n_raw_rows']} |
| Supervised windows | {sup['n_windows']} |
| X shape | `{sup['x_shape']}` |
| Train / val / test | {sup['split_sizes']['train']} / {sup['split_sizes']['val']} / {sup['split_sizes']['test']} |
| Stress threshold, log-RV | {sup['threshold_log_rv']:.8g} |

## Reproduce

```bash
{manifest['reproducibility']['command_template']}
```

For publication or judging, pin the generated dataset by its `content_hash_sha256`,
not by file modification time.

## Leakage policy

{manifest['reproducibility']['leakage_policy']}

## Files and hashes

| File | SHA-256 |
|---|---|
{file_rows}

## `raw_ohlcv.csv` schema

| Column | Meaning |
|---|---|
{raw_schema_rows}

## `features_daily.csv` added feature schema

| Column | Meaning |
|---|---|
{feature_schema_rows}

## `supervised_windows.npz` schema

| Array | Meaning |
|---|---|
{npz_schema_rows}

## Notes

- `close` is the canonical price used for return and target construction.
- The default Phase 3 finance preset uses public equity/ETF symbols.
- This dataset is a research artifact for benchmarking volatility forecasting and stress-regime detection.
- User notes from spec: {spec.get('notes') or 'none'}
"""


def update_collection_lock(out_root: os.PathLike[str] | str, manifests: Sequence[Mapping[str, Any]]) -> Path:
    out_root = ensure_dir(out_root)
    lock_path = out_root / "DATASET_LOCK.json"
    existing: Dict[str, Any] = {"schema_version": SCHEMA_VERSION, "datasets": {}}
    if lock_path.exists():
        try:
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {"schema_version": SCHEMA_VERSION, "datasets": {}}
    datasets = dict(existing.get("datasets", {}))
    for manifest in manifests:
        datasets[str(manifest["dataset_id"])] = {
            "version": manifest["version"],
            "content_hash_sha256": manifest["content_hash_sha256"],
            "source": manifest["source"],
            "supervised": manifest["supervised"],
            "manifest_path": f"{manifest['dataset_id']}/manifest.json",
        }
    lock = {"schema_version": SCHEMA_VERSION, "updated_at_utc": utc_now_iso(), "datasets": dict(sorted(datasets.items()))}
    save_json(lock_path, lock)
    write_text(out_root / "README.md", render_collection_readme(lock))
    return lock_path


def render_collection_readme(lock: Mapping[str, Any]) -> str:
    rows = []
    for dataset_id, item in lock.get("datasets", {}).items():
        src = item["source"]
        sup = item["supervised"]
        rows.append(
            f"| `{dataset_id}` | `{item['version']}` | `{src['symbol']}` | `{src['date_first']}`–`{src['date_last']}` | {sup['n_windows']} | `{item['content_hash_sha256'][:12]}` |"
        )
    table = "\n".join(rows) if rows else "| _none_ | | | | | |"
    return f"""# Test datasets

This directory contains versioned, reproducible financial benchmark datasets.
`DATASET_LOCK.json` is the collection-level index to pin exact dataset versions.

| Dataset | Version | Symbol | Date range | Windows | Hash prefix |
|---|---|---:|---|---:|---|
{table}

Each dataset subdirectory contains its own `manifest.json`, generated `README.md`,
canonical `raw_ohlcv.csv`, enriched `features_daily.csv`, and leakage-safe
`supervised_windows.npz`.
"""


def default_specs(
    symbols: Iterable[str] = DEFAULT_EQUITY_SYMBOLS,
    source: str = "stooq",
    start: str = "2010-01-01",
    end: str = DEFAULT_PHASE3_END,
    sequence_length: int = 12,
    horizon: int = 5,
    rv_window: int = 3,
    regime_quantile: float = 0.70,
    seed: int = 42,
    dataset_prefix: str = "equity",
) -> List[FinancialDatasetSpec]:
    specs: List[FinancialDatasetSpec] = []
    for symbol in symbols:
        sym = symbol.strip().upper()
        if not sym:
            continue
        specs.append(
            FinancialDatasetSpec(
                dataset_id=slugify(f"{dataset_prefix}-{sym}-{source}-{start}-{end}-L{sequence_length}-H{horizon}"),
                symbol=sym,
                source=source,
                start=start,
                end=end,
                sequence_length=sequence_length,
                horizon=horizon,
                rv_window=rv_window,
                regime_quantile=regime_quantile,
                seed=seed,
                notes="Default equity volatility benchmark preset.",
            ).normalized()
        )
    return specs


def build_many(specs: Sequence[FinancialDatasetSpec], out_root: os.PathLike[str] | str, overwrite: bool = False) -> List[Dict[str, Any]]:
    manifests: List[Dict[str, Any]] = []
    for spec in specs:
        manifests.append(build_dataset(spec, out_root=out_root, overwrite=overwrite))
    update_collection_lock(out_root, manifests)
    return manifests


