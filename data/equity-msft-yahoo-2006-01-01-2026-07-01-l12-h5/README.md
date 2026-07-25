# Dataset `equity-msft-yahoo-2006-01-01-2026-07-01-l12-h5`

This directory is an auditable, versioned EPS-QRC Phase 3 financial benchmark dataset.
It is generated, not hand-edited.  Keep `manifest.json` with the files when sharing or
caching results.

## Identity

| Field | Value |
|---|---:|
| Dataset ID | `equity-msft-yahoo-2006-01-01-2026-07-01-l12-h5` |
| Version | `v1-fee4ddef0658` |
| Schema version | `finance-dataset-schema-v2` |
| Content hash | `fee4ddef065843f3acf06aa1701525ad0dca59812595e59e3693ac7adb92b4e9` |
| Source | `yahoo` |
| Symbol | `MSFT` |
| Date range | `2006-01-03` to `2026-06-30` |
| Raw rows | 5154 |
| Supervised windows | 5138 |
| X shape | `[5138, 12]` |
| Train / val / test | 3083 / 771 / 1284 |
| Stress threshold, log-RV | -8.3399818 |

## Reproduce

```bash
python dataset-cli.py --out-dir data --source yahoo --symbols MSFT --start 2006-01-01 --end 2026-07-01 --sequence-length 12 --horizon 5 --rv-window 3 --regime-quantile 0.7
```

For publication or judging, pin the generated dataset by its `content_hash_sha256`,
not by file modification time.

## Leakage policy

Input smoothing is causal; targets use only observations after each input window; splits are chronological; standardization is fitted on train windows only; outer-fold stress labels are recomputed by the runner from each fold's training block.

## Files and hashes

| File | SHA-256 |
|---|---|
| `features_daily.csv` | `6bac4392a7685ee9ae4f7a7f1db69a18a52001e376ff9f946442e325fa1f50d6` |
| `raw_ohlcv.csv` | `033a107ae6c036b5c13f05a46d2cb083a1322680ed2c017d84c41597b9eb559c` |
| `supervised_windows.npz` | `ec222f688844bb5c4b6e2997cf1929b32b9395e46ad1f8b11a4c86f25d2aa804` |

## `raw_ohlcv.csv` schema

| Column | Meaning |
|---|---|
| `date` | ISO-8601 trading date in UTC/exchange-close convention as provided by source. |
| `symbol` | Canonical requested ticker/symbol. |
| `open` | Daily open price; source-adjusted only if source itself serves adjusted OHLC. |
| `high` | Daily high price. |
| `low` | Daily low price. |
| `close` | Daily unadjusted close from the source. |
| `adjusted_close` | Adjusted close when available; blank for sources that do not provide it. |
| `volume` | Daily volume when available. |
| `source` | Data provider used to create this row. |
| `source_symbol` | Provider-specific symbol actually queried. |

## `features_daily.csv` added feature schema

| Column | Meaning |
|---|---|
| `return_price` | Price used for returns: adjusted_close when complete, otherwise close. |
| `return_price_column` | Selected source column used consistently for the dataset. |
| `log_return` | log(return_price_t / return_price_{t-1}); first row is 0. |
| `abs_log_return` | Absolute daily log return. |
| `squared_log_return` | Daily squared log return. |
| `realized_var_1d` | max(squared_log_return, 1e-12). |
| `realized_vol_1d` | sqrt(realized_var_1d). |
| `rolling_rv` | Trailing mean of squared log return using the configured rv_window. |
| `rolling_rv_5` | Trailing 5-observation realized variance proxy. |
| `rolling_rv_21` | Trailing 21-observation realized variance proxy. |
| `rolling_abs_return_5` | Trailing 5-observation mean absolute return. |
| `rolling_return_5` | Trailing 5-observation mean log return. |
| `drawdown_63` | Current close divided by trailing 63-observation peak minus one. |
| `parkinson_var_1d` | Daily Parkinson high-low variance estimator. |
| `garman_klass_var_1d` | Daily Garman-Klass OHLC variance estimator clipped at zero. |

## `supervised_windows.npz` schema

| Array | Meaning |
|---|---|
| `X` | Train-standardized, clipped input windows of log realized variance, shape=(n_windows, sequence_length). |
| `X_raw` | Unstandardized input windows of log realized variance. |
| `y_log` | Log of the mean future realized variance over the forecast horizon. |
| `y_var` | Mean future realized variance over the forecast horizon. |
| `y_cls` | Stress-regime label: y_log >= train-only regime_quantile threshold. |
| `target_dates` | Date at the end of each forecast horizon. |
| `train_idx` | Chronological train-window indices. |
| `val_idx` | Chronological validation-window indices. |
| `test_idx` | Chronological test-window indices. |
| `threshold_log_rv` | Train-only stress threshold used to create y_cls. |
| `standardizer_mean` | Mean fitted on train X_raw only. |
| `standardizer_std` | Std fitted on train X_raw only. |

## Notes

- Returns use `adjusted_close` when it is complete for the dataset; otherwise they use `close` consistently.
- The default Phase 3 finance preset uses public equity/ETF symbols.
- This dataset is a research artifact for benchmarking volatility forecasting and stress-regime detection.
- User notes from spec: Default equity volatility benchmark preset.
