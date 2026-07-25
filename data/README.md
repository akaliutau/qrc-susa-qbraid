# Test datasets

This directory contains versioned, reproducible financial benchmark datasets.
`DATASET_LOCK.json` is the collection-level index to pin exact dataset versions.

| Dataset | Version | Symbol | Date range | Windows | Hash prefix |
|---|---|---:|---|---:|---|
| `equity-aapl-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-81fccae7ff2e` | `AAPL` | `2006-01-03`–`2026-06-30` | 5138 | `81fccae7ff2e` |
| `equity-bvsp-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-68692df893ad` | `^BVSP` | `2006-01-02`–`2026-06-30` | 5057 | `68692df893ad` |
| `equity-ftse-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-ebd9355ac604` | `^FTSE` | `2006-01-03`–`2026-06-30` | 5159 | `ebd9355ac604` |
| `equity-hsi-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-5d00c3865721` | `^HSI` | `2006-01-03`–`2026-06-30` | 5028 | `5d00c3865721` |
| `equity-iwm-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-0d8067f1e994` | `IWM` | `2006-01-03`–`2026-06-30` | 5138 | `0d8067f1e994` |
| `equity-jpm-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-89e3d4ebd39f` | `JPM` | `2006-01-03`–`2026-06-30` | 5138 | `89e3d4ebd39f` |
| `equity-msft-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-fee4ddef0658` | `MSFT` | `2006-01-03`–`2026-06-30` | 5138 | `fee4ddef0658` |
| `equity-n225-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-62cbd5d6c2d4` | `^N225` | `2006-01-04`–`2026-07-01` | 4997 | `62cbd5d6c2d4` |
| `equity-nvda-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-a30fb23d35f8` | `NVDA` | `2006-01-03`–`2026-06-30` | 5138 | `a30fb23d35f8` |
| `equity-qqq-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-97d647a4221f` | `QQQ` | `2006-01-03`–`2026-06-30` | 5138 | `97d647a4221f` |
| `equity-spy-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-77ed56299f86` | `SPY` | `2006-01-03`–`2026-06-30` | 5138 | `77ed56299f86` |
| `equity-xlb-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-d8cc455e4ed6` | `XLB` | `2006-01-03`–`2026-06-30` | 5138 | `d8cc455e4ed6` |
| `equity-xle-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-4f0f66e0dcc1` | `XLE` | `2006-01-03`–`2026-06-30` | 5138 | `4f0f66e0dcc1` |
| `equity-xlf-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-3d9ab53bb8ce` | `XLF` | `2006-01-03`–`2026-06-30` | 5138 | `3d9ab53bb8ce` |
| `equity-xli-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-474d223591c6` | `XLI` | `2006-01-03`–`2026-06-30` | 5138 | `474d223591c6` |
| `equity-xlk-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-307b4f8a8b91` | `XLK` | `2006-01-03`–`2026-06-30` | 5138 | `307b4f8a8b91` |
| `equity-xlp-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-2681f1a7e931` | `XLP` | `2006-01-03`–`2026-06-30` | 5138 | `2681f1a7e931` |
| `equity-xlu-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-cb8dcc52afef` | `XLU` | `2006-01-03`–`2026-06-30` | 5138 | `cb8dcc52afef` |
| `equity-xlv-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-0b620947d4de` | `XLV` | `2006-01-03`–`2026-06-30` | 5138 | `0b620947d4de` |
| `equity-xly-yahoo-2006-01-01-2026-07-01-l12-h5` | `v1-941188066c87` | `XLY` | `2006-01-03`–`2026-06-30` | 5138 | `941188066c87` |

Each dataset subdirectory contains its own `manifest.json`, generated `README.md`,
canonical `raw_ohlcv.csv`, enriched `features_daily.csv`, and leakage-safe
`supervised_windows.npz`.
