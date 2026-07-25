<p align="center">
  <br />
  <img src="https://capsule-render.vercel.app/api?type=waving&height=220&color=0:111827,45:312E81,100:0891B2&text=QRC%20SUSA&fontColor=FFFFFF&fontSize=52&fontAlignY=38&desc=Quantum%20reservoir%20computing%20for%20volatility%20forecasting&descAlignY=58&descSize=16" alt="QRCBench banner" />
</p>

<p align="center">
  <a href="#quick-start"><img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white"></a>
  <a href="#models"><img alt="Qiskit" src="https://img.shields.io/badge/Qiskit-local%20QRC-6929C4?style=for-the-badge&logo=qiskit&logoColor=white"></a>
  <a href="#qbraid-simulator--qpu"><img alt="qBraid" src="https://img.shields.io/badge/qBraid-simulator%20%2B%20QPU-0EA5E9?style=for-the-badge"></a>
  <a href="#evaluation"><img alt="Leakage safe" src="https://img.shields.io/badge/Evaluation-leakage--safe-10B981?style=for-the-badge"></a>
</p>

<p align="center">
  <b>QRC SUSA:</b> novel quantum-inspired models for financial volatility forecasts over strong classical baselines.
</p>

---

[<img src="https://qbraid-static.s3.amazonaws.com/logos/Launch_on_qBraid_white.png" width="180" alt="Launch on qBraid">](https://account.qbraid.com/?gitHubUrl=https://github.com/akaliutau/qrc-susa-qbraid&api=v2)

## Why this exists

Quantum reservoir computing trains only a small classical readout while keeping the recurrent quantum dynamics fixed. 
That is attractive for noisy, limited financial data—but only if the quantum reservoir beats strong models solving the same problem.

The key research question we want to answer is:

> **Can QRC improve multi-day volatility forecasts beyond AR-Ridge, HAR/HARQ, GARCH, LSTM, and especially an Echo State Network?**

ESN is the key baseline because it has the same high-level structure as QRC: a fixed recurrent reservoir followed by a trained linear readout.

---

## Highlights

- **Serious baseline ladder** — AR-Ridge, HAR, HARQ, GARCH(1,1), and ESN.
- **Matched reservoir comparison** — classical ESN and QRC use the same forecasting task and fold protocol.
- **Local Qiskit engine** — exact density-matrix/Kraus simulation with optional shot noise.
- **qBraid connector** — cloud simulator and QPU execution with explicit hardware mappings.
- **Leakage-safe evaluation** — disjoint chronological folds, purge gaps, validation-only selection, and train+validation refit.
- **Volatility-first metrics** — QLIKE, log-error, stress classification, calibration, and underprediction tails.
- **Reproducible runs** — versioned datasets, atomic artifacts, deterministic seeds, and a matrix launcher.

---

## How it works

Each process evaluates exactly one model on one symbol and one outer fold. This keeps experiments parallel, resumable, and easy to audit.

---

## Quick start

### 1. Install

```bash
git clone https://github.com/akaliutau/qrc-sus.git
cd qrc-sus

conda create -n qrc-sus python=3.12 -y
conda activate qrc-sus

pip install -e .
pip install -e '.[quantum]'
```

The `lstm` baseline requires PyTorch. qBraid execution additionally requires the qBraid SDK and an authenticated account.

### 2. Build the research datasets

This example creates the current seven-symbol panel with a fixed end date:

```bash
python -m scripts.dataset-cli \
  --source yahoo \
  --symbols SPY,QQQ,IWM,AAPL,MSFT,JPM,NVDA \
  --start 2006-01-01 \
  --end 2026-07-01 \
  --sequence-length 12 \
  --horizon 5 \
  --out-dir data \
  --overwrite
```

Each generated dataset contains:

```text
<dataset-dir>/
├── manifest.json
├── raw_ohlcv.csv
├── features_daily.csv
├── supervised_windows.npz
└── README.md
```

The manifest records the dataset specification and SHA-256 hashes used by the training pipeline.

### 3. Configure one dataset

Start from `configs/sample.json` and set `dataset_dir` to a generated symbol directory:

```json
{
  "dataset_dir": "data/<dataset-id>",
  "output_root": "runs",
  "seed": 42,
  "split": {"n_folds": 3},
  "runtime": {
    "oof_splits": 6,
    "bootstrap_samples": 2000,
    "max_opt_iter": 250,
    "verify_hashes": true
  },
  "quantum": {
    "engine": "qiskit_density_matrix",
    "shots": 0,
    "cache_enabled": true,
    "cache_dir": ".qrc_cache",
    "measurement_steps": "all"
  },
  "model_params": {}
}
```

### 4. Run one experiment

```bash
qrc-run run \
  --config configs/sample-4q.json \
  --model esn \
  --fold 1 \
  --run-id nvda-esn-fold1 \
  --verbose
```

Run the matched Qiskit model on the same fold:

```bash
qrc-run run \
  --config configs/sample-4q.json \
  --model sc_osqrc \
  --fold 1 \
  --run-id nvda-qrc-fold1 \
  --verbose
```

List registered models:

```bash
qrc-run list-models
```

### 5. Run the full matrix

```bash
python scripts/run_matrix.py \
  --data-root data \
  --base-config configs/sample-q4.json \
  --output-root runs/baselines \
  --symbols SPY,QQQ,IWM,XLB,XLE,XLF,XLI,XLK,XLP,XLU,XLV,XLY,AAPL,MSFT,JPM,NVDA \
  --models ar_ridge,harq,garch,esn \
  --folds 1,2,3 \
  --workers 3 \
  --set quantum.engine=qiskit_density_matrix \
  --set quantum.cache_dir=.qrc_cache/qiskit
```

```bash
python scripts/run_matrix.py \
  --data-root data \
  --base-config configs/sample-q4.json \
  --output-root runs/test-q4 \
  --symbols SPY,QQQ,IWM,XLB,XLE,XLF,XLI,XLK,XLP,XLU,XLV,XLY,AAPL,MSFT,JPM,NVDA \
  --models sc_rc,phase_rc_moe \
  --folds 1,2,3 \
  --workers 3 \
  --set quantum.engine=qiskit_density_matrix \
  --set quantum.cache_dir=.qrc_cache/qiskit
```

```bash
python scripts/run_matrix.py \
  --data-root data \
  --base-config configs/sample-q4.json \
  --output-root runs/quantum-q4 \
  --symbols SPY,QQQ,IWM,XLB,XLE,XLF,XLI,XLK,XLP,XLU,XLV,XLY,AAPL,MSFT,JPM,NVDA \
  --models sc_osqrc,phase_osqrc_moe \
  --folds 1,2,3 \
  --workers 3 \
  --set quantum.engine=qiskit_density_matrix \
  --set quantum.cache_dir=.qrc_cache/qiskit
```

Models run sequentially inside each symbol/fold group so compatible quantum features can be reused. Symbol/fold groups run concurrently.

Useful launcher flags:

```text
--dry-run             print commands without running them
--remove-incomplete   replace failed or interrupted run directories
```

---

## Models

| CLI name                       | Family                     | Purpose                                               |
|--------------------------------|----------------------------|-------------------------------------------------------|
| `ar_ridge`                     | Linear                     | Common anchor and inference reference                 |
| `har`                          | Econometric                | Daily/weekly/monthly volatility baseline              |
| `harq`                         | Econometric                | HAR plus quarticity and stress features               |
| `garch`                        | Econometric                | Gaussian-QMLE GARCH(1,1)                              |
| `esn`                          | Reservoir                  | Main classical analog of QRC                          |
| `classical_path_qlike_control` | Control                    | Classical path summaries with direct-QLIKE correction |
| `sc_rc`                       | Quantum-Inspired reservoir | Open-versus-periodic chain features                   |
| `phase_rc_moe`                | Quantum-Inspired reservoir | Phase-conditioned mixture of experts                  |
| `sc_osqrc`              | Quantum reservoir          | Qiskit open/ring contrast model                       |
| `phase_osqrc_moe`       | Quantum reservoir          | Phase-conditioned Qiskit experts                      |
| `sparse_qrc_portfolio`         | Ensemble                   | Sparse blend of classical QRC candidates              |
| `sparse_qiskit_qrc_portfolio`  | Ensemble                   | Sparse blend of Qiskit QRC candidates                 |

Default search grids are intentionally compact. 
For a fair benchmark, keep tuning budgets comparable across model families and select every hyperparameter on validation data only.

---

## Evaluation

Every outer fold is a separate chronological block:

```text
train | purge gap | validation | purge gap | test
```

The protocol is fixed:

1. Fit candidate configurations on training data.
2. Select one configuration on validation data.
3. Refit it on train + validation.
4. Open the test block once.
5. Compare test loss with the fold's AR-Ridge anchor.

The primary metric is **QLIKE**; lower is better:

```text
delta_qlike_vs_ar_ridge < 0  →  improvement over AR-Ridge
```

The result also records:

- RMSE and MAE in log variance;
- ROC-AUC, PR-AUC, F1, Brier score, and calibration error;
- 95th/99th percentile true-to-predicted variance ratios;
- severe-underprediction shares;
- moving-block bootstrap confidence interval;
- HAC/Diebold–Mariano statistic and p-value.

For cross-asset claims, aggregate folds within each symbol and treat symbols—not symbol/fold pairs—as the top-level inference units.

---

## Results and collection

A successful run writes:

```text
runs/<run-id>/
├── result.json
├── predictions.csv
└── run.log
```

- `result.json` contains dataset identity, fold boundaries, selected configuration, metrics, inference, runtime, resources, and the resolved config.
- `predictions.csv` contains test dates, targets, predictions, stress probabilities, and phase labels.
- `run.log` contains the execution trace.

Quantum feature caches are stored under `quantum.cache_dir`; they are not result artifacts.

Collect all runs into one CSV:

```bash
qrc-run collect \
  --runs-dir runs/ \
  --out analysis/all_runs.csv
```

---

## qBraid simulator & QPU

The `qbraid_runtime` engine submits Qiskit circuits through qBraid and reconstructs the same feature-bundle interface used by the local engine.

Start with connectivity checks:

```bash
qrc-run qbraid-devices --status ONLINE --limit 10

qrc-run qbraid-healthcheck \
  --device qbraid:qbraid:sim:qir-sv \
  --shots 100

qrc-run qbraid-reservoir-healthcheck \
  --device qbraid:qbraid:sim:qir-sv \
  --shots 100 \
  --sequence=-0.4,0.1,0.7 \
  --qubits 3 \
  --control unitary \
  --channel-mapping unitary_only \
  --measurement-steps last
```

Recommended first QPU settings:

```text
engine             qbraid_runtime
fit_execution      local_density
measurement_steps  last
channel_mapping    unitary_only
model control      unitary
```

Important distinctions:

- `measurement_steps="all"` matches the local temporal summary.
- `measurement_steps="last"` is a cheaper last-state proxy and must be reported as such.
- `unitary_only` rejects nonzero transfer or damping.
- `reset_dilation` supports non-unitary channels only when reset is explicitly enabled and supported by the target.
- A full fold can require thousands of circuits. Begin with one model, one fold, and one dynamics candidate.

The connector fails on an unsupported mapping rather than silently changing the model.

---

## Extend the project

Register a model under `src/qrc/models/`:

```python
from qrc.models.base import ExperimentModel, ModelOutput
from qrc.models.registry import register_model


@register_model("my_model")
class MyModel(ExperimentModel):
    def run(self, context, params) -> ModelOutput:
        ...
```

Import the module in `src/qrc/models/__init__.py`. The CLI, folds, metrics, result writer, collector, and job layout remain unchanged.

The quantum layer follows the same principle: implement `QuantumFeatureEngine.generate()` and register the engine in `src/qrc/quantum/factory.py`.

---

## Testing

```bash
pytest -q
qrc-run list-models
```

After configuring qBraid credentials:

```bash
python scripts/test_qbraid_healthcheck.py \
  --device qbraid:qbraid:sim:qir-sv \
  --shots 100
```

---

## Repository map

```text
.
├── src/qrc/
│   ├── cli.py                    # commands
│   ├── data.py                   # schema and causal features
│   ├── splits.py                 # purged chronological folds
│   ├── metrics.py                # QLIKE and inference
│   ├── runner.py                 # one atomic experiment
│   ├── models/                   # baselines, QRC models, portfolios
│   └── quantum/                  # Qiskit and qBraid engines
├── scripts/
│   ├── dataset-cli.py            # versioned dataset builder
│   ├── run_matrix.py             # experiment matrix launcher
│   └── test_qbraid_healthcheck.py
├── configs/                      # run configurations
├── tests/                        # unit and integration tests
└── runs/                         # generated artifacts
```

---

## Troubleshooting

| Problem                        | Fix                                                                              |
|--------------------------------|----------------------------------------------------------------------------------|
| Unknown model                  | Run `qrc-run list-models`.                                                       |
| Dataset hash mismatch          | Rebuild the dataset or inspect why a pinned file changed.                        |
| LSTM cannot import PyTorch     | Install a suitable PyTorch build.                                                |
| qBraid import or auth failure  | Install the SDK and configure `~/.qbraid/qbraidrc` or `QBRAID_API_KEY`.          |
| `unitary_only` rejects the run | Use `model_params.control="unitary"` or a declared reset-dilation mapping.       |
| Quantum run is too expensive   | Use one candidate, one fold, local fit features, and `measurement_steps="last"`. |

---

<p align="center">
  <b>QRCSus</b>
  <br />
  Can quantum reservoir predict the future?
</p>
