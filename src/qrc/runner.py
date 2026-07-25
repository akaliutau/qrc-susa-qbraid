from __future__ import annotations

import platform
import sys
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import RunConfig
from .data import load_dataset
from .logging_utils import configure_logging
from .metrics import dm_hac_test, metric_row, moving_block_bootstrap_mean_ci, qlike_loss, sigmoid
from .models import create_model
from .models.base import ModelContext
from .quantum.factory import create_quantum_engine
from .results import atomic_write_csv, atomic_write_json
from .splits import build_folds


def _default_run_id(model: str, fold: int) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{model}-fold{fold}-{timestamp}-{uuid.uuid4().hex[:8]}"


def _prediction_frame(context: ModelContext, prediction: np.ndarray) -> pd.DataFrame:
    dataset, fold = context.dataset, context.fold
    pred_log = np.asarray(prediction, float)
    pred_var = np.exp(np.clip(pred_log, -50, 50))
    pred_prob = sigmoid(
        (pred_log - dataset.threshold_log_rv) / max(context.probability_scale, 1e-6)
    )
    idx = fold.test_idx
    return pd.DataFrame(
        {
            "fold": fold.fold,
            "index": idx,
            "target_date": dataset.target_dates[idx].astype(str),
            "model": context.config.model,
            "y_log": dataset.y_log[idx],
            "y_var": dataset.y_var[idx],
            "y_cls": dataset.y_cls[idx],
            "pred_log": pred_log,
            "pred_var": pred_var,
            "pred_prob": pred_prob,
            "probability_scale": context.probability_scale,
            "phase": [dataset.phase_names[int(value)] for value in dataset.phase_y[idx]],
        }
    )


def run_experiment(config: RunConfig, *, verbose: bool = False) -> Path:
    run_id = config.run_id or _default_run_id(config.model, config.fold)
    run_dir = Path(config.output_root).expanduser().resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    logger = configure_logging(run_dir / "run.log", verbose=verbose)
    started = time.perf_counter()
    logger.info("run_id=%s model=%s fold=%d", run_id, config.model, config.fold)

    try:
        dataset = load_dataset(config.dataset_dir, verify_hashes=config.runtime.verify_hashes)
        folds = build_folds(dataset, config.split, config.runtime.oof_splits)
        if not (1 <= config.fold <= len(folds)):
            raise ValueError(f"fold must be in [1, {len(folds)}]")
        fold = folds[config.fold - 1]
        logger.info(
            "dataset=%s n=%d train=%d val=%d test=%d",
            dataset.dataset_id,
            dataset.n,
            len(fold.train_idx),
            len(fold.val_idx),
            len(fold.test_idx),
        )

        quantum_engine = None
        if "qiskit" in config.model:
            quantum_engine = create_quantum_engine(
                config.quantum, seed=config.seed, logger=logger
            )
            logger.info("quantum_engine=%s", quantum_engine.name)

        context = ModelContext(
            config=config,
            dataset=dataset,
            fold=fold,
            logger=logger,
            quantum_engine=quantum_engine,
        )
        model = create_model(config.model)
        output = model.run(context, config.model_params)

        test_metrics = metric_row(
            y_true_log=dataset.y_log[fold.test_idx],
            y_true_var=dataset.y_var[fold.test_idx],
            y_true_cls=dataset.y_cls[fold.test_idx],
            pred_log=output.test_prediction,
            threshold_log_rv=dataset.threshold_log_rv,
            probability_scale=context.probability_scale,
        )
        anchor_metrics = metric_row(
            y_true_log=dataset.y_log[fold.test_idx],
            y_true_var=dataset.y_var[fold.test_idx],
            y_true_cls=dataset.y_cls[fold.test_idx],
            pred_log=output.anchor_test_prediction,
            threshold_log_rv=dataset.threshold_log_rv,
            probability_scale=context.probability_scale,
        )
        candidate_loss = qlike_loss(
            dataset.y_var[fold.test_idx], np.exp(np.clip(output.test_prediction, -50, 50))
        )
        anchor_loss = qlike_loss(
            dataset.y_var[fold.test_idx],
            np.exp(np.clip(output.anchor_test_prediction, -50, 50)),
        )
        difference = candidate_loss - anchor_loss
        block_length = max(
            dataset.horizon, int(round(len(fold.test_idx) ** (1 / 3)))
        )
        inference = moving_block_bootstrap_mean_ci(
            difference,
            n_boot=config.runtime.bootstrap_samples,
            block_length=block_length,
            seed=config.seed + 1000 + config.fold,
        )
        dm_stat, dm_p = dm_hac_test(
            difference, max(dataset.horizon - 1, block_length - 1)
        )
        inference.update(
            {
                "dm_stat": dm_stat,
                "dm_p_two_sided": dm_p,
                "block_length": block_length,
                "pointwise_win_rate": float(np.mean(difference < 0)),
            }
        )

        predictions = _prediction_frame(context, output.test_prediction)
        atomic_write_csv(run_dir / "predictions.csv", predictions)
        payload: dict[str, Any] = {
            "schema_version": "qrcbench-result-v1",
            "status": "completed",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": {
                "dataset_id": dataset.dataset_id,
                "content_hash_sha256": dataset.content_hash,
                "directory": str(dataset.directory),
                "symbol": dataset.manifest.get("source", {}).get("symbol"),
                "horizon": dataset.horizon,
                "sequence_length": dataset.sequence_length,
            },
            "experiment": {
                "model": config.model,
                "fold": fold.fold,
                "seed": config.seed,
                "selected_config": output.selected_config,
                "model_params": config.model_params,
            },
            "split": {
                "strategy": "disjoint_chronological_blocks",
                "n_folds": len(folds),
                "train_n": len(fold.train_idx),
                "validation_n": len(fold.val_idx),
                "refit_n": len(fold.refit_idx),
                "test_n": len(fold.test_idx),
                "purge_gap": fold.purge_gap,
                "train_first": dataset.target_dates[fold.train_idx[0]],
                "train_last": dataset.target_dates[fold.train_idx[-1]],
                "validation_first": dataset.target_dates[fold.val_idx[0]],
                "validation_last": dataset.target_dates[fold.val_idx[-1]],
                "test_first": dataset.target_dates[fold.test_idx[0]],
                "test_last": dataset.target_dates[fold.test_idx[-1]],
            },
            "validation_metrics": output.validation_metrics,
            "test_metrics": {
                **test_metrics,
                "delta_qlike_vs_ar_ridge": float(test_metrics["qlike"] - anchor_metrics["qlike"]),
            },
            "anchor_test_metrics": anchor_metrics,
            "inference_vs_ar_ridge": inference,
            "runtime": {
                "wall_seconds": time.perf_counter() - started,
                "fit_seconds": output.fit_seconds,
                "feature_seconds": output.feature_seconds,
                "feature_dim": output.feature_dim,
            },
            "resources": output.resources,
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "config": asdict(config),
            "artifacts": {
                "result": "result.json",
                "predictions": "predictions.csv",
                "log": "run.log",
            },
        }
        atomic_write_json(run_dir / "result.json", payload)
        logger.info(
            "completed qlike=%.6f delta_vs_ar=%+.6f",
            test_metrics["qlike"],
            payload["test_metrics"]["delta_qlike_vs_ar_ridge"],
        )
        return run_dir
    except Exception:
        logger.exception("run failed")
        failure = {
            "schema_version": "qrcbench-result-v1",
            "status": "failed",
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": asdict(config),
        }
        atomic_write_json(run_dir / "result.json", failure)
        raise


