from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.stats import norm
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

EPS = 1e-12


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, float), -30, 30)))


def qlike_loss(y_true_var: np.ndarray, y_pred_var: np.ndarray) -> np.ndarray:
    true = np.clip(np.asarray(y_true_var, float), EPS, None)
    pred = np.clip(np.asarray(y_pred_var, float), EPS, None)
    return np.log(pred) + true / pred


def expected_calibration_error(
    y_true: np.ndarray, probability: np.ndarray, bins: int = 10
) -> float:
    y_true = np.asarray(y_true, int)
    probability = np.clip(np.asarray(probability, float), 0, 1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probability >= lo) & (probability < (hi if hi < 1 else hi + EPS))
        if mask.any():
            total += mask.mean() * abs(y_true[mask].mean() - probability[mask].mean())
    return float(total)


def safe_auc(metric_fn: Callable, y_true: np.ndarray, score: np.ndarray) -> float:
    return float(metric_fn(y_true, score)) if np.unique(y_true).size == 2 else float("nan")


def metric_row(
    *,
    y_true_log: np.ndarray,
    y_true_var: np.ndarray,
    y_true_cls: np.ndarray,
    pred_log: np.ndarray,
    threshold_log_rv: float,
    probability_scale: float | np.ndarray,
) -> dict[str, float]:
    pred_log = np.asarray(pred_log, float)
    pred_var = np.exp(np.clip(pred_log, -50, 50))
    scale = np.maximum(np.asarray(probability_scale, float), 1e-6)
    pred_prob = sigmoid((pred_log - threshold_log_rv) / scale)
    pred_cls = (pred_prob >= 0.5).astype(int)
    ratio = np.asarray(y_true_var, float) / np.clip(pred_var, EPS, None)
    return {
        "qlike": float(qlike_loss(y_true_var, pred_var).mean()),
        "rmse_log": float(mean_squared_error(y_true_log, pred_log) ** 0.5),
        "mae_log": float(mean_absolute_error(y_true_log, pred_log)),
        "roc_auc": safe_auc(roc_auc_score, y_true_cls, pred_prob),
        "pr_auc": safe_auc(average_precision_score, y_true_cls, pred_prob),
        "f1": float(f1_score(y_true_cls, pred_cls, zero_division=0)),
        "brier": float(brier_score_loss(y_true_cls, pred_prob)),
        "ece": expected_calibration_error(y_true_cls, pred_prob),
        "under_ratio_p95": float(np.quantile(ratio, 0.95)),
        "under_ratio_p99": float(np.quantile(ratio, 0.99)),
        "share_under_ratio_gt_2": float(np.mean(ratio > 2)),
        "share_under_ratio_gt_5": float(np.mean(ratio > 5)),
    }


def robust_validation_metrics(
    *,
    y_log: np.ndarray,
    y_var: np.ndarray,
    y_cls: np.ndarray,
    pred_log: np.ndarray,
    ar_pred_log: np.ndarray,
    feature_dim: int,
    threshold_log_rv: float,
    probability_scale: float,
) -> dict[str, float]:
    metrics = metric_row(
        y_true_log=y_log,
        y_true_var=y_var,
        y_true_cls=y_cls,
        pred_log=pred_log,
        threshold_log_rv=threshold_log_rv,
        probability_scale=probability_scale,
    )
    halves = [part for part in np.array_split(np.arange(len(y_log)), 2) if len(part)]
    half_qlike = [
        float(qlike_loss(y_var[part], np.exp(np.clip(pred_log[part], -50, 50))).mean())
        for part in halves
    ]
    instability = abs(half_qlike[0] - half_qlike[-1]) if len(half_qlike) > 1 else 0.0
    calm = y_cls == 0
    calm_delta = (
        float(
            (
                qlike_loss(y_var[calm], np.exp(np.clip(pred_log[calm], -50, 50)))
                - qlike_loss(y_var[calm], np.exp(np.clip(ar_pred_log[calm], -50, 50)))
            ).mean()
        )
        if calm.any()
        else 0.0
    )
    selection_score = (
        metrics["qlike"]
        + 0.20 * instability
        + 0.10 * max(calm_delta, 0.0)
        + 2e-5 * int(feature_dim)
    )
    return {
        **metrics,
        "early_qlike": half_qlike[0],
        "late_qlike": half_qlike[-1],
        "instability": float(instability),
        "calm_delta": float(calm_delta),
        "feature_dim": int(feature_dim),
        "selection_score": float(selection_score),
    }


def hac_long_run_variance(values: np.ndarray, lag: int) -> float:
    values = np.asarray(values, float)
    n_obs = len(values)
    centered = values - values.mean()
    long_run_var = np.dot(centered, centered) / n_obs
    max_lag = min(max(0, int(lag)), n_obs - 1)
    for k in range(1, max_lag + 1):
        weight = 1 - k / (max_lag + 1)
        gamma = np.dot(centered[k:], centered[:-k]) / n_obs
        long_run_var += 2 * weight * gamma
    return float(max(long_run_var, EPS))


def dm_hac_test(loss_diff: np.ndarray, lag: int) -> tuple[float, float]:
    diff = np.asarray(loss_diff, float)
    standard_error = math.sqrt(hac_long_run_variance(diff, lag) / len(diff))
    statistic = diff.mean() / standard_error
    return float(statistic), float(2 * norm.sf(abs(statistic)))


def moving_block_bootstrap_mean_ci(
    values: np.ndarray,
    *,
    n_boot: int,
    block_length: int,
    seed: int,
) -> dict[str, float]:
    values = np.asarray(values, float)
    n_obs = len(values)
    block_length = max(1, min(int(block_length), n_obs))
    n_blocks = math.ceil(n_obs / block_length)
    max_start = n_obs - block_length
    rng = np.random.default_rng(seed)
    means = np.empty(int(n_boot))
    for pos in range(int(n_boot)):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        sample = np.concatenate([values[start : start + block_length] for start in starts])[:n_obs]
        means[pos] = sample.mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "ci_low": float(lo),
        "ci_high": float(hi),
        "bootstrap_probability_improve": float((means < 0).mean()),
    }


