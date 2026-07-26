from __future__ import annotations

import json
import time
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from qrc.metrics import metric_row, robust_validation_metrics
from qrc.readouts import expanding_oof_prediction, fit_scaled_ridge
from .base import ModelContext

EPS = 1e-12
DEFAULT_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]


def stable_seed(base: int, tag: str) -> int:
    return int((int(base) + zlib.crc32(tag.encode("utf-8"))) % (2**32 - 1))


@dataclass
class AnchorBundle:
    alpha: float
    validation_prediction: np.ndarray
    test_prediction: np.ndarray
    train_oof: np.ndarray
    train_oof_mask: np.ndarray
    refit_oof: np.ndarray
    refit_oof_mask: np.ndarray
    validation_metrics: dict[str, Any]
    fit_seconds: float


def build_anchor(
    context: ModelContext,
    *,
    features: np.ndarray | None = None,
    alphas: list[float] | None = None,
) -> AnchorBundle:
    dataset = context.dataset
    fold = context.fold
    features = dataset.X_raw if features is None else np.asarray(features, float)
    alphas = [float(value) for value in (alphas or DEFAULT_ALPHAS)]
    started = time.perf_counter()
    candidates: list[tuple[float, dict[str, float], np.ndarray]] = []
    for alpha in alphas:
        model = fit_scaled_ridge(features[fold.train_idx], dataset.y_log[fold.train_idx], alpha)
        pred = model.predict(features[fold.val_idx])
        metrics = metric_row(
            y_true_log=dataset.y_log[fold.val_idx],
            y_true_var=dataset.y_var[fold.val_idx],
            y_true_cls=dataset.y_cls[fold.val_idx],
            pred_log=pred,
            threshold_log_rv=dataset.threshold_log_rv,
            probability_scale=context.probability_scale,
        )
        candidates.append((alpha, metrics, pred))
    alpha, validation_metrics, validation_prediction = min(candidates, key=lambda item: item[1]["qlike"])

    train_oof, train_mask = expanding_oof_prediction(
        features[fold.train_idx],
        dataset.y_log[fold.train_idx],
        alpha,
        context.config.runtime.oof_splits,
    )
    refit_oof, refit_mask = expanding_oof_prediction(
        features[fold.refit_idx],
        dataset.y_log[fold.refit_idx],
        alpha,
        context.config.runtime.oof_splits,
    )
    final = fit_scaled_ridge(features[fold.refit_idx], dataset.y_log[fold.refit_idx], alpha)
    test_prediction = final.predict(features[fold.test_idx])
    return AnchorBundle(
        alpha=float(alpha),
        validation_prediction=np.asarray(validation_prediction),
        test_prediction=np.asarray(test_prediction),
        train_oof=train_oof,
        train_oof_mask=train_mask,
        refit_oof=refit_oof,
        refit_oof_mask=refit_mask,
        validation_metrics=validation_metrics,
        fit_seconds=time.perf_counter() - started,
    )


def validation_metrics(
    context: ModelContext,
    prediction: np.ndarray,
    anchor_prediction: np.ndarray,
    feature_dim: int,
) -> dict[str, float]:
    idx = context.fold.val_idx
    dataset = context.dataset
    return robust_validation_metrics(
        y_log=dataset.y_log[idx],
        y_var=dataset.y_var[idx],
        y_cls=dataset.y_cls[idx],
        pred_log=np.asarray(prediction),
        ar_pred_log=np.asarray(anchor_prediction),
        feature_dim=feature_dim,
        threshold_log_rv=dataset.threshold_log_rv,
        probability_scale=context.probability_scale,
    )


def choose_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if not candidates:
        raise ValueError("No candidate configurations were generated")
    return min(
        candidates,
        key=lambda row: (
            row["validation_metrics"]["selection_score"],
            row["validation_metrics"]["qlike"],
            row["feature_dim"],
        ),
    )


def radial_tanh(values: np.ndarray) -> np.ndarray:
    magnitude = np.abs(values)
    return np.tanh(magnitude) * np.exp(1j * np.angle(values + 0j))


@dataclass
class ChainState:
    q: int
    depth: int
    x_mu: float
    x_sd: float
    input_mask: np.ndarray
    phase_mask: np.ndarray
    w_open: np.ndarray
    w_periodic: np.ndarray


def build_chain_matrix(q: int, seed: int, asymmetry: float, periodic: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weights = np.zeros((q, q), complex)
    decay = rng.uniform(0.15, 0.35, size=q)
    weights[np.arange(q), np.arange(q)] = decay * np.exp(1j * rng.uniform(-0.4, 0.4, size=q))
    base = 0.38
    right = base * (1 + asymmetry)
    left = base * (1 - asymmetry)
    for pos in range(q - 1):
        weights[pos + 1, pos] = right * np.exp(1j * rng.uniform(-0.3, 0.3))
        weights[pos, pos + 1] = left * np.exp(1j * rng.uniform(-0.3, 0.3))
    if periodic:
        weights[0, -1] = right * np.exp(1j * rng.uniform(-0.3, 0.3))
        weights[-1, 0] = left * np.exp(1j * rng.uniform(-0.3, 0.3))
    radius = max(abs(np.linalg.eigvals(weights)).max(), 1e-6)
    return weights * (0.78 / radius)


def fit_chain_state(x_fit: np.ndarray, q: int, depth: int, asymmetry: float, seed: int) -> ChainState:
    rng = np.random.default_rng(seed)
    return ChainState(
        q=int(q),
        depth=int(depth),
        x_mu=float(x_fit.mean()),
        x_sd=float(max(x_fit.std(), 1e-6)),
        input_mask=rng.normal(0, 0.8, size=q),
        phase_mask=rng.normal(0, 0.35, size=q),
        w_open=build_chain_matrix(q, seed + 11, asymmetry, False),
        w_periodic=build_chain_matrix(q, seed + 11, asymmetry, True),
    )


def chain_summary(x: np.ndarray, state: ChainState, periodic: bool) -> np.ndarray:
    x = np.asarray(x, float)
    n_obs = len(x)
    q = state.q
    reservoir = np.zeros((n_obs, q), complex)
    weights = state.w_periodic if periodic else state.w_open
    temporal_states: list[np.ndarray] = []
    for time_pos in range(x.shape[1]):
        input_value = (x[:, time_pos] - state.x_mu) / state.x_sd
        drive = np.exp(1j * np.outer(input_value, state.phase_mask)) * np.tanh(
            np.outer(input_value, state.input_mask)
        )
        for _ in range(state.depth):
            reservoir = radial_tanh(reservoir @ weights.T + drive)
        temporal_states.append(reservoir.copy())
    occupancy = np.abs(reservoir) ** 2
    current = (
        np.imag(np.conj(reservoir[:, :-1]) * reservoir[:, 1:])
        if q > 1
        else np.zeros((n_obs, 1))
    )
    boundary = np.column_stack([occupancy[:, 0], occupancy[:, -1], occupancy[:, -1] - occupancy[:, 0]])
    ipr = np.sum(occupancy**2, axis=1, keepdims=True) / (
        np.sum(occupancy, axis=1, keepdims=True) ** 2 + EPS
    )
    normalized = occupancy / (occupancy.sum(axis=1, keepdims=True) + EPS)
    entropy = -np.sum(normalized * np.log(normalized + EPS), axis=1, keepdims=True)
    temporal = np.stack(temporal_states)
    memory = np.column_stack(
        [np.abs(temporal).mean(axis=(0, 2)), np.abs(temporal).std(axis=(0, 2))]
    )
    return np.column_stack([occupancy, current, boundary, ipr, entropy, memory])


@dataclass
class ReservoirState:
    chains: list[ChainState]


def fit_sc_rc_state(
    x_fit: np.ndarray,
    q: int,
    depth: int,
    asymmetry: float,
    n_seeds: int,
    seed: int,
) -> ReservoirState:
    return ReservoirState(
        [
            fit_chain_state(
                x_fit,
                q,
                depth,
                asymmetry,
                stable_seed(seed, f"cf-{q}-{depth}-{asymmetry}-{seed_no}"),
            )
            for seed_no in range(int(n_seeds))
        ]
    )


def sc_rc_features(x: np.ndarray, state: ReservoirState) -> np.ndarray:
    deltas: list[np.ndarray] = []
    relatives: list[np.ndarray] = []
    for chain in state.chains:
        opened = chain_summary(x, chain, False)
        periodic = chain_summary(x, chain, True)
        delta = opened - periodic
        relative = delta / (np.abs(opened) + np.abs(periodic) + 1e-6)
        deltas.append(delta)
        relatives.append(relative)
    delta_stack = np.stack(deltas)
    relative_stack = np.stack(relatives)
    parts = [delta_stack.mean(axis=0), relative_stack.mean(axis=0)]
    if len(state.chains) > 1:
        parts.append(delta_stack.std(axis=0))
    return np.column_stack(parts)


def classical_path_descriptors(x: np.ndarray, target_dim: int = 32, seed: int = 42) -> np.ndarray:
    x = np.asarray(x, float)
    difference = np.diff(x, axis=1)
    time_grid = np.linspace(-1.0, 1.0, x.shape[1])
    slope = (x @ time_grid) / max(float(np.dot(time_grid, time_grid)), EPS)
    base = np.column_stack(
        [
            x[:, -1],
            x.mean(axis=1),
            x.std(axis=1),
            x.min(axis=1),
            x.max(axis=1),
            slope,
            difference.mean(axis=1),
            difference.std(axis=1),
            difference.min(axis=1),
            difference.max(axis=1),
            np.quantile(x, 0.10, axis=1),
            np.quantile(x, 0.25, axis=1),
            np.quantile(x, 0.75, axis=1),
            np.quantile(x, 0.90, axis=1),
            np.mean(difference > 0, axis=1),
            np.mean(np.abs(difference), axis=1),
        ]
    )
    if target_dim <= base.shape[1]:
        return base[:, :target_dim]
    rng = np.random.default_rng(seed)
    projection = rng.normal(scale=0.5, size=(base.shape[1], target_dim - base.shape[1]))
    return np.column_stack([base, np.sin(base @ projection)])


def normalized_cfg_key(cfg: dict[str, Any]) -> str:
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


