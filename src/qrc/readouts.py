from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd


@dataclass
class ScaledRidge:
    scaler: StandardScaler
    model: Ridge
    clip_log: tuple[float, float]

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.clip(self.model.predict(self.scaler.transform(features)), *self.clip_log)


def fit_scaled_ridge(
    features: np.ndarray,
    target: np.ndarray,
    alpha: float,
    sample_weight: np.ndarray | None = None,
) -> ScaledRidge:
    scaler = StandardScaler().fit(features)
    transformed = scaler.transform(features)
    model = Ridge(alpha=float(alpha)).fit(transformed, target, sample_weight=sample_weight)
    lo, hi = np.quantile(target, [0.001, 0.999])
    return ScaledRidge(scaler, model, (float(lo - 1), float(hi + 1)))


def expanding_oof_prediction(
    features: np.ndarray,
    target: np.ndarray,
    alpha: float,
    n_splits: int,
) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(features, float)
    target = np.asarray(target, float)
    prediction = np.full(len(target), np.nan)
    effective_splits = min(int(n_splits), max(2, len(target) // 40), len(target) - 1)
    if effective_splits < 2:
        raise ValueError("Not enough observations for expanding OOF prediction")
    splitter = TimeSeriesSplit(n_splits=effective_splits)
    for fit_pos, hold_pos in splitter.split(features):
        model = fit_scaled_ridge(features[fit_pos], target[fit_pos], alpha)
        prediction[hold_pos] = model.predict(features[hold_pos])
    mask = np.isfinite(prediction)
    if mask.sum() < 20:
        raise ValueError("Too few finite OOF predictions")
    return prediction, mask


@dataclass
class LowRankProjector:
    scaler: StandardScaler
    components: np.ndarray

    @property
    def rank(self) -> int:
        return int(self.components.shape[0])

    def transform(self, features: np.ndarray) -> np.ndarray:
        return self.scaler.transform(features) @ self.components.T


def fit_projector(features: np.ndarray, max_rank: int, seed: int) -> LowRankProjector:
    scaler = StandardScaler().fit(features)
    transformed = scaler.transform(features)
    rank = max(1, min(int(max_rank), min(transformed.shape)))
    if min(transformed.shape) > max(24, 3 * rank):
        _, _, vt = randomized_svd(
            transformed, n_components=rank, n_iter=5, random_state=int(seed)
        )
    else:
        _, _, vt_full = np.linalg.svd(transformed, full_matrices=False)
        vt = vt_full[:rank]
    return LowRankProjector(scaler, vt[:rank])


@dataclass
class QLikeReadout:
    projector: LowRankProjector
    beta: np.ndarray
    cap: float
    success: bool
    objective: float

    def correction(self, features: np.ndarray) -> np.ndarray:
        projected = self.projector.transform(features)
        design = np.column_stack([np.ones(len(projected)), projected])
        return np.clip(design @ self.beta, -self.cap, self.cap)

    def predict_log(self, base_log: np.ndarray, features: np.ndarray) -> np.ndarray:
        return np.asarray(base_log, float) + self.correction(features)


def fit_qlike_readout(
    *,
    features: np.ndarray,
    base_oof: np.ndarray,
    y_fit_var: np.ndarray,
    mask: np.ndarray,
    l2: float,
    rank: int,
    cap: float,
    max_opt_iter: int,
    seed: int,
    sample_weight: np.ndarray | None = None,
) -> QLikeReadout:
    projector = fit_projector(features[mask], rank, seed)
    projected = projector.transform(features[mask])
    design = np.column_stack([np.ones(len(projected)), projected])
    base = np.asarray(base_oof, float)[mask]
    true = np.asarray(y_fit_var, float)[mask]
    weights = np.ones(len(base)) if sample_weight is None else np.asarray(sample_weight, float)[mask]
    weights = np.clip(weights, 1e-6, None)
    weights /= weights.mean()

    def objective_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        raw = design @ beta
        correction = np.clip(raw, -cap, cap)
        pred_log = base + correction
        ratio = true * np.exp(-np.clip(pred_log, -50, 50))
        loss = pred_log + ratio
        active = (np.abs(raw) < cap).astype(float)
        grad_factor = (1.0 - ratio) * active
        objective = float(
            np.average(loss, weights=weights)
            + 0.5 * float(l2) * np.dot(beta[1:], beta[1:])
        )
        gradient = design.T @ (weights * grad_factor) / weights.sum()
        gradient[1:] += float(l2) * beta[1:]
        return objective, gradient

    result = minimize(
        fun=objective_and_grad,
        x0=np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-cap, cap)] + [(-3.0, 3.0)] * (design.shape[1] - 1),
        options={"maxiter": int(max_opt_iter), "ftol": 1e-10},
    )
    return QLikeReadout(
        projector=projector,
        beta=np.asarray(result.x),
        cap=float(cap),
        success=bool(result.success),
        objective=float(result.fun),
    )


@dataclass
class PhaseGate:
    scaler: StandardScaler | None
    classifier: LogisticRegression | None
    constant_class: int | None

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        full = np.zeros((len(features), 4), float)
        if self.constant_class is not None:
            full[:, self.constant_class] = 1.0
            return full
        assert self.scaler is not None and self.classifier is not None
        raw = self.classifier.predict_proba(self.scaler.transform(features))
        for pos, cls in enumerate(self.classifier.classes_):
            full[:, int(cls)] = raw[:, pos]
        return full


def fit_phase_gate(features: np.ndarray, phase_labels: np.ndarray, seed: int) -> PhaseGate:
    classes = np.unique(phase_labels)
    if len(classes) == 1:
        return PhaseGate(None, None, int(classes[0]))
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=3000,
        random_state=int(seed),
    ).fit(scaler.transform(features), phase_labels)
    return PhaseGate(scaler, classifier, None)


