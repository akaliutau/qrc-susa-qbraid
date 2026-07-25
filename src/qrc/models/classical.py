from __future__ import annotations

import time
from typing import Any

import numpy as np

from qrc.readouts import QLikeReadout, fit_phase_gate, fit_qlike_readout

from .base import ExperimentModel, ModelContext, ModelOutput
from .common import (
    DEFAULT_ALPHAS,
    build_anchor,
    sc_rc_features,
    choose_candidate,
    classical_path_descriptors,
    fit_sc_rc_state,
    validation_metrics,
)
from .registry import register_model

DEFAULT_CF_GRID = [
    {"q": 4, "depth": 2, "asymmetry": 0.1, "n_seeds": 3, "rank": 6, "l2": 0.02, "cap": 1.0},
    {"q": 4, "depth": 2, "asymmetry": 0.2, "n_seeds": 3, "rank": 6, "l2": 0.05, "cap": 1.0},
    {"q": 4, "depth": 2, "asymmetry": 0.25, "n_seeds": 3, "rank": 6, "l2": 0.1, "cap": 1.0},
    {"q": 4, "depth": 2, "asymmetry": 0.35, "n_seeds": 3, "rank": 6, "l2": 0.1, "cap": 1.0},
    {"q": 5, "depth": 3, "asymmetry": 0.40, "n_seeds": 3, "rank": 10, "l2": 0.2, "cap": 1.0},
    {"q": 10, "depth": 2, "asymmetry": 0.35, "n_seeds": 3, "rank": 10, "l2": 0.2, "cap": 1.0},
]
DEFAULT_PHASE_GRID = [
    {"q": 4, "depth": 2, "asymmetry": 0.1, "rank": 2, "l2": 0.05, "cap": 1.0},
    {"q": 4, "depth": 2, "asymmetry": 0.2, "rank": 3, "l2": 0.1, "cap": 1.0},
    {"q": 4, "depth": 2, "asymmetry": 0.2, "rank": 4, "l2": 0.1, "cap": 1.0},
    {"q": 4, "depth": 2, "asymmetry": 0.35, "rank": 4, "l2": 0.2, "cap": 1.0},
    {"q": 5, "depth": 2, "asymmetry": 0.25, "rank": 4, "l2": 0.05, "cap": 1.0},
    {"q": 5, "depth": 2, "asymmetry": 0.5, "rank": 6, "l2": 0.1, "cap": 1.0},
    {"q": 5, "depth": 2, "asymmetry": 0.5, "rank": 6, "l2": 0.1, "cap": 1.0},
    {"q": 5, "depth": 3, "asymmetry": 1.0, "rank": 8, "l2": 0.2, "cap": 1.0},
    {"q": 10, "depth": 1, "asymmetry": 0.5, "rank": 6, "l2": 0.1, "cap": 1.0},
]


def _fit_cf_readout(
    context: ModelContext,
    cfg: dict[str, Any],
    x_fit: np.ndarray,
    base_oof: np.ndarray,
    mask: np.ndarray,
    y_fit_var: np.ndarray,
):
    state = fit_sc_rc_state(
        x_fit=x_fit,
        q=int(cfg["q"]),
        depth=int(cfg["depth"]),
        asymmetry=float(cfg["asymmetry"]),
        n_seeds=int(cfg.get("n_seeds", 1)),
        seed=context.config.seed,
    )
    features = sc_rc_features(x_fit, state)
    readout = fit_qlike_readout(
        features=features,
        base_oof=base_oof,
        y_fit_var=y_fit_var,
        mask=mask,
        l2=float(cfg["l2"]),
        rank=int(cfg["rank"]),
        cap=float(cfg.get("cap", 1.0)),
        max_opt_iter=context.config.runtime.max_opt_iter,
        seed=context.config.seed,
    )
    return state, readout


@register_model("sc_rc")
class CFLSEModel(ExperimentModel):
    def run(self, context: ModelContext, params: dict[str, Any]) -> ModelOutput:
        dataset, fold = context.dataset, context.fold
        anchor = build_anchor(context, alphas=params.get("anchor_alphas", DEFAULT_ALPHAS))
        grid = [dict(item) for item in params.get("grid", DEFAULT_CF_GRID)]
        candidates: list[dict[str, Any]] = []
        started = time.perf_counter()
        for cfg in grid:
            state, readout = _fit_cf_readout(
                context,
                cfg,
                dataset.X_raw[fold.train_idx],
                anchor.train_oof,
                anchor.train_oof_mask,
                dataset.y_var[fold.train_idx],
            )
            val_features = sc_rc_features(dataset.X_raw[fold.val_idx], state)
            prediction = readout.predict_log(anchor.validation_prediction, val_features)
            metrics = validation_metrics(context, prediction, anchor.validation_prediction, readout.projector.rank)
            candidates.append(
                {
                    "cfg": cfg,
                    "prediction": prediction,
                    "validation_metrics": metrics,
                    "feature_dim": readout.projector.rank,
                }
            )
        best = choose_candidate(candidates)
        selected = dict(best["cfg"])

        state, readout = _fit_cf_readout(
            context,
            selected,
            dataset.X_raw[fold.refit_idx],
            anchor.refit_oof,
            anchor.refit_oof_mask,
            dataset.y_var[fold.refit_idx],
        )
        test_features = sc_rc_features(dataset.X_raw[fold.test_idx], state)
        test_prediction = readout.predict_log(anchor.test_prediction, test_features)
        return ModelOutput(
            selected_config=selected,
            validation_prediction=best["prediction"],
            test_prediction=test_prediction,
            anchor_validation_prediction=anchor.validation_prediction,
            anchor_test_prediction=anchor.test_prediction,
            validation_metrics=best["validation_metrics"],
            feature_dim=readout.projector.rank,
            fit_seconds=anchor.fit_seconds + (time.perf_counter() - started),
            resources={"model_family": "classical_qrc", "anchor_alpha": anchor.alpha},
        )


def _fit_phase_model(
    context: ModelContext,
    cfg: dict[str, Any],
    x_fit: np.ndarray,
    base_oof: np.ndarray,
    mask: np.ndarray,
    y_fit_var: np.ndarray,
    phase_fit: np.ndarray,
    gate_fit: np.ndarray,
):
    gate = fit_phase_gate(gate_fit[mask], phase_fit[mask], context.config.seed)
    state = fit_sc_rc_state(
        x_fit=x_fit,
        q=int(cfg["q"]),
        depth=int(cfg["depth"]),
        asymmetry=float(cfg["asymmetry"]),
        n_seeds=1,
        seed=context.config.seed,
    )
    features = sc_rc_features(x_fit, state)
    experts: list[QLikeReadout] = []
    for phase in range(4):
        weights = np.where(phase_fit == phase, 1.0, 0.15)
        experts.append(
            fit_qlike_readout(
                features=features,
                base_oof=base_oof,
                y_fit_var=y_fit_var,
                mask=mask,
                l2=float(cfg["l2"]),
                rank=int(cfg["rank"]),
                cap=float(cfg.get("cap", 1.0)),
                max_opt_iter=context.config.runtime.max_opt_iter,
                seed=context.config.seed + phase,
                sample_weight=weights,
            )
        )
    return state, experts, gate


def _phase_predict(
    *,
    base: np.ndarray,
    features: np.ndarray,
    gate_features: np.ndarray,
    experts: list[QLikeReadout],
    gate,
    cap: float,
) -> np.ndarray:
    probabilities = gate.probabilities(gate_features)
    corrections = np.column_stack([expert.correction(features) for expert in experts])
    correction = np.sum(probabilities * corrections, axis=1)
    return np.asarray(base) + np.clip(correction, -cap, cap)


@register_model("phase_rc_moe")
class PhaseQRCMoEModel(ExperimentModel):
    def run(self, context: ModelContext, params: dict[str, Any]) -> ModelOutput:
        dataset, fold = context.dataset, context.fold
        anchor = build_anchor(context, alphas=params.get("anchor_alphas", DEFAULT_ALPHAS))
        grid = [dict(item) for item in params.get("grid", DEFAULT_PHASE_GRID)]
        candidates: list[dict[str, Any]] = []
        started = time.perf_counter()
        for cfg in grid:
            state, experts, gate = _fit_phase_model(
                context,
                cfg,
                dataset.X_raw[fold.train_idx],
                anchor.train_oof,
                anchor.train_oof_mask,
                dataset.y_var[fold.train_idx],
                dataset.phase_y[fold.train_idx],
                dataset.G_gate[fold.train_idx],
            )
            val_features = sc_rc_features(dataset.X_raw[fold.val_idx], state)
            prediction = _phase_predict(
                base=anchor.validation_prediction,
                features=val_features,
                gate_features=dataset.G_gate[fold.val_idx],
                experts=experts,
                gate=gate,
                cap=float(cfg.get("cap", 1.0)),
            )
            feature_dim = int(sum(expert.projector.rank for expert in experts))
            metrics = validation_metrics(context, prediction, anchor.validation_prediction, feature_dim)
            candidates.append(
                {"cfg": cfg, "prediction": prediction, "validation_metrics": metrics, "feature_dim": feature_dim}
            )
        best = choose_candidate(candidates)
        selected = dict(best["cfg"])

        state, experts, gate = _fit_phase_model(
            context,
            selected,
            dataset.X_raw[fold.refit_idx],
            anchor.refit_oof,
            anchor.refit_oof_mask,
            dataset.y_var[fold.refit_idx],
            dataset.phase_y[fold.refit_idx],
            dataset.G_gate[fold.refit_idx],
        )
        test_features = sc_rc_features(dataset.X_raw[fold.test_idx], state)
        test_prediction = _phase_predict(
            base=anchor.test_prediction,
            features=test_features,
            gate_features=dataset.G_gate[fold.test_idx],
            experts=experts,
            gate=gate,
            cap=float(selected.get("cap", 1.0)),
        )
        feature_dim = int(sum(expert.projector.rank for expert in experts))
        return ModelOutput(
            selected_config=selected,
            validation_prediction=best["prediction"],
            test_prediction=test_prediction,
            anchor_validation_prediction=anchor.validation_prediction,
            anchor_test_prediction=anchor.test_prediction,
            validation_metrics=best["validation_metrics"],
            feature_dim=feature_dim,
            fit_seconds=anchor.fit_seconds + (time.perf_counter() - started),
            resources={"model_family": "classical_qrc_moe", "anchor_alpha": anchor.alpha},
        )




