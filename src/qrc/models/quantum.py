from __future__ import annotations

import time
from typing import Any

import numpy as np

from qrc.readouts import QLikeReadout, fit_phase_gate, fit_qlike_readout

from .base import ExperimentModel, ModelContext, ModelOutput
from .common import DEFAULT_ALPHAS, build_anchor, choose_candidate, validation_metrics
from .registry import register_model


def _fit_feature_readout(
    context: ModelContext,
    cfg: dict[str, Any],
    features: np.ndarray,
    base_oof: np.ndarray,
    mask: np.ndarray,
    y_var: np.ndarray,
) -> QLikeReadout:
    return fit_qlike_readout(
        features=features,
        base_oof=base_oof,
        y_fit_var=y_var,
        mask=mask,
        l2=float(cfg["l2"]),
        rank=int(cfg["rank"]),
        cap=float(cfg.get("cap", 1.0)),
        max_opt_iter=context.config.runtime.max_opt_iter,
        seed=context.config.seed,
    )


def _fit_feature_phase(
    context: ModelContext,
    cfg: dict[str, Any],
    features: np.ndarray,
    base_oof: np.ndarray,
    mask: np.ndarray,
    y_var: np.ndarray,
    phase_y: np.ndarray,
    gate_features: np.ndarray,
):
    gate = fit_phase_gate(gate_features[mask], phase_y[mask], context.config.seed)
    experts: list[QLikeReadout] = []
    for phase in range(4):
        weights = np.where(phase_y == phase, 1.0, 0.15)
        experts.append(
            fit_qlike_readout(
                features=features,
                base_oof=base_oof,
                y_fit_var=y_var,
                mask=mask,
                l2=float(cfg["l2"]),
                rank=int(cfg["rank"]),
                cap=float(cfg.get("cap", 1.0)),
                max_opt_iter=context.config.runtime.max_opt_iter,
                seed=context.config.seed + phase,
                sample_weight=weights,
            )
        )
    return experts, gate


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


class _QuantumModelBase(ExperimentModel):
    feature_key: str

    def _require_engine(self, context: ModelContext):
        if context.quantum_engine is None:
            raise RuntimeError("A quantum model was selected without a quantum feature engine")
        return context.quantum_engine

    @staticmethod
    def _grids(params: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        dynamics = [dict(item) for item in params.get("dynamics_grid", [])]
        readout = [dict(item) for item in params.get("readout_grid", [])]
        control = str(params.get("control", "full"))
        return dynamics, readout, control


@register_model("sc_osqrc")
class CFOSQRCQiskitModel(_QuantumModelBase):
    feature_key = "cf"

    def run(self, context: ModelContext, params: dict[str, Any]) -> ModelOutput:
        dataset, fold = context.dataset, context.fold
        engine = self._require_engine(context)
        anchor = build_anchor(context, alphas=params.get("anchor_alphas", DEFAULT_ALPHAS))
        dynamics_grid, readout_grid, control = self._grids(params)
        namespace = dataset.content_hash or dataset.dataset_id
        candidates: list[dict[str, Any]] = []
        total_feature_seconds = 0.0
        total_fit_seconds = anchor.fit_seconds
        engine_runs: list[dict[str, Any]] = []

        for dynamics_no, dynamics_cfg in enumerate(dynamics_grid, start=1):
            result = engine.generate(
                fit_x=dataset.X_raw[fold.train_idx],
                eval_x=dataset.X_raw[fold.val_idx],
                fit_indices=fold.train_idx,
                eval_indices=fold.val_idx,
                dynamics_cfg=dynamics_cfg,
                control=control,
                cache_label=f"fold{fold.fold}_validation_dyn{dynamics_no}",
                namespace=namespace,
            )
            total_feature_seconds += result.feature_seconds
            engine_runs.append(
                {"stage": "validation", "dynamics_no": dynamics_no, **result.metadata}
            )
            for readout_cfg in readout_grid:
                cfg = {**dynamics_cfg, **readout_cfg, "control": control}
                started = time.perf_counter()
                readout = _fit_feature_readout(
                    context,
                    cfg,
                    result.fit.cf,
                    anchor.train_oof,
                    anchor.train_oof_mask,
                    dataset.y_var[fold.train_idx],
                )
                prediction = readout.predict_log(anchor.validation_prediction, result.evaluate.cf)
                total_fit_seconds += time.perf_counter() - started
                metrics = validation_metrics(
                    context, prediction, anchor.validation_prediction, readout.projector.rank
                )
                candidates.append(
                    {
                        "cfg": cfg,
                        "prediction": prediction,
                        "validation_metrics": metrics,
                        "feature_dim": readout.projector.rank,
                        "engine_metadata": result.metadata,
                    }
                )
        best = choose_candidate(candidates)
        selected = dict(best["cfg"])
        final_features = engine.generate(
            fit_x=dataset.X_raw[fold.refit_idx],
            eval_x=dataset.X_raw[fold.test_idx],
            fit_indices=fold.refit_idx,
            eval_indices=fold.test_idx,
            dynamics_cfg=selected.copy(),
            control=control,
            cache_label=f"fold{fold.fold}_test_selected_dyn",
            namespace=namespace,
        )
        total_feature_seconds += final_features.feature_seconds
        engine_runs.append({"stage": "test", **final_features.metadata})
        started = time.perf_counter()
        readout = _fit_feature_readout(
            context,
            selected,
            final_features.fit.cf,
            anchor.refit_oof,
            anchor.refit_oof_mask,
            dataset.y_var[fold.refit_idx],
        )
        test_prediction = readout.predict_log(anchor.test_prediction, final_features.evaluate.cf)
        total_fit_seconds += time.perf_counter() - started
        return ModelOutput(
            selected_config=selected,
            validation_prediction=best["prediction"],
            test_prediction=test_prediction,
            anchor_validation_prediction=anchor.validation_prediction,
            anchor_test_prediction=anchor.test_prediction,
            validation_metrics=best["validation_metrics"],
            feature_dim=readout.projector.rank,
            fit_seconds=total_fit_seconds,
            feature_seconds=total_feature_seconds,
            resources={
                **final_features.metadata,
                "model_family": "qiskit_qrc",
                "anchor_alpha": anchor.alpha,
                "cache_hit_final": final_features.cache_hit,
                "engine_runs": engine_runs,
            },
        )


@register_model("phase_osqrc_moe")
class PhaseOSQRCMoEQiskitModel(_QuantumModelBase):
    feature_key = "phase"

    def run(self, context: ModelContext, params: dict[str, Any]) -> ModelOutput:
        dataset, fold = context.dataset, context.fold
        engine = self._require_engine(context)
        anchor = build_anchor(context, alphas=params.get("anchor_alphas", DEFAULT_ALPHAS))
        dynamics_grid, readout_grid, control = self._grids(params)
        namespace = dataset.content_hash or dataset.dataset_id
        candidates: list[dict[str, Any]] = []
        total_feature_seconds = 0.0
        total_fit_seconds = anchor.fit_seconds
        engine_runs: list[dict[str, Any]] = []

        for dynamics_no, dynamics_cfg in enumerate(dynamics_grid, start=1):
            result = engine.generate(
                fit_x=dataset.X_raw[fold.train_idx],
                eval_x=dataset.X_raw[fold.val_idx],
                fit_indices=fold.train_idx,
                eval_indices=fold.val_idx,
                dynamics_cfg=dynamics_cfg,
                control=control,
                cache_label=f"fold{fold.fold}_validation_dyn{dynamics_no}",
                namespace=namespace,
            )
            total_feature_seconds += result.feature_seconds
            engine_runs.append(
                {"stage": "validation", "dynamics_no": dynamics_no, **result.metadata}
            )
            for readout_cfg in readout_grid:
                cfg = {**dynamics_cfg, **readout_cfg, "control": control}
                started = time.perf_counter()
                experts, gate = _fit_feature_phase(
                    context,
                    cfg,
                    result.fit.phase,
                    anchor.train_oof,
                    anchor.train_oof_mask,
                    dataset.y_var[fold.train_idx],
                    dataset.phase_y[fold.train_idx],
                    dataset.G_gate[fold.train_idx],
                )
                prediction = _phase_predict(
                    base=anchor.validation_prediction,
                    features=result.evaluate.phase,
                    gate_features=dataset.G_gate[fold.val_idx],
                    experts=experts,
                    gate=gate,
                    cap=float(cfg.get("cap", 1.0)),
                )
                total_fit_seconds += time.perf_counter() - started
                feature_dim = int(sum(expert.projector.rank for expert in experts))
                metrics = validation_metrics(
                    context, prediction, anchor.validation_prediction, feature_dim
                )
                candidates.append(
                    {
                        "cfg": cfg,
                        "prediction": prediction,
                        "validation_metrics": metrics,
                        "feature_dim": feature_dim,
                        "engine_metadata": result.metadata,
                    }
                )
        best = choose_candidate(candidates)
        selected = dict(best["cfg"])
        final_features = engine.generate(
            fit_x=dataset.X_raw[fold.refit_idx],
            eval_x=dataset.X_raw[fold.test_idx],
            fit_indices=fold.refit_idx,
            eval_indices=fold.test_idx,
            dynamics_cfg=selected.copy(),
            control=control,
            cache_label=f"fold{fold.fold}_test_selected_dyn",
            namespace=namespace,
        )
        total_feature_seconds += final_features.feature_seconds
        engine_runs.append({"stage": "test", **final_features.metadata})
        started = time.perf_counter()
        experts, gate = _fit_feature_phase(
            context,
            selected,
            final_features.fit.phase,
            anchor.refit_oof,
            anchor.refit_oof_mask,
            dataset.y_var[fold.refit_idx],
            dataset.phase_y[fold.refit_idx],
            dataset.G_gate[fold.refit_idx],
        )
        test_prediction = _phase_predict(
            base=anchor.test_prediction,
            features=final_features.evaluate.phase,
            gate_features=dataset.G_gate[fold.test_idx],
            experts=experts,
            gate=gate,
            cap=float(selected.get("cap", 1.0)),
        )
        total_fit_seconds += time.perf_counter() - started
        feature_dim = int(sum(expert.projector.rank for expert in experts))
        return ModelOutput(
            selected_config=selected,
            validation_prediction=best["prediction"],
            test_prediction=test_prediction,
            anchor_validation_prediction=anchor.validation_prediction,
            anchor_test_prediction=anchor.test_prediction,
            validation_metrics=best["validation_metrics"],
            feature_dim=feature_dim,
            fit_seconds=total_fit_seconds,
            feature_seconds=total_feature_seconds,
            resources={
                **final_features.metadata,
                "model_family": "qiskit_qrc_moe",
                "anchor_alpha": anchor.alpha,
                "cache_hit_final": final_features.cache_hit,
                "engine_runs": engine_runs,
            },
        )


