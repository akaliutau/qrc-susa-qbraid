from __future__ import annotations

import time
from typing import Any

import numpy as np

from qrc.metrics import metric_row
from qrc.readouts import fit_scaled_ridge

from .base import ExperimentModel, ModelContext, ModelOutput
from .common import DEFAULT_ALPHAS, build_anchor
from .registry import register_model


@register_model("ar_ridge")
class ARRidgeModel(ExperimentModel):
    def run(self, context: ModelContext, params: dict[str, Any]) -> ModelOutput:
        alphas = params.get("alphas", DEFAULT_ALPHAS)
        anchor = build_anchor(context, alphas=alphas)
        return ModelOutput(
            selected_config={"alpha": anchor.alpha},
            validation_prediction=anchor.validation_prediction,
            test_prediction=anchor.test_prediction,
            anchor_validation_prediction=anchor.validation_prediction,
            anchor_test_prediction=anchor.test_prediction,
            validation_metrics={**anchor.validation_metrics, "selection_score": anchor.validation_metrics["qlike"]},
            feature_dim=context.dataset.X_raw.shape[1],
            fit_seconds=anchor.fit_seconds,
            resources={"model_family": "classical", "anchor": True},
        )


class _RidgeFeatureModel(ExperimentModel):
    feature_name: str

    def _features(self, context: ModelContext) -> np.ndarray:
        return getattr(context.dataset, self.feature_name)

    def run(self, context: ModelContext, params: dict[str, Any]) -> ModelOutput:
        dataset = context.dataset
        fold = context.fold
        features = self._features(context)
        alphas = [float(value) for value in params.get("alphas", DEFAULT_ALPHAS)]
        anchor = build_anchor(context, alphas=params.get("anchor_alphas", DEFAULT_ALPHAS))
        started = time.perf_counter()
        candidates: list[tuple[float, dict[str, float], np.ndarray]] = []
        for alpha in alphas:
            model = fit_scaled_ridge(features[fold.train_idx], dataset.y_log[fold.train_idx], alpha)
            prediction = model.predict(features[fold.val_idx])
            metrics = metric_row(
                y_true_log=dataset.y_log[fold.val_idx],
                y_true_var=dataset.y_var[fold.val_idx],
                y_true_cls=dataset.y_cls[fold.val_idx],
                pred_log=prediction,
                threshold_log_rv=dataset.threshold_log_rv,
                probability_scale=context.probability_scale,
            )
            candidates.append((alpha, metrics, prediction))
        alpha, validation_metrics, validation_prediction = min(candidates, key=lambda item: item[1]["qlike"])
        final = fit_scaled_ridge(features[fold.refit_idx], dataset.y_log[fold.refit_idx], alpha)
        test_prediction = final.predict(features[fold.test_idx])
        return ModelOutput(
            selected_config={"alpha": float(alpha)},
            validation_prediction=validation_prediction,
            test_prediction=test_prediction,
            anchor_validation_prediction=anchor.validation_prediction,
            anchor_test_prediction=anchor.test_prediction,
            validation_metrics={**validation_metrics, "selection_score": validation_metrics["qlike"]},
            feature_dim=features.shape[1],
            fit_seconds=anchor.fit_seconds + (time.perf_counter() - started),
            resources={"model_family": "classical", "anchor_alpha": anchor.alpha},
        )


@register_model("har")
class HARModel(_RidgeFeatureModel):
    feature_name = "B_har"


@register_model("harq")
class HARQModel(_RidgeFeatureModel):
    feature_name = "B_harq"


