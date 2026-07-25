from __future__ import annotations

from typing import Any

import numpy as np

from .base import ExperimentModel, ModelContext, ModelOutput
from .common import validation_metrics
from .registry import create_model, register_model


def _weight_grid(points: int) -> list[tuple[float, float]]:
    values = np.linspace(0.0, 1.0, int(points))
    return [
        (float(left), float(right))
        for left in values
        for right in values
        if left + right <= 1.0 + 1e-12
    ]


class _SparsePortfolio(ExperimentModel):
    left_model: str
    right_model: str

    def run(self, context: ModelContext, params: dict[str, Any]) -> ModelOutput:
        left_params = dict(params.get("left_params", {}))
        right_params = dict(params.get("right_params", {}))
        left = create_model(self.left_model).run(context, left_params)
        right = create_model(self.right_model).run(context, right_params)

        if not np.allclose(left.anchor_validation_prediction, right.anchor_validation_prediction):
            raise AssertionError("Portfolio children use inconsistent validation anchors")
        if not np.allclose(left.anchor_test_prediction, right.anchor_test_prediction):
            raise AssertionError("Portfolio children use inconsistent test anchors")
        anchor_val = left.anchor_validation_prediction
        anchor_test = left.anchor_test_prediction

        candidates: list[dict[str, Any]] = []
        for left_weight, right_weight in _weight_grid(int(params.get("grid_points", 21))):
            prediction = (
                anchor_val
                + left_weight * (left.validation_prediction - anchor_val)
                + right_weight * (right.validation_prediction - anchor_val)
            )
            feature_dim = left.feature_dim + right.feature_dim
            metrics = validation_metrics(context, prediction, anchor_val, feature_dim)
            candidates.append(
                {
                    "left_weight": left_weight,
                    "right_weight": right_weight,
                    "prediction": prediction,
                    "validation_metrics": metrics,
                }
            )
        best = min(
            candidates,
            key=lambda row: (
                row["validation_metrics"]["selection_score"],
                row["validation_metrics"]["qlike"],
            ),
        )
        test_prediction = (
            anchor_test
            + best["left_weight"] * (left.test_prediction - anchor_test)
            + best["right_weight"] * (right.test_prediction - anchor_test)
        )
        return ModelOutput(
            selected_config={
                "left_model": self.left_model,
                "right_model": self.right_model,
                "left_weight": best["left_weight"],
                "right_weight": best["right_weight"],
                "left_selected_config": left.selected_config,
                "right_selected_config": right.selected_config,
            },
            validation_prediction=best["prediction"],
            test_prediction=test_prediction,
            anchor_validation_prediction=anchor_val,
            anchor_test_prediction=anchor_test,
            validation_metrics=best["validation_metrics"],
            feature_dim=left.feature_dim + right.feature_dim,
            fit_seconds=left.fit_seconds + right.fit_seconds,
            feature_seconds=left.feature_seconds + right.feature_seconds,
            resources={
                "model_family": "sparse_portfolio",
                "left_resources": left.resources,
                "right_resources": right.resources,
            },
        )


@register_model("sparse_qrc_portfolio")
class SparseClassicalPortfolio(_SparsePortfolio):
    left_model = "sc_rc"
    right_model = "phase_rc_moe"


@register_model("sparse_qiskit_qrc_portfolio")
class SparseQiskitPortfolio(_SparsePortfolio):
    left_model = "sc_osqrc"
    right_model = "phase_osqrc_moe"


