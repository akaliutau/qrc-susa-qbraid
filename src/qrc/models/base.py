from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qrc.config import RunConfig
from qrc.data import Dataset
from qrc.splits import OuterFold


@dataclass
class ModelContext:
    config: RunConfig
    dataset: Dataset
    fold: OuterFold
    logger: logging.Logger
    quantum_engine: Any = None

    @property
    def probability_scale(self) -> float:
        return max(float(np.std(self.dataset.y_log[self.fold.train_idx])), 1e-6)


@dataclass
class ModelOutput:
    selected_config: dict[str, Any]
    validation_prediction: np.ndarray
    test_prediction: np.ndarray
    anchor_validation_prediction: np.ndarray
    anchor_test_prediction: np.ndarray
    validation_metrics: dict[str, Any]
    feature_dim: int
    fit_seconds: float = 0.0
    feature_seconds: float = 0.0
    resources: dict[str, Any] = field(default_factory=dict)


class ExperimentModel(ABC):
    name: str

    @abstractmethod
    def run(self, context: ModelContext, params: dict[str, Any]) -> ModelOutput:
        raise NotImplementedError


