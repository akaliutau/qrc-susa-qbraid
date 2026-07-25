from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class QuantumFeatureBundle:
    cf: np.ndarray
    phase: np.ndarray
    opened: np.ndarray
    ring: np.ndarray


@dataclass(frozen=True)
class QuantumFeatureResult:
    fit: QuantumFeatureBundle
    evaluate: QuantumFeatureBundle
    feature_seconds: float
    cache_hit: bool
    metadata: dict[str, Any]


class QuantumFeatureEngine(Protocol):
    """Stable seam between statistical models and quantum execution.

    A future qBraid/QPU adapter only needs to implement this protocol. The model
    and evaluation layers do not depend on backend-specific job objects.
    """

    name: str

    def generate(
        self,
        *,
        fit_x: np.ndarray,
        eval_x: np.ndarray,
        fit_indices: np.ndarray,
        eval_indices: np.ndarray,
        dynamics_cfg: dict[str, Any],
        control: str,
        cache_label: str,
        namespace: str,
    ) -> QuantumFeatureResult:
        ...


