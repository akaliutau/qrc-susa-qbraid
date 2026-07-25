from __future__ import annotations

import logging

from qrc.config import QuantumConfig

from .base import QuantumFeatureEngine


def create_quantum_engine(
    config: QuantumConfig,
    *,
    seed: int,
    logger: logging.Logger,
) -> QuantumFeatureEngine:
    if config.engine == "qiskit_density_matrix":
        from .qiskit_density import QiskitDensityMatrixEngine

        return QiskitDensityMatrixEngine(config=config, seed=seed, logger=logger)
    if config.engine == "qbraid_runtime":
        from .qbraid_runtime import QbraidRuntimeEngine

        return QbraidRuntimeEngine(config=config, seed=seed, logger=logger)
    raise ValueError(
        f"Unknown quantum engine {config.engine!r}. "
        "Implement QuantumFeatureEngine and register it in quantum/factory.py."
    )


