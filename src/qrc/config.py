from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SplitConfig:
    n_folds: int = 3
    train_fraction: float | None = None
    validation_fraction: float | None = None
    purge_gap: int | None = None


@dataclass(frozen=True)
class RuntimeConfig:
    oof_splits: int = 6
    bootstrap_samples: int = 2000
    max_opt_iter: int = 250
    verify_hashes: bool = True


@dataclass(frozen=True)
class QuantumConfig:
    """Quantum feature execution configuration.
    Currently, 2 options are supported:
    ``qiskit_density_matrix`` preserves the exact local DensityMatrix/Kraus implementation.
    ``qbraid_runtime`` submits hardware-executable Qiskit circuits through qBraid Runtime.

    qBraid-specific fields are ignored when the local engine is selected.
    """

    engine: str = "qiskit_density_matrix"
    shots: int = 0
    cache_enabled: bool = True
    cache_dir: str = ".qrc_cache"

    # qBraid Runtime target and submission settings.
    device_id: str | None = None
    program_format: str = "qiskit"  # qiskit | qasm3
    batch_size: int = 20
    runtime_options: dict[str, Any] = field(default_factory=dict)
    run_kwargs: dict[str, Any] = field(default_factory=dict)

    # Hardware mapping of the notebook's open-system channels.
    # - unitary_only: requires zero transfer/damping after applying control.
    # - reset_dilation: exact CPTP realization using one resettable environment qubit.
    channel_mapping: str = "unitary_only"
    allow_reset: bool = False

    # Whether fit/refit reservoir features are also submitted remotely.
    # local_density is the recommended QPU mode: training features are generated
    # locally with the same frozen masks/dynamics and only validation/test features
    # are obtained from qBraid.
    fit_execution: str = "remote"  # remote | local_density
    local_fit_shots: int = 0

    # Measuring all temporal states reproduces the simulator feature definition,
    # but costs sequence_length times more circuits. "last" keeps the same output
    # shape while mean=last and std=0, and is intended only for smoke/QPU studies.
    measurement_steps: str | list[int] = "all"


@dataclass(frozen=True)
class RunConfig:
    dataset_dir: str
    output_root: str = "runs"
    model: str = "ar_ridge"
    fold: int = 1
    run_id: str | None = None
    seed: int = 42
    split: SplitConfig = field(default_factory=SplitConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    quantum: QuantumConfig = field(default_factory=QuantumConfig)
    model_params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "RunConfig":
        payload = json.loads(Path(path).read_text())
        return cls(
            dataset_dir=payload["dataset_dir"],
            output_root=payload.get("output_root", "runs"),
            model=payload.get("model", "ar_ridge"),
            fold=int(payload.get("fold", 1)),
            run_id=payload.get("run_id"),
            seed=int(payload.get("seed", 42)),
            split=SplitConfig(**payload.get("split", {})),
            runtime=RuntimeConfig(**payload.get("runtime", {})),
            quantum=QuantumConfig(**payload.get("quantum", {})),
            model_params=dict(payload.get("model_params", {})),
        )

    def with_overrides(
        self,
        *,
        model: str | None = None,
        fold: int | None = None,
        run_id: str | None = None,
        output_root: str | None = None,
    ) -> "RunConfig":
        return RunConfig(
            dataset_dir=self.dataset_dir,
            output_root=output_root or self.output_root,
            model=model or self.model,
            fold=self.fold if fold is None else int(fold),
            run_id=run_id if run_id is not None else self.run_id,
            seed=self.seed,
            split=self.split,
            runtime=self.runtime,
            quantum=self.quantum,
            model_params=self.model_params,
        )


