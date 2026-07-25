from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from tqdm.auto import tqdm

from qrc.config import QuantumConfig
from qrc.models.common import stable_seed

from .base import QuantumFeatureBundle, QuantumFeatureResult, QuantumFeatureEngine
from .qiskit_primitives import (
    QiskitReservoirState,
    amplitude_damping_channel,
    build_layer_operator,
    build_observable_matrices,
    derived_observables,
    directional_transfer_channel,
    reservoir_edges,
    tensor_local_unitaries,
)

import qiskit
from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate, RZGate
from qiskit.quantum_info import DensityMatrix, Kraus, Operator, SparsePauliOp


def _resolve_measurement_steps(spec: str | list[int], sequence_length: int) -> set[int]:
    if isinstance(spec, str):
        lowered = spec.strip().lower()
        if lowered == "all":
            return set(range(1, sequence_length + 1))
        if lowered == "last":
            return {sequence_length}
        raise ValueError("measurement_steps must be 'all', 'last', or a list of steps")
    steps = {int(step) for step in spec}
    if not steps or min(steps) < 1 or max(steps) > sequence_length:
        raise ValueError(f"measurement_steps must lie in [1, {sequence_length}]")
    return steps


class QiskitDensityMatrixEngine(QuantumFeatureEngine):
    name = "qiskit_density_matrix"

    def __init__(self, *, config: QuantumConfig, seed: int, logger: logging.Logger):
        self.config = config
        self.seed = int(seed)
        self.logger = logger
        self.cache_dir = Path(config.cache_dir).expanduser().resolve()
        if config.cache_enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.version = str(getattr(qiskit, "__version__", "unknown"))

    def _fit_state(
        self,
        x_fit: np.ndarray,
        cfg: dict[str, Any],
        control: str,
    ) -> QiskitReservoirState:
        q = int(cfg["q"])
        if q < 2 or q > 6:
            raise ValueError("Density-matrix execution supports 2-6 qubits")
        rng = np.random.default_rng(
            stable_seed(self.seed, f"qiskit-{json.dumps(cfg, sort_keys=True)}-{control}")
        )
        input_mask = rng.normal(0.0, 1.0, size=q)
        phase_mask = rng.normal(0.0, 1.0, size=q)
        field_angles = float(cfg["field_scale"]) * rng.normal(0.0, 1.0, size=q)

        interaction_angle = float(cfg["interaction_angle"])
        transfer_right = float(cfg["transfer_right"])
        transfer_left = float(cfg["transfer_left"])
        damping = float(cfg["damping"])
        if control == "symmetric":
            average = 0.5 * (transfer_right + transfer_left)
            transfer_right = transfer_left = average
        elif control == "unitary":
            transfer_right = transfer_left = damping = 0.0
        elif control == "no_coupling":
            interaction_angle = transfer_right = transfer_left = 0.0
        elif control != "full":
            raise ValueError(f"Unknown Qiskit control: {control}")

        labels, matrices = build_observable_matrices(q, SparsePauliOp)
        state = QiskitReservoirState(
            cfg=dict(cfg),
            control=control,
            x_mu=float(np.mean(x_fit)),
            x_sd=float(max(np.std(x_fit), 1e-6)),
            input_mask=input_mask,
            phase_mask=phase_mask,
            open_layer=build_layer_operator(
                q, field_angles, interaction_angle, False, QuantumCircuit, Operator
            ),
            ring_layer=build_layer_operator(
                q, field_angles, interaction_angle, True, QuantumCircuit, Operator
            ),
            transfer_right_channel=directional_transfer_channel(transfer_right, Kraus),
            transfer_left_channel=directional_transfer_channel(transfer_left, Kraus),
            damping_channel=amplitude_damping_channel(damping, Kraus),
            observable_labels=labels,
            observable_matrices=matrices,
        )
        self._physical_audit(state)
        return state

    @staticmethod
    def _physical_audit(state: QiskitReservoirState) -> None:
        checks = [
            state.open_layer.is_unitary(),
            state.ring_layer.is_unitary(),
            state.transfer_right_channel.is_cptp(),
            state.transfer_left_channel.is_cptp(),
            state.damping_channel.is_cptp(),
        ]
        if not all(bool(value) for value in checks):
            raise AssertionError("Qiskit reservoir physical-validity audit failed")

    def _input_operator(self, input_value: float, state: QiskitReservoirState) -> Any:
        normalized = (float(input_value) - state.x_mu) / state.x_sd
        local = []
        for qubit in range(state.q):
            theta = float(state.cfg["input_scale"]) * state.input_mask[qubit] * np.tanh(normalized)
            phi = float(state.cfg["phase_scale"]) * state.phase_mask[qubit] * normalized
            local.append(RZGate(phi).to_matrix() @ RYGate(theta).to_matrix())
        return Operator(tensor_local_unitaries(local))

    def _observable_expectations(
        self,
        density_matrix: Any,
        matrices: Sequence[np.ndarray],
        rng: np.random.Generator,
    ) -> np.ndarray:
        rho = np.asarray(density_matrix.data, complex)
        values = np.array([np.real(np.trace(rho @ matrix)) for matrix in matrices], float)
        values = np.clip(values, -1.0, 1.0)
        if self.config.shots > 0:
            probabilities = np.clip((1.0 + values) / 2.0, 0.0, 1.0)
            plus = rng.binomial(int(self.config.shots), probabilities)
            values = 2.0 * plus / int(self.config.shots) - 1.0
        return values

    def _summary(
        self,
        x: np.ndarray,
        state: QiskitReservoirState,
        *,
        periodic: bool,
        seed: int,
        label: str,
    ) -> np.ndarray:
        x = np.asarray(x, float)
        edges = reservoir_edges(state.q, periodic)
        layer = state.ring_layer if periodic else state.open_layer
        rng = np.random.default_rng(seed)
        summaries: list[np.ndarray] = []
        selected_steps = _resolve_measurement_steps(self.config.measurement_steps, x.shape[1])
        for row_no, row in enumerate(x, start=1):
            rho = DensityMatrix.from_label("0" * state.q)
            temporal: list[np.ndarray] = []
            for step_no, value in enumerate(row, start=1):
                rho = rho.evolve(self._input_operator(float(value), state))
                for _ in range(int(state.cfg["layers"])):
                    rho = rho.evolve(layer)
                    for source, target in edges:
                        rho = rho.evolve(state.transfer_right_channel, qargs=[source, target])
                        rho = rho.evolve(state.transfer_left_channel, qargs=[target, source])
                    for qubit in range(state.q):
                        rho = rho.evolve(state.damping_channel, qargs=[qubit])
                if step_no in selected_steps:
                    raw = self._observable_expectations(rho, state.observable_matrices, rng)
                    temporal.append(derived_observables(raw, state.q))
            temporal_array = np.vstack(temporal)
            summaries.append(
                np.concatenate(
                    [temporal_array[-1], temporal_array.mean(axis=0), temporal_array.std(axis=0)]
                )
            )
        result = np.asarray(summaries, float)
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite Qiskit reservoir features")
        return result

    def _bundle(
        self,
        x: np.ndarray,
        state: QiskitReservoirState,
        *,
        seed: int,
        label: str,
    ) -> QuantumFeatureBundle:
        opened = self._summary(x, state, periodic=False, seed=seed + 11, label=f"{label} open")
        ring = self._summary(x, state, periodic=True, seed=seed + 29, label=f"{label} ring")
        delta = opened - ring
        relative = delta / (np.abs(opened) + np.abs(ring) + 1e-6)
        return QuantumFeatureBundle(
            cf=np.column_stack([delta, relative]),
            phase=np.column_stack([opened, ring, delta, relative]),
            opened=opened,
            ring=ring,
        )

    def _cache_key(
        self,
        *,
        fit_indices: np.ndarray,
        eval_indices: np.ndarray,
        dynamics_cfg: dict[str, Any],
        control: str,
        namespace: str,
    ) -> str:
        payload = {
            "namespace": namespace,
            "qiskit_version": self.version,
            "engine": self.name,
            "dynamics_cfg": dynamics_cfg,
            "control": control,
            "shots": int(self.config.shots),
            "measurement_steps": self.config.measurement_steps,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8"))
        digest.update(np.asarray(fit_indices, dtype=np.int64).tobytes())
        digest.update(np.asarray(eval_indices, dtype=np.int64).tobytes())
        return digest.hexdigest()[:24]

    @staticmethod
    def _save_bundle(prefix: str, bundle: QuantumFeatureBundle) -> dict[str, np.ndarray]:
        return {
            f"{prefix}_cf": bundle.cf,
            f"{prefix}_phase": bundle.phase,
            f"{prefix}_opened": bundle.opened,
            f"{prefix}_ring": bundle.ring,
        }

    @staticmethod
    def _load_bundle(payload: Any, prefix: str) -> QuantumFeatureBundle:
        return QuantumFeatureBundle(
            cf=np.asarray(payload[f"{prefix}_cf"], float),
            phase=np.asarray(payload[f"{prefix}_phase"], float),
            opened=np.asarray(payload[f"{prefix}_opened"], float),
            ring=np.asarray(payload[f"{prefix}_ring"], float),
        )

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
        key = self._cache_key(
            fit_indices=fit_indices,
            eval_indices=eval_indices,
            dynamics_cfg=dynamics_cfg,
            control=control,
            namespace=namespace,
        )
        cache_path = self.cache_dir / f"{cache_label}_{control}_{key}.npz"
        if self.config.cache_enabled and cache_path.exists():
            with np.load(cache_path) as payload:
                fit = self._load_bundle(payload, "fit")
                evaluate = self._load_bundle(payload, "eval")
            return QuantumFeatureResult(
                fit=fit,
                evaluate=evaluate,
                feature_seconds=0.0,
                cache_hit=True,
                metadata=self._metadata(dynamics_cfg, control),
            )

        started = time.perf_counter()
        state = self._fit_state(fit_x, dynamics_cfg, control)
        fit = self._bundle(
            fit_x,
            state,
            seed=stable_seed(self.seed, f"{cache_label}-{control}-fit"),
            label=f"{cache_label} fit",
        )
        evaluate = self._bundle(
            eval_x,
            state,
            seed=stable_seed(self.seed, f"{cache_label}-{control}-eval"),
            label=f"{cache_label} eval",
        )
        elapsed = time.perf_counter() - started
        if self.config.cache_enabled:
            temporary = cache_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                **self._save_bundle("fit", fit),
                **self._save_bundle("eval", evaluate),
            )
            temporary.replace(cache_path)
        return QuantumFeatureResult(
            fit=fit,
            evaluate=evaluate,
            feature_seconds=elapsed,
            cache_hit=False,
            metadata=self._metadata(dynamics_cfg, control),
        )

    def _metadata(self, dynamics_cfg: dict[str, Any], control: str) -> dict[str, Any]:
        return {
            "engine": self.name,
            "qiskit_version": self.version,
            "shots": int(self.config.shots),
            "qubits": int(dynamics_cfg["q"]),
            "control": control,
            "physical_checks_pass": True,
            "measurement_steps": self.config.measurement_steps,
        }


