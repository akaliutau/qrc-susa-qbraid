from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from qrc.config import QuantumConfig
from qrc.models.common import stable_seed

import qiskit
from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate

import qbraid
from qbraid.runtime import QbraidProvider
from qbraid import transpile as qbraid_transpile

from .base import QuantumFeatureBundle, QuantumFeatureResult, QuantumFeatureEngine
from .qbraid_client import (
    device_metadata,
    execute_programs,
    json_safe,
)
from .qiskit_density import QiskitDensityMatrixEngine
from .qiskit_primitives import derived_observables, line_edges, reservoir_edges


@dataclass(frozen=True)
class MeasurementGroup:
    name: str
    basis: dict[int, str]
    observables: tuple[tuple[str, tuple[int, ...]], ...]


@dataclass(frozen=True)
class HardwareReservoirState:
    cfg: dict[str, Any]
    control: str
    x_mu: float
    x_sd: float
    input_mask: np.ndarray
    phase_mask: np.ndarray
    field_angles: np.ndarray
    interaction_angle: float
    transfer_right: float
    transfer_left: float
    damping: float

    @property
    def q(self) -> int:
        return int(self.cfg["q"])


def observable_labels(q: int) -> list[str]:
    labels = [f"Z{qubit}" for qubit in range(q)]
    for left, right in line_edges(q):
        labels.extend(
            [
                f"XX{left}_{right}",
                f"YY{left}_{right}",
                f"XY{left}_{right}",
                f"YX{left}_{right}",
            ]
        )
    return labels


def measurement_groups(q: int) -> list[MeasurementGroup]:
    groups = [
        MeasurementGroup(
            "z",
            {qubit: "Z" for qubit in range(q)},
            tuple((f"Z{qubit}", (qubit,)) for qubit in range(q)),
        ),
        MeasurementGroup(
            "xx",
            {qubit: "X" for qubit in range(q)},
            tuple((f"XX{left}_{right}", (left, right)) for left, right in line_edges(q)),
        ),
        MeasurementGroup(
            "yy",
            {qubit: "Y" for qubit in range(q)},
            tuple((f"YY{left}_{right}", (left, right)) for left, right in line_edges(q)),
        ),
    ]
    for pair in ("XY", "YX"):
        for parity in (0, 1):
            edges = [edge for pos, edge in enumerate(line_edges(q)) if pos % 2 == parity]
            if not edges:
                continue
            basis: dict[int, str] = {}
            observables: list[tuple[str, tuple[int, ...]]] = []
            for left, right in edges:
                basis[left] = pair[0]
                basis[right] = pair[1]
                observables.append((f"{pair}{left}_{right}", (left, right)))
            groups.append(
                MeasurementGroup(
                    f"{pair.lower()}_{'even' if parity == 0 else 'odd'}",
                    basis,
                    tuple(observables),
                )
            )
    return groups


def expectation_from_counts(
    counts: dict[str, int],
    support: tuple[int, ...],
    *,
    n_classical_bits: int,
) -> float:
    total = int(sum(counts.values()))
    if total <= 0:
        raise ValueError("Counts are empty")
    weighted = 0
    for key, count in counts.items():
        raw_key = str(key).replace(" ", "")
        if raw_key.startswith("0b"):
            bitstring = raw_key[2:].zfill(n_classical_bits)
        elif set(raw_key) <= {"0", "1"}:
            bitstring = raw_key.zfill(n_classical_bits)
        else:
            try:
                bitstring = format(int(raw_key, 0), f"0{n_classical_bits}b")
            except ValueError as exc:
                raise ValueError(f"Unsupported count key {key!r}") from exc
        if len(bitstring) != n_classical_bits:
            raise ValueError(
                f"Count key {key!r} has {len(bitstring)} bits; expected {n_classical_bits}"
            )
        parity = 0
        for qubit in support:
            # Qiskit displays classical bits as c[n-1] ... c[0].
            parity ^= int(bitstring[n_classical_bits - 1 - int(qubit)])
        weighted += (-1 if parity else 1) * int(count)
    return float(weighted / total)


def resolve_measurement_steps(spec: str | list[int], sequence_length: int) -> list[int]:
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive")
    if isinstance(spec, str):
        lowered = spec.strip().lower()
        if lowered == "last":
            return [sequence_length]
        if lowered == "all":
            return list(range(1, sequence_length + 1))
        raise ValueError("measurement_steps must be 'last', 'all', or a list of 1-based steps")
    steps = sorted({int(step) for step in spec})
    if not steps or steps[0] < 1 or steps[-1] > sequence_length:
        raise ValueError(f"measurement_steps must lie in [1, {sequence_length}]")
    return steps



class QbraidRuntimeEngine(QuantumFeatureEngine):
    """Hardware/cloud QRC feature engine using qBraid Runtime.

    The notebook's CPTP channels are mapped in one of two declared ways:

    * ``unitary_only``: only valid after transfer and damping are zero (normally
      ``control='unitary'``). This is a hardware control, not the open-system model.
    * ``reset_dilation``: an exact Stinespring/collision realization using one
      environment qubit that is reset after every channel application.

    Arbitrary Pauli expectations are obtained from basis-rotated shot circuits.
    Measuring every temporal step reproduces the local engine's summary definition;
    measuring only the last step is a cheaper declared approximation.
    """

    name = "qbraid_runtime"

    def __init__(self, *, config: QuantumConfig, seed: int, logger: logging.Logger):
        if int(config.shots) <= 0:
            raise ValueError("qbraid_runtime requires quantum.shots > 0")
        if not config.device_id:
            raise ValueError("qbraid_runtime requires quantum.device_id")
        if config.program_format not in {"qiskit", "qasm3"}:
            raise ValueError("quantum.program_format must be 'qiskit' or 'qasm3'")
        if config.channel_mapping not in {"unitary_only", "reset_dilation"}:
            raise ValueError(
                "quantum.channel_mapping must be 'unitary_only' or 'reset_dilation'"
            )
        if int(config.batch_size) < 1:
            raise ValueError("quantum.batch_size must be positive")
        if config.fit_execution not in {"remote", "local_density"}:
            raise ValueError("quantum.fit_execution must be 'remote' or 'local_density'")
        if int(config.local_fit_shots) < 0:
            raise ValueError("quantum.local_fit_shots cannot be negative")
        if config.run_kwargs.get("preflight"):
            raise ValueError(
                "A preflight submission returns no feature counts. Use the qbraid-healthcheck "
                "command for cost/availability checks, then remove preflight for QRC execution."
            )

        self.config = config
        self.seed = int(seed)
        self.logger = logger
        self.cache_dir = Path(config.cache_dir).expanduser().resolve()
        if config.cache_enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.qiskit_version = str(getattr(qiskit, "__version__", "unknown"))
        self.qbraid_version = str(getattr(qbraid, "__version__", "unknown"))
        self.device = QbraidProvider().get_device(str(config.device_id))
        self.device_info = device_metadata(self.device)
        self._local_engine = None
        if config.fit_execution == "local_density":
            from .qiskit_density import QiskitDensityMatrixEngine

            local_config = replace(
                config,
                engine="qiskit_density_matrix",
                shots=int(config.local_fit_shots),
            )
            self._local_engine = QiskitDensityMatrixEngine(
                config=local_config, seed=self.seed, logger=self.logger
            )

    def _fit_state(
        self,
        x_fit: np.ndarray,
        cfg: dict[str, Any],
        control: str,
    ) -> HardwareReservoirState:
        q = int(cfg["q"])
        if q < 2 or q > 12:
            raise ValueError("qbraid_runtime supports 2-12 system qubits")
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

        nonunitary = max(abs(transfer_right), abs(transfer_left), abs(damping)) > 1e-15
        if self.config.channel_mapping == "unitary_only" and nonunitary:
            raise ValueError(
                "channel_mapping='unitary_only' cannot execute nonzero transfer/damping. "
                "Use model_params.control='unitary', or select channel_mapping='reset_dilation'."
            )
        if self.config.channel_mapping == "reset_dilation" and nonunitary:
            if not self.config.allow_reset:
                raise ValueError(
                    "reset_dilation requires quantum.allow_reset=true. Confirm that the selected "
                    "qBraid device accepts reset instructions before submitting paid jobs."
                )

        required_qubits = q + (1 if self.config.channel_mapping == "reset_dilation" and nonunitary else 0)
        capacity = self.device_info.get("num_qubits")
        if capacity is not None and int(capacity) < required_qubits:
            raise ValueError(
                f"Device {self.config.device_id} reports {capacity} qubits; {required_qubits} required"
            )
        return HardwareReservoirState(
            cfg=dict(cfg),
            control=control,
            x_mu=float(np.mean(x_fit)),
            x_sd=float(max(np.std(x_fit), 1e-6)),
            input_mask=input_mask,
            phase_mask=phase_mask,
            field_angles=field_angles,
            interaction_angle=interaction_angle,
            transfer_right=transfer_right,
            transfer_left=transfer_left,
            damping=damping,
        )

    @staticmethod
    def _channel_angle(probability: float) -> float:
        return float(2.0 * math.asin(math.sqrt(float(np.clip(probability, 0.0, 1.0)))))

    def _apply_directional_transfer(
        self,
        circuit: Any,
        *,
        source: int,
        target: int,
        environment: int,
        probability: float,
    ) -> None:
        if probability <= 0:
            return
        # Trigger a controlled environment rotation only on |source=1,target=0>.
        # The environment-controlled SWAP then moves the excitation. Reset traces
        # out the environment and realizes the same two Kraus operators as the
        # local density-matrix channel.
        circuit.x(target)
        controlled_ry = RYGate(self._channel_angle(probability)).control(2)
        circuit.append(controlled_ry, [source, target, environment])
        circuit.x(target)
        circuit.cswap(environment, source, target)
        circuit.reset(environment)

    def _apply_amplitude_damping(
        self,
        circuit: Any,
        *,
        qubit: int,
        environment: int,
        probability: float,
    ) -> None:
        if probability <= 0:
            return
        circuit.cry(self._channel_angle(probability), qubit, environment)
        circuit.cx(environment, qubit)
        circuit.reset(environment)

    def _append_step(
        self,
        circuit: Any,
        *,
        value: float,
        state: HardwareReservoirState,
        periodic: bool,
        environment: int | None,
    ) -> None:
        normalized = (float(value) - state.x_mu) / state.x_sd
        for qubit in range(state.q):
            theta = float(state.cfg["input_scale"]) * state.input_mask[qubit] * np.tanh(normalized)
            phi = float(state.cfg["phase_scale"]) * state.phase_mask[qubit] * normalized
            circuit.ry(float(theta), qubit)
            circuit.rz(float(phi), qubit)

        edges = reservoir_edges(state.q, periodic)
        for _ in range(int(state.cfg["layers"])):
            for qubit, angle in enumerate(state.field_angles):
                circuit.rz(float(angle), qubit)
            if abs(state.interaction_angle) > 0:
                for left, right in edges:
                    circuit.rxx(float(state.interaction_angle), left, right)
                    circuit.ryy(float(state.interaction_angle), left, right)

            if environment is not None:
                for source, target in edges:
                    self._apply_directional_transfer(
                        circuit,
                        source=source,
                        target=target,
                        environment=environment,
                        probability=state.transfer_right,
                    )
                    self._apply_directional_transfer(
                        circuit,
                        source=target,
                        target=source,
                        environment=environment,
                        probability=state.transfer_left,
                    )
                for qubit in range(state.q):
                    self._apply_amplitude_damping(
                        circuit,
                        qubit=qubit,
                        environment=environment,
                        probability=state.damping,
                    )

    def _build_measurement_circuit(
        self,
        row: np.ndarray,
        *,
        step: int,
        state: HardwareReservoirState,
        periodic: bool,
        group: MeasurementGroup,
    ) -> Any:
        nonunitary = max(
            abs(state.transfer_right), abs(state.transfer_left), abs(state.damping)
        ) > 1e-15
        use_environment = self.config.channel_mapping == "reset_dilation" and nonunitary
        environment = state.q if use_environment else None
        total_qubits = state.q + int(use_environment)
        circuit = QuantumCircuit(total_qubits, state.q)
        for value in np.asarray(row, float)[:step]:
            self._append_step(
                circuit,
                value=float(value),
                state=state,
                periodic=periodic,
                environment=environment,
            )
        for qubit, basis in group.basis.items():
            if basis == "X":
                circuit.h(qubit)
            elif basis == "Y":
                circuit.sdg(qubit)
                circuit.h(qubit)
            elif basis != "Z":
                raise ValueError(f"Unsupported measurement basis {basis!r}")
        circuit.measure(list(range(state.q)), list(range(state.q)))
        circuit.name = (
            f"qrc_{'ring' if periodic else 'open'}_t{step}_{group.name}"
        )
        return circuit

    def _program(self, circuit: Any) -> Any:
        return circuit if self.config.program_format == "qiskit" else qbraid_transpile(circuit, "qasm3")

    def _summary(
        self,
        x: np.ndarray,
        state: HardwareReservoirState,
        *,
        periodic: bool,
        label: str,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        x = np.asarray(x, float)
        steps = resolve_measurement_steps(self.config.measurement_steps, x.shape[1])
        groups = measurement_groups(state.q)
        labels = observable_labels(state.q)
        label_pos = {name: pos for pos, name in enumerate(labels)}
        values = np.full((len(x), len(steps), len(labels)), np.nan, dtype=float)
        descriptors: list[tuple[int, int, MeasurementGroup]] = []
        programs: list[Any] = []
        job_ids: list[str] = []
        submitted_circuits = 0

        def flush() -> None:
            nonlocal programs, descriptors, submitted_circuits
            if not programs:
                return
            counts_batch, ids = execute_programs(
                device=self.device,
                programs=programs,
                shots=int(self.config.shots),
                runtime_options=self.config.runtime_options,
                run_kwargs=self.config.run_kwargs,
            )
            if len(counts_batch) != len(descriptors):
                raise AssertionError("qBraid count batch is misaligned with circuit descriptors")
            for counts, (row_no, step_pos, group) in zip(counts_batch, descriptors):
                for name, support in group.observables:
                    values[row_no, step_pos, label_pos[name]] = expectation_from_counts(
                        counts,
                        support,
                        n_classical_bits=state.q,
                    )
            job_ids.extend(ids)
            submitted_circuits += len(programs)
            self.logger.info(
                "%s: submitted %d/%d expected circuits",
                label,
                submitted_circuits,
                len(x) * len(steps) * len(groups),
            )
            programs = []
            descriptors = []

        for row_no, row in enumerate(x):
            for step_pos, step in enumerate(steps):
                for group in groups:
                    circuit = self._build_measurement_circuit(
                        row,
                        step=step,
                        state=state,
                        periodic=periodic,
                        group=group,
                    )
                    programs.append(self._program(circuit))
                    descriptors.append((row_no, step_pos, group))
                    if len(programs) >= int(self.config.batch_size):
                        flush()
        flush()

        if not np.isfinite(values).all():
            missing = int(np.size(values) - np.isfinite(values).sum())
            raise FloatingPointError(f"Missing {missing} qBraid observable estimates")

        summaries: list[np.ndarray] = []
        for row_no in range(len(x)):
            temporal = np.vstack(
                [derived_observables(values[row_no, step_pos], state.q) for step_pos in range(len(steps))]
            )
            summaries.append(
                np.concatenate([temporal[-1], temporal.mean(axis=0), temporal.std(axis=0)])
            )
        job_digest = hashlib.sha256("\n".join(job_ids).encode("utf-8")).hexdigest()
        metadata = {
            "measurement_steps": steps,
            "measurement_groups": [group.name for group in groups],
            "circuits": submitted_circuits,
            "job_count": len(job_ids),
            "job_ids_sha256": job_digest,
            "job_ids_preview": job_ids[:10],
            "all_job_ids": job_ids,
        }
        return np.asarray(summaries, float), metadata

    def _bundle(
        self,
        x: np.ndarray,
        state: HardwareReservoirState,
        *,
        label: str,
    ) -> tuple[QuantumFeatureBundle, dict[str, Any]]:
        opened, open_meta = self._summary(x, state, periodic=False, label=f"{label} open")
        ring, ring_meta = self._summary(x, state, periodic=True, label=f"{label} ring")
        delta = opened - ring
        relative = delta / (np.abs(opened) + np.abs(ring) + 1e-6)
        return (
            QuantumFeatureBundle(
                cf=np.column_stack([delta, relative]),
                phase=np.column_stack([opened, ring, delta, relative]),
                opened=opened,
                ring=ring,
            ),
            {"open": open_meta, "ring": ring_meta},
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
            "engine": self.name,
            "qiskit_version": self.qiskit_version,
            "qbraid_version": self.qbraid_version,
            "device_id": self.config.device_id,
            "program_format": self.config.program_format,
            "shots": int(self.config.shots),
            "channel_mapping": self.config.channel_mapping,
            "allow_reset": bool(self.config.allow_reset),
            "measurement_steps": self.config.measurement_steps,
            "fit_execution": self.config.fit_execution,
            "local_fit_shots": int(self.config.local_fit_shots),
            "runtime_options": self.config.runtime_options,
            "run_kwargs": self.config.run_kwargs,
            "dynamics_cfg": dynamics_cfg,
            "control": control,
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

    def _base_metadata(
        self,
        *,
        dynamics_cfg: dict[str, Any],
        control: str,
        execution: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        execution = execution or {}
        all_ids: list[str] = []
        circuits = 0
        for split_meta in execution.values():
            if not isinstance(split_meta, dict):
                continue
            for topology_meta in split_meta.values():
                if not isinstance(topology_meta, dict):
                    continue
                circuits += int(topology_meta.get("circuits", 0))
                all_ids.extend(str(value) for value in topology_meta.get("all_job_ids", []))
        digest = hashlib.sha256("\n".join(all_ids).encode("utf-8")).hexdigest()
        return {
            "engine": self.name,
            "qiskit_version": self.qiskit_version,
            "qbraid_version": self.qbraid_version,
            "device_id": self.config.device_id,
            "device_metadata": self.device_info,
            "shots": int(self.config.shots),
            "qubits": int(dynamics_cfg["q"]),
            "control": control,
            "channel_mapping": self.config.channel_mapping,
            "allow_reset": bool(self.config.allow_reset),
            "program_format": self.config.program_format,
            "measurement_steps": self.config.measurement_steps,
            "fit_execution": self.config.fit_execution,
            "local_fit_shots": int(self.config.local_fit_shots),
            "circuits": circuits,
            "job_count": len(all_ids),
            "job_ids_sha256": digest,
            "job_ids_preview": all_ids[:20],
            "runtime_options": json_safe(self.config.runtime_options),
            "run_kwargs": json_safe(self.config.run_kwargs),
            "hardware_feature_semantics": (
                "same_temporal_summary" if self.config.measurement_steps == "all" else "last_state_proxy"
            ),
            # Full IDs are retained in the operational feature cache metadata,
            # not expanded into result.json.
            "execution": {
                split: {
                    topology: {
                        key: value
                        for key, value in topology_meta.items()
                        if key != "all_job_ids"
                    }
                    for topology, topology_meta in split_meta.items()
                }
                for split, split_meta in execution.items()
            },
        }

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
            with np.load(cache_path, allow_pickle=False) as payload:
                fit = self._load_bundle(payload, "fit")
                evaluate = self._load_bundle(payload, "eval")
                metadata = json.loads(str(payload["metadata_json"].item()))
            metadata.pop("all_job_ids", None)
            metadata["cache_key"] = key
            return QuantumFeatureResult(
                fit=fit,
                evaluate=evaluate,
                feature_seconds=0.0,
                cache_hit=True,
                metadata=metadata,
            )

        started = time.perf_counter()
        state = self._fit_state(fit_x, dynamics_cfg, control)
        if self.config.fit_execution == "remote":
            fit, fit_meta = self._bundle(fit_x, state, label=f"{cache_label} fit")
        else:
            assert self._local_engine is not None
            # The local engine uses the same seed tag, masks, dynamics, controls,
            # and temporal-step definition as this connector. One dummy evaluation
            # row satisfies the engine contract; only the fit bundle is retained.
            local_result = self._local_engine.generate(
                fit_x=fit_x,
                eval_x=fit_x[:1],
                fit_indices=fit_indices,
                eval_indices=np.asarray(fit_indices[:1], dtype=int),
                dynamics_cfg=dynamics_cfg,
                control=control,
                cache_label=f"{cache_label}_localfit",
                namespace=namespace,
            )
            fit = local_result.fit
            fit_meta = {
                "local_density": {
                    "circuits": 0,
                    "job_count": 0,
                    "all_job_ids": [],
                    "engine_metadata": local_result.metadata,
                    "feature_seconds": local_result.feature_seconds,
                    "cache_hit": local_result.cache_hit,
                }
            }
        evaluate, eval_meta = self._bundle(eval_x, state, label=f"{cache_label} eval")
        elapsed = time.perf_counter() - started
        execution = {"fit": fit_meta, "evaluate": eval_meta}
        metadata = self._base_metadata(
            dynamics_cfg=dynamics_cfg,
            control=control,
            execution=execution,
        )
        metadata["cache_key"] = key

        if self.config.cache_enabled:
            # Cache metadata includes every provider job ID for retrieval/audit,
            # while result.json receives only a digest and preview.
            full_cache_metadata = dict(metadata)
            full_cache_metadata["all_job_ids"] = [
                job_id
                for split_meta in execution.values()
                for topology_meta in split_meta.values()
                for job_id in topology_meta.get("all_job_ids", [])
            ]
            temporary = cache_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                **self._save_bundle("fit", fit),
                **self._save_bundle("eval", evaluate),
                metadata_json=np.asarray(json.dumps(full_cache_metadata, sort_keys=True)),
            )
            temporary.replace(cache_path)
        return QuantumFeatureResult(
            fit=fit,
            evaluate=evaluate,
            feature_seconds=elapsed,
            cache_hit=False,
            metadata=metadata,
        )


