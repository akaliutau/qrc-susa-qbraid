from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

EPS = 1e-12


def pauli_label(n_qubits: int, operations: dict[int, str]) -> str:
    label = ["I"] * n_qubits
    for qubit, operation in operations.items():
        label[n_qubits - 1 - int(qubit)] = operation
    return "".join(label)


def line_edges(q: int) -> list[tuple[int, int]]:
    return [(pos, pos + 1) for pos in range(q - 1)]


def reservoir_edges(q: int, periodic: bool) -> list[tuple[int, int]]:
    edges = line_edges(q)
    return edges + ([(q - 1, 0)] if periodic and q > 2 else [])


def directional_transfer_channel(probability: float, Kraus: Any) -> Any:
    p = float(np.clip(probability, 0.0, 1.0))
    k0 = np.eye(4, dtype=complex)
    k0[1, 1] = math.sqrt(1.0 - p)
    k1 = np.zeros((4, 4), dtype=complex)
    k1[2, 1] = math.sqrt(p)
    return Kraus([k0, k1])


def amplitude_damping_channel(probability: float, Kraus: Any) -> Any:
    p = float(np.clip(probability, 0.0, 1.0))
    k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - p)]], dtype=complex)
    k1 = np.array([[0.0, math.sqrt(p)], [0.0, 0.0]], dtype=complex)
    return Kraus([k0, k1])


def tensor_local_unitaries(local_matrices: Sequence[np.ndarray]) -> np.ndarray:
    result = np.asarray(local_matrices[-1], complex)
    for matrix in reversed(local_matrices[:-1]):
        result = np.kron(result, np.asarray(matrix, complex))
    return result


def build_layer_operator(
    q: int,
    field_angles: np.ndarray,
    interaction_angle: float,
    periodic: bool,
    QuantumCircuit: Any,
    Operator: Any,
) -> Any:
    circuit = QuantumCircuit(q)
    for qubit, angle in enumerate(field_angles):
        circuit.rz(float(angle), qubit)
    if abs(interaction_angle) > 0:
        for left, right in reservoir_edges(q, periodic):
            circuit.rxx(float(interaction_angle), left, right)
            circuit.ryy(float(interaction_angle), left, right)
    return Operator(circuit)


def build_observable_matrices(q: int, SparsePauliOp: Any) -> tuple[list[str], list[np.ndarray]]:
    labels: list[str] = []
    matrices: list[np.ndarray] = []
    for qubit in range(q):
        label = pauli_label(q, {qubit: "Z"})
        labels.append(f"Z{qubit}")
        matrices.append(SparsePauliOp.from_list([(label, 1.0)]).to_matrix())
    for left, right in line_edges(q):
        for pair in ["XX", "YY", "XY", "YX"]:
            label = pauli_label(q, {left: pair[0], right: pair[1]})
            labels.append(f"{pair}{left}_{right}")
            matrices.append(SparsePauliOp.from_list([(label, 1.0)]).to_matrix())
    return labels, matrices


def derived_observables(raw: np.ndarray, q: int) -> np.ndarray:
    z = np.asarray(raw, float)[:q]
    occupancy = np.clip((1.0 - z) / 2.0, 0.0, 1.0)
    cursor = q
    coherence: list[float] = []
    current: list[float] = []
    for _ in line_edges(q):
        xx, yy, xy, yx = raw[cursor : cursor + 4]
        cursor += 4
        coherence.append(0.5 * (xx + yy))
        current.append(0.5 * (xy - yx))
    total = max(float(occupancy.sum()), EPS)
    normalized = occupancy / total
    ipr = float(np.sum(normalized**2))
    entropy = float(-np.sum(normalized * np.log(normalized + EPS)))
    boundary = np.array([occupancy[0], occupancy[-1], occupancy[-1] - occupancy[0]], float)
    return np.concatenate(
        [occupancy, np.asarray(coherence), np.asarray(current), boundary, [ipr, entropy]]
    )


@dataclass
class QiskitReservoirState:
    cfg: dict[str, Any]
    control: str
    x_mu: float
    x_sd: float
    input_mask: np.ndarray
    phase_mask: np.ndarray
    open_layer: Any
    ring_layer: Any
    transfer_right_channel: Any
    transfer_left_channel: Any
    damping_channel: Any
    observable_labels: list[str]
    observable_matrices: list[np.ndarray]

    @property
    def q(self) -> int:
        return int(self.cfg["q"])


