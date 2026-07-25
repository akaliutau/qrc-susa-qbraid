from __future__ import annotations

import hashlib
import logging
import tempfile
from typing import Any

import numpy as np
from qbraid import QbraidProvider
from qbraid import transpile as qbraid_transpile
from tqdm.auto import tqdm

from .config import QuantumConfig
from .quantum.qbraid_client import (
    device_metadata,
    execute_programs,
    json_safe,
)


def _qiskit_circuit() -> Any:
    from qiskit import QuantumCircuit
    circuit = QuantumCircuit(2, 2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])
    return circuit


def list_qbraid_devices(
    *,
    device_type: str | None = None,
    status: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    devices = QbraidProvider().get_devices()
    rows: list[dict[str, Any]] = []
    for device in tqdm(devices):
        row = device_metadata(device)
        #print(row)
        observed_type = "SIMULATOR" if row.get("simulator") else "QPU"
        observed_status = str(row.get("status", "")).upper()
        if device_type and observed_type != device_type.upper():
            continue
        if status and observed_status != status.upper():
            continue
        rows.append(row)
        if limit is not None and len(rows) >= int(limit):
            break
    return rows


def bell_healthcheck(
    *,
    device_id: str,
    shots: int,
    program_format: str = "qiskit",
    runtime_options: dict[str, Any] | None = None,
    run_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if int(shots) <= 0:
        raise ValueError("shots must be positive")
    device = QbraidProvider().get_device(device_id)
    circuit = _qiskit_circuit()
    if program_format == "qasm3":
        program = qbraid_transpile(circuit, "qasm3")
    elif program_format == "qiskit":
        program = circuit
    else:
        raise ValueError("program_format must be 'qiskit' or 'qasm3'")

    kwargs = dict(run_kwargs or {})
    preflight = bool(kwargs.get("preflight", False))
    if preflight:
        submit_kwargs = dict(kwargs)
        if runtime_options:
            submit_kwargs["runtime_options"] = dict(runtime_options)
        submission = device.run(program, shots=int(shots), **submit_kwargs)
        jobs = submission if isinstance(submission, (list, tuple)) else [submission]
        metadata = []
        ids = []
        for job in jobs:
            value = getattr(job, "id", None)
            if callable(value):
                value = value()
            if value is not None:
                ids.append(str(value))
            waiter = getattr(job, "wait_for_final_state", None)
            if callable(waiter):
                waiter()
            try:
                metadata.append(json_safe(job.metadata()))
            except Exception:
                metadata.append({})
        return {
            "mode": "preflight",
            "device_id": device_id,
            "device_metadata": device_metadata(device),
            "shots": int(shots),
            "program_format": program_format,
            "job_ids": ids,
            "job_metadata": metadata,
        }

    counts_batch, ids = execute_programs(
        device=device,
        programs=[program],
        shots=int(shots),
        runtime_options=runtime_options,
        run_kwargs=kwargs,
    )
    counts = counts_batch[0]
    total = max(sum(counts.values()), 1)
    bell_probability = float((counts.get("00", 0) + counts.get("11", 0)) / total)
    return {
        "mode": "execution",
        "device_id": device_id,
        "device_metadata": device_metadata(device),
        "shots": int(shots),
        "program_format": program_format,
        "job_ids": ids,
        "counts": counts,
        "bell_subspace_probability": bell_probability,
        "passed": bool(bell_probability >= 0.80),
    }


def reservoir_healthcheck(
    *,
    device_id: str,
    shots: int,
    sequence: list[float],
    q: int,
    control: str,
    channel_mapping: str,
    allow_reset: bool,
    program_format: str,
    batch_size: int,
    measurement_steps: str | list[int],
    runtime_options: dict[str, Any] | None,
    run_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    if not sequence:
        raise ValueError("sequence must contain at least one value")
    from .quantum.qbraid_runtime import QbraidRuntimeEngine

    with tempfile.TemporaryDirectory(prefix="qrcbench-qbraid-smoke-") as temporary:
        config = QuantumConfig(
            engine="qbraid_runtime",
            shots=int(shots),
            cache_enabled=False,
            cache_dir=temporary,
            device_id=device_id,
            program_format=program_format,
            batch_size=int(batch_size),
            runtime_options=dict(runtime_options or {}),
            run_kwargs=dict(run_kwargs or {}),
            channel_mapping=channel_mapping,
            allow_reset=bool(allow_reset),
            measurement_steps=measurement_steps,
        )
        logger = logging.getLogger("qrcbench.qbraid_smoke")
        engine = QbraidRuntimeEngine(config=config, seed=42, logger=logger)
        row = np.asarray(sequence, dtype=float).reshape(1, -1)
        dynamics = {
            "q": int(q),
            "layers": 1,
            "input_scale": 0.55,
            "phase_scale": 0.25,
            "interaction_angle": 0.24,
            "field_scale": 0.12,
            "transfer_right": 0.10,
            "transfer_left": 0.02,
            "damping": 0.01,
        }
        result = engine.generate(
            fit_x=row,
            eval_x=row,
            fit_indices=np.asarray([0], dtype=int),
            eval_indices=np.asarray([1], dtype=int),
            dynamics_cfg=dynamics,
            control=control,
            cache_label="reservoir_healthcheck",
            namespace=hashlib.sha256(row.tobytes()).hexdigest(),
        )
        return {
            "device_id": device_id,
            "sequence": [float(value) for value in sequence],
            "control": control,
            "channel_mapping": channel_mapping,
            "allow_reset": bool(allow_reset),
            "fit_shapes": {
                "cf": list(result.fit.cf.shape),
                "phase": list(result.fit.phase.shape),
                "opened": list(result.fit.opened.shape),
                "ring": list(result.fit.ring.shape),
            },
            "finite_features": bool(
                np.isfinite(result.fit.cf).all() and np.isfinite(result.evaluate.cf).all()
            ),
            "cf_preview": result.fit.cf[0, : min(12, result.fit.cf.shape[1])].tolist(),
            "metadata": result.metadata,
        }


