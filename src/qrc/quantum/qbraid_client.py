from __future__ import annotations

import json
from typing import Any, Iterable

def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if hasattr(value, "value"):
        try:
            return json_safe(value.value)
        except Exception:
            pass
    return str(value)


def device_metadata(device: Any) -> dict[str, Any]:
    try:
        metadata = device.metadata()
    except Exception:
        metadata = {}
    if not isinstance(metadata, dict):
        metadata = {"raw": metadata}
    device_id = getattr(device, "id", None)
    if callable(device_id):
        try:
            device_id = device_id()
        except Exception:
            device_id = None
    if device_id is not None:
        metadata.setdefault("device_id", device_id)
    return json_safe(metadata)


def job_id(job: Any) -> str | None:
    value = getattr(job, "id", None)
    if callable(value):
        try:
            value = value()
        except Exception:
            value = None
    return None if value is None else str(value)


def normalize_jobs(submission: Any) -> list[Any]:
    if isinstance(submission, (list, tuple)):
        return list(submission)
    return [submission]


def _counts_from_data(data: Any) -> Any:
    if data is None:
        return None
    getter = getattr(data, "get_counts", None)
    if callable(getter):
        return getter()
    for name in ("measurement_counts", "counts"):
        value = getattr(data, name, None)
        if value is not None:
            return value
    if isinstance(data, dict):
        for key in ("measurement_counts", "measurementCounts", "counts"):
            if key in data:
                return data[key]
    return None


def result_counts(result: Any) -> Any:
    counts = _counts_from_data(getattr(result, "data", None))
    if counts is not None:
        return counts
    counts = _counts_from_data(result)
    if counts is not None:
        return counts
    details = getattr(result, "details", None)
    if isinstance(details, dict):
        return _counts_from_data(details)
    return None


def normalize_counts(counts: Any) -> dict[str, int]:
    if not isinstance(counts, dict):
        raise TypeError(f"Expected one counts dictionary, received {type(counts).__name__}")
    normalized: dict[str, int] = {}
    for key, value in counts.items():
        bitstring = str(key).replace(" ", "")
        normalized[bitstring] = normalized.get(bitstring, 0) + int(value)
    return normalized


def result_count_batch(result: Any, expected: int) -> list[dict[str, int]]:
    counts = result_counts(result)
    if isinstance(counts, (list, tuple)):
        batch = [normalize_counts(item) for item in counts]
    elif counts is not None:
        batch = [normalize_counts(counts)]
    else:
        raise RuntimeError(
            "qBraid result did not contain measurement counts. A preflight/cost-estimate "
            "submission cannot be used to generate QRC features."
        )
    if len(batch) != expected:
        raise RuntimeError(f"Expected {expected} count result(s), received {len(batch)}")
    return batch


def execute_programs(
    *,
    device: Any,
    programs: list[Any],
    shots: int,
    runtime_options: dict[str, Any] | None = None,
    run_kwargs: dict[str, Any] | None = None,
) -> tuple[list[dict[str, int]], list[str]]:
    """Submit one qBraid batch and normalize both native and grouped-job APIs."""
    if not programs:
        return [], []
    kwargs = dict(run_kwargs or {})
    if runtime_options:
        kwargs["runtime_options"] = dict(runtime_options)
    submission_input: Any = programs if len(programs) > 1 else programs[0]
    submission = device.run(submission_input, shots=int(shots), **kwargs)
    jobs = normalize_jobs(submission)
    ids = [value for value in (job_id(job) for job in jobs) if value is not None]

    # Native QbraidProvider commonly returns one job per program. Some provider
    # integrations return one grouped job whose result contains a list of counts.
    if len(jobs) == len(programs):
        output: list[dict[str, int]] = []
        for job in jobs:
            waiter = getattr(job, "wait_for_final_state", None)
            if callable(waiter):
                waiter()
            output.extend(result_count_batch(job.result(), 1))
        return output, ids

    if len(jobs) == 1:
        job = jobs[0]
        waiter = getattr(job, "wait_for_final_state", None)
        if callable(waiter):
            waiter()
        return result_count_batch(job.result(), len(programs)), ids

    raise RuntimeError(
        f"qBraid returned {len(jobs)} job objects for {len(programs)} submitted programs"
    )


def parse_json_object(text: str | None, *, name: str) -> dict[str, Any]:
    if text is None or not text.strip():
        return {}
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


