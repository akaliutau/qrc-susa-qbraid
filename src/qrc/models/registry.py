from __future__ import annotations

from typing import Callable, TypeVar

from .base import ExperimentModel

T = TypeVar("T", bound=type[ExperimentModel])
_REGISTRY: dict[str, type[ExperimentModel]] = {}


def register_model(name: str) -> Callable[[T], T]:
    def decorator(cls: T) -> T:
        if name in _REGISTRY:
            raise KeyError(f"Model is already registered: {name}")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return decorator


def create_model(name: str) -> ExperimentModel:
    try:
        return _REGISTRY[name]()
    except KeyError as exc:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown model {name!r}. Available: {available}") from exc


def list_models() -> list[str]:
    return sorted(_REGISTRY)


