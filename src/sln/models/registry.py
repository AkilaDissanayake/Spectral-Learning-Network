"""Name -> model class registry, so configs can pick models by string."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from sln.models.base import AMCModel

T = TypeVar("T", bound=type[AMCModel])
_REGISTRY: dict[str, type[AMCModel]] = {}


def register(name: str) -> Callable[[T], T]:
    """Class decorator: @register("vtcnn2")."""

    def deco(cls: T) -> T:
        if name in _REGISTRY:
            raise KeyError(f"Model '{name}' registered twice")
        _REGISTRY[name] = cls
        return cls

    return deco


def build_model(name: str, num_classes: int, use_snr: bool, **kwargs: Any) -> AMCModel:
    """Instantiate a registered model."""
    _import_all()
    if name not in _REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Options: {available()}")
    return _REGISTRY[name](num_classes=num_classes, use_snr=use_snr, **kwargs)


def model_class(name: str) -> type[AMCModel]:
    """Return the class (e.g. to read its default input representation)."""
    _import_all()
    return _REGISTRY[name]


def available() -> list[str]:
    _import_all()
    return sorted(_REGISTRY)


def _import_all() -> None:
    """Import model modules so their @register decorators run."""
    from sln.models import cldnn, lstm_ap, mcldnn, resnet1d, sln, sln_v2, vtcnn2  # noqa: F401
