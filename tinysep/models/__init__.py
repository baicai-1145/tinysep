"""TinySep model registry."""
from __future__ import annotations

from torch import nn

from tinysep.models.v7_max import TinySepV7Max
from tinysep.models.v10_refiner import TinySepV10Refiner
from tinysep.models.v11_tfunet import TinySepV11Full, TinySepV11Refiner

ARCH_REGISTRY: dict[str, type[nn.Module]] = {
    "v11full": TinySepV11Full,
    "v11ref": TinySepV11Refiner,
    "v10ref": TinySepV10Refiner,
    "v7max": TinySepV7Max,
}


def build_model(arch: str = "v11full", **kwargs) -> nn.Module:
    key = arch.lower().strip()
    if key not in ARCH_REGISTRY:
        raise ValueError(f"Unknown TinySep architecture '{arch}'. Available: {sorted(ARCH_REGISTRY)}")
    return ARCH_REGISTRY[key](**kwargs)


__all__ = [
    "ARCH_REGISTRY",
    "TinySepV7Max",
    "TinySepV10Refiner",
    "TinySepV11Full",
    "TinySepV11Refiner",
    "build_model",
]
