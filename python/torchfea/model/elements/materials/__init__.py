from __future__ import annotations

import torch

from .base import Materials_Base
from .hyperelastic import (
    ArrudaBoyce,
    Gent,
    MooneyRivlin,
    NeoHookean,
    NeoHookeanLnJ,
    Ogden,
    Yeoh,
)
from .linear import LinearElastic

__all__: list[str] = [
    "ArrudaBoyce",
    "Gent",
    "LinearElastic",
    "Materials_Base",
    "MooneyRivlin",
    "NeoHookean",
    "NeoHookeanLnJ",
    "Ogden",
    "Yeoh",
    "initialize_materials",
]


def initialize_materials(
    materials_type: int, materials_params: torch.Tensor
) -> NeoHookean | LinearElastic:
    """
    Initialize materials.

    Args:
        materials_type: Name identifying the constitutive law.
        materials_params: Material constants in constitutive parameter order.

    Returns:
        Initialize materials.
    """
    if materials_type == 1:
        mu: torch.Tensor = materials_params[0, 0]
        kappa: torch.Tensor = materials_params[0, 1]
        mat_now: NeoHookean | LinearElastic = NeoHookean(mu, kappa)
    elif materials_type == 2:
        E: torch.Tensor = materials_params[0, 0]
        nu: torch.Tensor = materials_params[0, 1]
        mat_now = LinearElastic(E, nu)
    else:
        raise ValueError(f"Unknown material type: {materials_type}")
    return mat_now
