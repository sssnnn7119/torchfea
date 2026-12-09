"""Synthetic FE surface fixtures shared by contact benchmarks and regression tests.

Only the contact load is timed; meshing, material and global assembly costs are
excluded. Each patch uses real T3/T6/Q4/Q8 Gaussian rules and shape functions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from torchfea.model.elements.dimension3.surfaces import BaseSurface, T3, T6, Q4, Q8
from torchfea.model.loads.base import BaseLoad


@dataclass
class _SurfaceSet:
    surface: BaseSurface

    def get_elements(self, name: str) -> list[BaseSurface]:
        return [self.surface]


@dataclass
class _Instance:
    nodes: torch.Tensor
    surfaces: _SurfaceSet
    _RGC_index: int


@dataclass
class _Assembly:
    first: _Instance
    second: _Instance
    _RGC_list_indexStart: list[int]

    def get_instance(self, name: str) -> _Instance:
        return self.first if name == "first" else self.second


@dataclass
class ContactCase:
    load: BaseLoad
    assembly: _Assembly
    rgc: list[torch.Tensor]

    @property
    def dofs(self) -> int:
        return self.assembly._RGC_list_indexStart[-1]


def make_case(
    load_type: type[BaseLoad], elements: int = 4, surface: str = "T3",
    self_contact: bool = False, second_surface: str | None = None,
    angle: float = 0.0, gap: float = 0.3, curved: bool = False,
    requires_grad: bool = False,
) -> ContactCase:
    def patches(kind: str, reverse: bool) -> tuple[torch.Tensor, BaseSurface]:
        if kind in ("T3", "T6"):
            coordinates = [[0., 0.], [.5, 0.], [0., .5]]
            if kind == "T6":
                coordinates += [[.25, 0.], [.25, .25], [0., .25]]
            surface_type = T3 if kind == "T3" else T6
        else:
            coordinates = [[-.25, -.25], [.25, -.25], [.25, .25], [-.25, .25]]
            if kind == "Q8":
                coordinates += [[0., -.25], [.25, 0.], [0., .25], [-.25, 0.]]
            surface_type = Q4 if kind == "Q4" else Q8
        xy = torch.tensor(coordinates)
        x, y = xy.unbind(-1)
        z = .12 * (x.square() + .6 * y.square()) if curved else torch.zeros_like(x)
        if reverse:
            # Reverse the parameter orientation, then tilt around the x axis.
            y = -y
            y, z = math.cos(angle) * y - math.sin(angle) * z, math.sin(angle) * y + math.cos(angle) * z
            z = z + gap
        local = torch.stack((x, y, z), -1)
        side = math.ceil(math.sqrt(elements))
        index = torch.arange(elements)
        centers = torch.stack((index % side * .8, index // side * .8, torch.zeros_like(index)), -1)
        nodes = (local[None] + centers[:, None]).reshape(-1, 3)
        connectivity = torch.arange(nodes.shape[0]).reshape(elements, -1)
        return nodes, surface_type(connectivity)

    nodes1, surface1 = patches(surface, False)
    nodes2, surface2 = patches(second_surface or surface, True)
    if self_contact:
        nodes1 = torch.cat((nodes1, nodes2))
        surface1 = type(surface1)(torch.cat((surface1._elems, surface2._elems + nodes1.shape[0] // 2)))
    first = _Instance(nodes1.requires_grad_(requires_grad), _SurfaceSet(surface1), 0)
    surface1.initialize(first)
    if self_contact:
        second = first
        assembly = _Assembly(first, second, [0, nodes1.numel()])
        load = load_type("first", "surface", penalty_distance_f=.04, penalty_factor_f=4., penalty_start_g=-.4)
    else:
        second = _Instance(nodes2.requires_grad_(requires_grad), _SurfaceSet(surface2), 1)
        surface2.initialize(second)
        assembly = _Assembly(first, second, [0, nodes1.numel(), nodes1.numel() + nodes2.numel()])
        load = load_type("first", "second", "surface", "surface", penalty_distance_f=.04, penalty_factor_f=4., penalty_start_g=-.4)
    load.set_RGC_index(0)
    load.initialize(assembly)
    rgc = [torch.zeros_like(first.nodes).requires_grad_(requires_grad)]
    if not self_contact:
        rgc.append(torch.zeros_like(second.nodes).requires_grad_(requires_grad))
    return ContactCase(load, assembly, rgc)


def dense_response(case: ContactCase, response: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    indices, values, ki, kv = response
    force = values.new_zeros(case.dofs).scatter_add(0, indices, values)
    tangent = kv.new_zeros(case.dofs**2).scatter_add(0, ki[0] * case.dofs + ki[1], kv).reshape(case.dofs, case.dofs)
    return force, tangent
