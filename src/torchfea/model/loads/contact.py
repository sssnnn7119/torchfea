from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.spatial
import torch
from torch.utils.checkpoint import checkpoint

from ..elements import BaseSurface
from .base import BaseLoad

if TYPE_CHECKING:
    from ..assembly import Assembly


@dataclass(slots=True)
class _SurfaceValues:
    position: torch.Tensor  # [gauss, element, xyz]
    normal: torch.Tensor  # unit normals, [gauss, element, xyz]


def _surface_values(
    surface: BaseSurface,
    nodes: torch.Tensor,
    elements: torch.Tensor | None = None,
) -> _SurfaceValues:
    connectivity = surface._elems if elements is None else surface._elems[elements]
    element_nodes = nodes[connectivity]
    position = torch.einsum("ga,eai->gei", surface.shape_function_gaussian[0], element_nodes)
    tangent = torch.einsum("gma,eai->gemi", surface.shape_function_gaussian[1], element_nodes)
    normal = torch.linalg.cross(tangent[:, :, 0], tangent[:, :, 1])
    return _SurfaceValues(position, normal / normal.norm(dim=-1, keepdim=True))


def _surface_derivatives(
    surface: BaseSurface, nodes: torch.Tensor, elements: torch.Tensor, second: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Manual derivatives of (position, unit normal), only for selected elements.

    Returns J[g,e,6,3*n] and H_normal[g,e,3,3*n,3*n]. The position
    Hessian is zero and is never allocated. Repeated elements share derivatives.
    """
    shape, derivative = surface.shape_function_gaussian
    tangent = torch.einsum("gma,eai->gemi", derivative, nodes[surface._elems[elements]])
    normal = torch.linalg.cross(tangent[:, :, 0], tangent[:, :, 1])
    length = normal.norm(dim=-1)
    n = normal / length[..., None]
    eye = torch.eye(3, device=nodes.device, dtype=nodes.dtype)
    epsilon = nodes.new_zeros(3, 3, 3)
    epsilon[0, 1, 2] = epsilon[1, 2, 0] = epsilon[2, 0, 1] = 1
    epsilon[1, 0, 2] = epsilon[2, 1, 0] = epsilon[0, 2, 1] = -1
    cross_j = torch.einsum(
        "ijl,geja->geial", epsilon,
        torch.einsum("gei,ga->geia", tangent[:, :, 0], derivative[:, 1])
        - torch.einsum("gei,ga->geia", tangent[:, :, 1], derivative[:, 0]),
    ).flatten(-2)
    normalize_j = (eye - n[..., :, None] * n[..., None, :]) / length[..., None, None]
    normal_j = normalize_j @ cross_j
    position_j = torch.einsum("ga,ij->giaj", shape, eye).flatten(-2)
    jacobian = torch.cat(
        (position_j[:, None].expand(-1, elements.numel(), -1, -1), normal_j), dim=2,
    )
    if not second:
        return jacobian, None
    cross_h = torch.einsum(
        "ipl,gab->gialbp", epsilon,
        torch.einsum("gb,ga->gab", derivative[:, 0], derivative[:, 1])
        - torch.einsum("gb,ga->gab", derivative[:, 1], derivative[:, 0]),
    ).reshape(shape.shape[0], 3, jacobian.shape[-1], jacobian.shape[-1])
    normalize_h = (
        -torch.einsum("ij,gek->geijk", eye, n)
        - torch.einsum("ik,gej->geijk", eye, n)
        - torch.einsum("jk,gei->geijk", eye, n)
        + 3 * torch.einsum("gei,gej,gek->geijk", n, n, n)
    ) / length[..., None, None, None].square()
    normal_h = torch.einsum("geijk,geja,gekb->geiab", normalize_h, cross_j, cross_j)
    normal_h = normal_h + torch.einsum("geij,gjab->geiab", normalize_j, cross_h)
    return jacobian, normal_h


def _smooth_step(t: torch.Tensor) -> torch.Tensor:
    return t**3 * (6 * t**2 - 15 * t + 10)


def _smooth_derivatives(
    t: torch.Tensor, scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    active = (t > 0) & (t < 1)
    first = torch.where(active, -30 * t**2 * (t - 1)**2 / scale, 0)
    second = torch.where(active, 60 * t * (t - 1) * (2 * t - 1) / scale**2, 0)
    return first, second


@dataclass(slots=True)
class _PairValues:
    delta: torch.Tensor  # y1-y2, [g1,g2,pair,3]
    normal1: torch.Tensor  # [g1,1,pair,3]
    normal2: torch.Tensor  # [1,g2,pair,3]
    distance: torch.Tensor
    angle_step: torch.Tensor
    distance_step: torch.Tensor
    f: torch.Tensor
    g: torch.Tensor
    h: torch.Tensor
    weight: torch.Tensor

    @property
    def penalty(self) -> torch.Tensor:
        return self.g * self.f * self.h * self.weight


def _pair_values(
    first: _SurfaceValues, second: _SurfaceValues, pairs: torch.Tensor,
    surface1: BaseSurface, surface2: BaseSurface, parameters: torch.Tensor,
    value_pairs: torch.Tensor | None = None,
) -> _PairValues:
    selection = pairs if value_pairs is None else value_pairs
    delta = first.position[:, None, selection[0]] - second.position[None, :, selection[1]]
    n1, n2 = first.normal[:, None, selection[0]], second.normal[None, :, selection[1]]
    distance = delta.norm(dim=-1)
    angle_step = (
        (parameters[2] - (n1 * n2).sum(-1)) / (parameters[2] - parameters[3])
    ).clamp(0, 1)
    distance_step = (
        (parameters[4] - distance) / (parameters[5] * parameters[4])
    ).clamp(0, 1)
    g = torch.exp(((n1 - n2) * delta).sum(-1) / 2 * parameters[1]) * parameters[0]
    weight1 = surface1.det_Jacobian[:, pairs[0]] * surface1.gaussian_weight[:, None]
    weight2 = surface2.det_Jacobian[:, pairs[1]] * surface2.gaussian_weight[:, None]
    return _PairValues(
        delta, n1, n2, distance, angle_step, distance_step,
        _smooth_step(angle_step), g, _smooth_step(distance_step),
        weight1[:, None] * weight2[None, :],
    )


def _pair_derivatives(
    value: _PairValues, parameters: torch.Tensor, second: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Differentiate the unchanged g(D)*f(M)*h(L) potential by hand.

    q=(y1-y2,n1,n2) has nine components, and D=(n1-n2).(y1-y2)/2,
    M=n1.n2, L=|y1-y2|. Applying the chain rule through these three
    scalars avoids separate large Hessians for f, g and h and their products.
    """
    a, b, c = value.delta, value.normal1, value.normal2
    zeros = torch.zeros_like(a)
    unit = a / value.distance[..., None]
    d_j = torch.cat(((b - c).expand_as(a) / 2, a / 2, -a / 2), -1)
    m_j = torch.cat((zeros, c.expand_as(a), b.expand_as(a)), -1)
    l_j = torch.cat((unit, zeros, zeros), -1)
    j = torch.stack((d_j, m_j, l_j), -2)
    fd, fdd = _smooth_derivatives(value.angle_step, parameters[2] - parameters[3])
    hd, hdd = _smooth_derivatives(value.distance_step, parameters[5] * parameters[4])
    f, g, h, w = value.f, value.g, value.h, value.weight
    gd = parameters[1] * g
    scalar_j = torch.stack((gd * f * h, g * fd * h, g * f * hd), -1) * w[..., None]
    gradient = (scalar_j[..., None, :] @ j).squeeze(-2)
    if not second:
        return gradient, None
    dm, dl, ml = gd * fd * h, gd * f * hd, g * fd * hd
    scalar_h = torch.stack((
        torch.stack((parameters[1]**2 * g * f * h, dm, dl), -1),
        torch.stack((dm, g * fdd * h, ml), -1),
        torch.stack((dl, ml, g * f * hdd), -1),
    ), -2) * w[..., None, None]
    hessian = j.transpose(-2, -1) @ scalar_h @ j
    eye = torch.eye(3, device=a.device, dtype=a.dtype)
    # Hessians of D, M, L contain only the following nonzero 3x3 blocks.
    d_cross = scalar_j[..., 0, None, None] * eye / 2
    m_cross = scalar_j[..., 1, None, None] * eye
    l_hessian = (
        eye - unit[..., :, None] * unit[..., None, :]
    ) / value.distance[..., None, None]
    hessian[..., :3, :3] = hessian[..., :3, :3] + scalar_j[..., 2, None, None] * l_hessian
    hessian[..., :3, 3:6] = hessian[..., :3, 3:6] + d_cross
    hessian[..., 3:6, :3] = hessian[..., 3:6, :3] + d_cross
    hessian[..., :3, 6:] = hessian[..., :3, 6:] - d_cross
    hessian[..., 6:, :3] = hessian[..., 6:, :3] - d_cross
    hessian[..., 3:6, 6:] = hessian[..., 3:6, 6:] + m_cross
    hessian[..., 6:, 3:6] = hessian[..., 6:, 3:6] + m_cross
    return gradient, hessian


def _coo_block(rows: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
    """Expand already flattened DoFs, without four repeated node/component grids."""
    shape = (rows.shape[0], rows.shape[1], columns.shape[1])
    return torch.stack(
        (rows[:, :, None].expand(shape), columns[:, None, :].expand(shape)),
    ).reshape(2, -1)


class ContactBase(BaseLoad):
    """Gaussian-pair penalty contact with bounded derivative workspaces.

    The search radius, active-pair thresholds, reference integration weights
    and exponential/quintic penalty are unchanged. No PyTorch sparse matrix
    is constructed. All force/tangent derivatives are calculated by hand.

    pair_batch_size limits element pairs per derivative batch. High-order
    surfaces cap derivative batches at 4096 Gaussian pairs. Value-only work
    uses larger bounded batches to amortize dispatch on inactive surfaces.
    COO output still grows with the
    active set. When a graph is required, non-reentrant checkpointing
    recomputes derivatives during backward rather than retaining workspaces.
    """

    def __init__(
        self,
        penalty_distance_f: float = 1e-5,
        penalty_factor_f: float = 40.0,
        penalty_start_g: float = -0.8,
        penalty_end_g: float = -0.85,
        penalty_threshold_h: float = 1.5,
        penalty_ratio_h: float = 0.9,
        mesh_size: float = 1.0,
        pair_batch_size: int = 256,
    ) -> None:
        """Configure the original penalty and the temporary-workspace limit.

        penalty_distance_f: exponential penalty amplitude.
        penalty_factor_f: exponential penalty rate.
        penalty_start_g/end_g: normal dot-product cutoffs for the quintic.
        penalty_threshold_h: distance cutoff.
        penalty_ratio_h: distance transition width divided by the cutoff.
        mesh_size: extra margin in the midpoint search radius.
        pair_batch_size: maximum element pairs processed in one derivative batch.
        """
        super().__init__()
        if not isinstance(pair_batch_size, int) or pair_batch_size < 1:
            raise ValueError("pair_batch_size must be a positive integer")
        self._parameters = torch.tensor(
            [penalty_distance_f, penalty_factor_f, penalty_start_g,
             penalty_end_g, penalty_threshold_h, penalty_ratio_h],
            dtype=torch.float64,
        )
        self.mesh_size: float = mesh_size
        self.pair_batch_size: int = pair_batch_size
        self._point_pairs: torch.Tensor  # [2, element_pairs], int64
        self.is_self_contact: bool
        self.surface_element1: BaseSurface
        self.surface_element2: BaseSurface
        self.surface_name1: str
        self.surface_name2: str
        self.instance_name1: str
        self.instance_name2: str

    @property
    def penalty_distance_f(self) -> torch.Tensor:
        return self._parameters[0]

    @penalty_distance_f.setter
    def penalty_distance_f(self, value: float | torch.Tensor) -> None:
        self._parameters[0] = value

    @property
    def penalty_factor_f(self) -> torch.Tensor:
        return self._parameters[1]

    @penalty_factor_f.setter
    def penalty_factor_f(self, value: float | torch.Tensor) -> None:
        self._parameters[1] = value

    @property
    def penalty_start_g(self) -> torch.Tensor:
        return self._parameters[2]

    @penalty_start_g.setter
    def penalty_start_g(self, value: float | torch.Tensor) -> None:
        self._parameters[2] = value

    @property
    def penalty_end_g(self) -> torch.Tensor:
        return self._parameters[3]

    @penalty_end_g.setter
    def penalty_end_g(self, value: float | torch.Tensor) -> None:
        self._parameters[3] = value

    @property
    def penalty_threshold_h(self) -> torch.Tensor:
        return self._parameters[4]

    @penalty_threshold_h.setter
    def penalty_threshold_h(self, value: float | torch.Tensor) -> None:
        self._parameters[4] = value

    @property
    def penalty_ratio_h(self) -> torch.Tensor:
        return self._parameters[5]

    @penalty_ratio_h.setter
    def penalty_ratio_h(self, value: float | torch.Tensor) -> None:
        self._parameters[5] = value

    @property
    def _batch_size(self) -> int:
        # Bound both element pairs and their Cartesian product of Gauss points.
        gauss_pairs = self.surface_element1._num_gaussian * self.surface_element2._num_gaussian
        return min(self.pair_batch_size, max(1, 4096 // gauss_pairs))

    @property
    def _value_batch_size(self) -> int:
        # Screening and energy have no large Hessians. A derivative-sized batch
        # makes mostly inactive surfaces spend their time on tiny tensor calls.
        gauss_pairs = self.surface_element1._num_gaussian * self.surface_element2._num_gaussian
        return min(65536, max(1, 262144 // gauss_pairs))

    def _filter_point_pairs(
        self, surface_element1: BaseSurface, surface_element2: BaseSurface,
        nodes1: torch.Tensor, nodes2: torch.Tensor,
        max_search_length_ratio: float = 1.5,
    ) -> None:
        # Search and active-set decisions are discrete, as in the original KD-tree
        # implementation. Do not retain their temporary tensors in the AD graph.
        with torch.no_grad():
            mid1 = surface_element1.gaussian_points_position(nodes1).mean(0).cpu().numpy()
            radius = float(max_search_length_ratio * self.penalty_threshold_h + self.mesh_size)
            tree1 = scipy.spatial.cKDTree(mid1)
            if self.is_self_contact:
                pairs = tree1.query_pairs(radius, output_type="ndarray").T
            else:
                mid2 = surface_element2.gaussian_points_position(nodes2).mean(0).cpu().numpy()
                # Cross-tree search never builds within-surface pairs to discard.
                cross = tree1.sparse_distance_matrix(scipy.spatial.cKDTree(mid2), radius, output_type="coo_matrix")
                pairs = np.stack((cross.row, cross.col))
            self._point_pairs = torch.as_tensor(pairs, dtype=torch.int64, device=nodes1.device)

    def _configuration(self, RGC: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        first = self._assembly.get_instance(self.instance_name1)
        second = self._assembly.get_instance(self.instance_name2)
        y1 = first.nodes + RGC[first._RGC_index]
        y2 = y1 if self.is_self_contact else second.nodes + RGC[second._RGC_index]
        self._filter_point_pairs(self.surface_element1, self.surface_element2, y1, y2)
        return y1, y2

    def _active_pairs(self, y1: torch.Tensor, y2: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            first = _surface_values(self.surface_element1, y1)
            second = first if self.is_self_contact else _surface_values(self.surface_element2, y2)
            threshold = 1e-12 if self.is_self_contact else 0.0
            active: list[torch.Tensor] = []
            for pairs in self._point_pairs.split(self._value_batch_size, dim=1):
                value = _pair_values(first, second, pairs, self.surface_element1, self.surface_element2, self._parameters)
                active.append(pairs[:, value.penalty.sum((0, 1)) > threshold])
            return torch.cat(active, dim=1) if active else self._point_pairs

    def _batch_values(
        self, y1: torch.Tensor, y2: torch.Tensor, pairs: torch.Tensor,
        parameters: torch.Tensor, second_order: bool,
    ) -> tuple[torch.Tensor, ...]:
        elements1, inverse1 = torch.unique(pairs[0], return_inverse=True)
        elements2, inverse2 = torch.unique(pairs[1], return_inverse=True)
        first = _surface_values(self.surface_element1, y1, elements1)
        second = _surface_values(self.surface_element2, y2, elements2)
        value = _pair_values(first, second, pairs, self.surface_element1, self.surface_element2,
                             parameters, torch.stack((inverse1, inverse2)))
        gradient, hessian = _pair_derivatives(value, parameters, second_order)
        j1, h1 = _surface_derivatives(self.surface_element1, y1, elements1, second_order)
        j2, h2 = _surface_derivatives(self.surface_element2, y2, elements2, second_order)
        j1, j2 = j1[:, inverse1], j2[:, inverse2]
        # Map nodal displacements to q=(y1-y2,n1,n2).
        a = torch.cat((j1[:, :, :3], j1[:, :, 3:], torch.zeros_like(j1[:, :, :3])), 2)
        b = torch.cat((-j2[:, :, :3], torch.zeros_like(j2[:, :, :3]), j2[:, :, 3:]), 2)
        f1 = torch.einsum("gpi,gpia->pa", gradient.sum(1), a)
        f2 = torch.einsum("Gpi,Gpia->pa", gradient.sum(0), b)
        if not second_order:
            return -f1, -f2
        assert hessian is not None and h1 is not None and h2 is not None
        k00 = torch.einsum("gpij,gpia,gpjb->pab", hessian.sum(1), a, a)
        k00 = k00 + torch.einsum("gpi,gpiab->pab", gradient.sum(1)[..., 3:6], h1[:, inverse1])
        k01 = torch.einsum("gGpij,gpia,Gpjb->pab", hessian, a, b)
        k11 = torch.einsum("Gpij,Gpia,Gpjb->pab", hessian.sum(0), b, b)
        k11 = k11 + torch.einsum("Gpi,Gpiab->pab", gradient.sum(0)[..., 6:], h2[:, inverse2])
        return -f1, -f2, -k00, -k01, -k11

    def _energy_values(
        self, position1: torch.Tensor, normal1: torch.Tensor,
        position2: torch.Tensor, normal2: torch.Tensor,
        pairs: torch.Tensor, parameters: torch.Tensor,
    ) -> torch.Tensor:
        value = _pair_values(
            _SurfaceValues(position1, normal1), _SurfaceValues(position2, normal2), pairs,
            self.surface_element1, self.surface_element2, parameters,
        )
        return -value.penalty.sum()

    def _requires_graph(self, y1: torch.Tensor, y2: torch.Tensor) -> bool:
        return torch.is_grad_enabled() and (
            y1.requires_grad or y2.requires_grad or self._parameters.requires_grad
            or self.surface_element1.det_Jacobian.requires_grad
            or self.surface_element2.det_Jacobian.requires_grad
        )

    def _get_potential_energy(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        y1, y2 = self._configuration(RGC)
        energy = (y1.sum() + y2.sum() + self._parameters.sum()) * 0
        use_checkpoint = self._requires_graph(y1, y2)
        first = _surface_values(self.surface_element1, y1)
        second = first if self.is_self_contact else _surface_values(self.surface_element2, y2)
        for pairs in self._point_pairs.split(self._value_batch_size, dim=1):
            arguments = (first.position, first.normal, second.position, second.normal,
                         pairs, self._parameters)
            if use_checkpoint:
                energy = energy + checkpoint(self._energy_values, *arguments, use_reentrant=False)
            else:
                energy = energy + self._energy_values(*arguments)
        return energy

    def _get_stiffness(
        self, RGC: list[torch.Tensor], if_onlyforce: bool = False, *args, **kwargs,
    ) -> tuple[torch.Tensor, ...]:
        y1, y2 = self._configuration(RGC)
        pairs = self._active_pairs(y1, y2)
        if pairs.shape[1] == 0:
            empty = torch.empty(0, dtype=torch.int64, device=y1.device)
            values = y1.reshape(-1)[:0] + self._parameters.sum() * 0
            if if_onlyforce:
                return empty, values
            return empty, values, empty.reshape(2, 0), values
        first = self._assembly.get_instance(self.instance_name1)
        second = self._assembly.get_instance(self.instance_name2)
        start1 = self._assembly._RGC_list_indexStart[first._RGC_index]
        start2 = self._assembly._RGC_list_indexStart[second._RGC_index]
        components = torch.arange(3, device=y1.device)
        force_indices: list[torch.Tensor] = []
        force_values: list[torch.Tensor] = []
        tangent_indices: list[torch.Tensor] = []
        tangent_values: list[torch.Tensor] = []
        use_checkpoint = self._requires_graph(y1, y2)
        for batch in pairs.split(self._batch_size, dim=1):
            if use_checkpoint:
                response = checkpoint(self._batch_values, y1, y2, batch, self._parameters, not if_onlyforce, use_reentrant=False)
            else:
                response = self._batch_values(y1, y2, batch, self._parameters, not if_onlyforce)
            dofs1 = (self.surface_element1._elems[batch[0], :, None] * 3 + components + start1).flatten(1)
            dofs2 = (self.surface_element2._elems[batch[1], :, None] * 3 + components + start2).flatten(1)
            force_indices.extend((dofs1.flatten(), dofs2.flatten()))
            force_values.extend((response[0].flatten(), response[1].flatten()))
            if not if_onlyforce:
                tangent_indices.extend((_coo_block(dofs1, dofs1), _coo_block(dofs1, dofs2),
                                        _coo_block(dofs2, dofs1), _coo_block(dofs2, dofs2)))
                tangent_values.extend((response[2].flatten(), response[3].flatten(),
                                       response[3].transpose(-2, -1).flatten(), response[4].flatten()))
        force = torch.cat(force_indices), torch.cat(force_values)
        if if_onlyforce:
            return force
        return *force, torch.cat(tangent_indices, dim=1), torch.cat(tangent_values)


class ContactSelf(ContactBase):
    """Self-contact, retaining the initial-configuration normal exclusion rule."""

    _serialized_attributes = [
        "surface_name", "instance_name", "_ignore_min_normal", "_ignore_max_normal",
        "_initial_detact_ratio", "_parameters", "mesh_size", "pair_batch_size",
    ]

    def __init__(
        self,
        instance_name: str,
        surface_name: str,
        ignore_min_normal: float = 0.5,
        ignore_max_normal: float = 1.5,
        initial_detact_ratio: float = 1.5,
        penalty_distance_f: float = 1e-5,
        penalty_factor_f: float = 40.0,
        penalty_start_g: float = -0.8,
        penalty_end_g: float = -0.85,
        penalty_threshold_h: float = 1.5,
        penalty_ratio_h: float = 0.9,
        mesh_size: float = 1.0,
        pair_batch_size: int = 256,
    ) -> None:
        super().__init__(
            penalty_distance_f=penalty_distance_f,
            penalty_factor_f=penalty_factor_f,
            penalty_start_g=penalty_start_g,
            penalty_end_g=penalty_end_g,
            penalty_threshold_h=penalty_threshold_h,
            penalty_ratio_h=penalty_ratio_h,
            mesh_size=mesh_size,
            pair_batch_size=pair_batch_size,
        )
        self._ignore_min_normal: float = ignore_min_normal
        self._ignore_max_normal: float = ignore_max_normal
        self._initial_detact_ratio: float = initial_detact_ratio
        self.surface_name: str = surface_name
        self.instance_name: str = instance_name
        self.surface_name1 = self.surface_name2 = surface_name
        self.instance_name1 = self.instance_name2 = instance_name
        self.surface_element: BaseSurface
        self.is_self_contact = True

    def initialize(self, assembly: Assembly) -> None:
        super().initialize(assembly)
        self.is_self_contact = True
        self.surface_name1 = self.surface_name2 = self.surface_name
        self.instance_name1 = self.instance_name2 = self.instance_name
        instance = assembly.get_instance(self.instance_name)
        self.surface_element = instance.surfaces.get_elements(self.surface_name)[0]
        self.surface_element1 = self.surface_element2 = self.surface_element
        self._filter_point_pairs(self.surface_element, self.surface_element, instance.nodes)

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        instance = self._assembly.get_instance(self.instance_name)
        RGC_remain_index[instance._RGC_index][self.surface_element._elems.flatten().unique().cpu()] = True
        return RGC_remain_index

    def _filter_point_pairs(
        self, surface_element1: BaseSurface, surface_element2: BaseSurface,
        nodes1: torch.Tensor, nodes2: torch.Tensor | None = None,
        max_search_length_ratio: float = 1.5,
    ) -> None:
        super()._filter_point_pairs(surface_element1, surface_element2, nodes1, nodes1,
                                    max_search_length_ratio=self._initial_detact_ratio)
        # Preserve the original exclusion rule: test normals and positions in
        # the initial configuration even when searching deformed midpoints.
        with torch.no_grad():
            initial = self._assembly.get_instance(self.instance_name).nodes
            normal = surface_element1.get_gaussian_normal(initial)
            normal = normal / normal.norm(dim=-1, keepdim=True)
            position = surface_element1.gaussian_points_position(initial)
            kept: list[torch.Tensor] = []
            for pairs in self._point_pairs.split(self._value_batch_size, dim=1):
                dm = normal[:, None, pairs[0]] - normal[None, :, pairs[1]]
                delta = position[:, None, pairs[0]] - position[None, :, pairs[1]]
                direction = delta / delta.norm(dim=-1, keepdim=True)
                direction = direction / direction.norm(dim=-1, keepdim=True)
                t = (-(dm * direction).sum(-1) - self._ignore_min_normal) / (self._ignore_max_normal - self._ignore_min_normal)
                # Same quintic as before; _ratio was unused by energy/force.
                t = t.clamp(0, 1)
                ratio = 6 * t**5 - 15 * t**4 + 10 * t**3
                kept.append(pairs[:, ratio.sum((0, 1)) > 0])
            if kept:
                self._point_pairs = torch.cat(kept, dim=1)


class Contact(ContactBase):
    """Penalty contact between the named surfaces of two instances."""

    _serialized_attributes = [
        "instance_name1", "instance_name2", "surface_name1", "surface_name2",
        "_parameters", "mesh_size", "pair_batch_size",
    ]

    def __init__(
        self,
        instance_name1: str,
        instance_name2: str,
        surface_name1: str,
        surface_name2: str,
        penalty_distance_f: float = 1e-5,
        penalty_factor_f: float = 40.0,
        penalty_start_g: float = -0.4,
        penalty_end_g: float = -0.85,
        penalty_threshold_h: float = 1.5,
        penalty_ratio_h: float = 0.9,
        mesh_size: float = 1.0,
        pair_batch_size: int = 256,
    ) -> None:
        super().__init__(
            penalty_distance_f=penalty_distance_f,
            penalty_factor_f=penalty_factor_f,
            penalty_start_g=penalty_start_g,
            penalty_end_g=penalty_end_g,
            penalty_threshold_h=penalty_threshold_h,
            penalty_ratio_h=penalty_ratio_h,
            mesh_size=mesh_size,
            pair_batch_size=pair_batch_size,
        )
        self.surface_name1 = surface_name1
        self.surface_name2 = surface_name2
        self.instance_name1 = instance_name1
        self.instance_name2 = instance_name2
        self.is_self_contact = False

    def initialize(self, assembly: Assembly) -> None:
        super().initialize(assembly)
        self.is_self_contact = False
        first = assembly.get_instance(self.instance_name1)
        second = assembly.get_instance(self.instance_name2)
        self.surface_element1 = first.surfaces.get_elements(self.surface_name1)[0]
        self.surface_element2 = second.surfaces.get_elements(self.surface_name2)[0]
        self._filter_point_pairs(self.surface_element1, self.surface_element2, first.nodes, second.nodes)

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        first = self._assembly.get_instance(self.instance_name1)
        second = self._assembly.get_instance(self.instance_name2)
        RGC_remain_index[first._RGC_index][self.surface_element1._elems.flatten().unique().cpu()] = True
        RGC_remain_index[second._RGC_index][self.surface_element2._elems.flatten().unique().cpu()] = True
        return RGC_remain_index
