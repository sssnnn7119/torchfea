"""Mesh views backed by the native solid part and instance."""

from __future__ import annotations

import ctypes as ct
from typing import TYPE_CHECKING

import numpy as np
import torch

from .._native import MeshView, check, lib
from . import elements
from .part import Part

if TYPE_CHECKING:
    from typing import Any

    import pyvista as pv

    from torchfea._native import ModelHandle
    from torchfea.model.elements.base import BaseElement


class ImportedPart(Part):
    """
    Expose mesh and material data held by an imported native model.

    Attributes:
        _model: Handle retaining the compiled native model.
        name: Name used for registration or lookup.
        exterior_surface: Name of the surface assembled from exterior element faces.
        _design_nodes: Editable coordinates supplied by the design callback.
        _source_nodes: Nodal coordinates copied from the imported model.
        _elements: Element blocks keyed by Abaqus element type.
        _set_nodes: Named groups of local node indices.
        _saved_node_sets: Last node sets synchronized with the native model.
    """

    def __init__(self, model: ModelHandle, name: str) -> None:
        """
        Retains the model that owns the immutable native mesh.

        Args:
            model: Handle to the native model definition.
            name: Name used for registration or lookup.
        """
        self._model: ModelHandle = model
        self.name: str = name
        self.exterior_surface: str | None = None
        self._design_nodes: torch.Tensor | None = None
        self._source_nodes: torch.Tensor | None = None
        self._elements: dict[str, BaseElement] | None = None
        self._set_nodes: dict[str, np.ndarray] | None = None
        self._saved_node_sets: dict[str, np.ndarray] = {}

    def _view(self, surface: str | None = None) -> MeshView:
        """
        Borrows immutable native arrays for the selected surface.

        Args:
            surface: Named oriented face set on which the operation acts.

        Returns:
            View.
        """
        view: MeshView = MeshView()
        check(
            lib.torchfea_mesh(
                self._model.ptr, surface.encode() if surface else None, ct.byref(view)
            )
        )
        return view

    @staticmethod
    def _copy(
        address: int | None, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Copies a borrowed native array into an owned CPU tensor.

        Args:
            address: Address of the native data buffer.
            shape: Dimensions of the array in storage order.
            dtype: Scalar type of the tensor elements.

        Returns:
            Copy.
        """
        tensor: torch.Tensor = torch.empty(shape, dtype=dtype, device="cpu")
        if tensor.numel():
            ct.memmove(
                tensor.data_ptr(), address, tensor.numel() * tensor.element_size()
            )
        return tensor

    @property
    def nodes(self) -> torch.Tensor:
        """
        Returns undeformed node coordinates in native mesh order.

        Returns:
            Undeformed node coordinates in native mesh order.
        """
        if self._design_nodes is not None:
            return self._design_nodes
        if self._source_nodes is None:
            view: MeshView = self._view()
            self._source_nodes = self._copy(
                view.nodes, (view.node_count, 3), torch.float64
            )
        return self._source_nodes

    @nodes.setter
    def nodes(self, value: torch.Tensor) -> None:
        """
        Assigns reference geometry, preserving its connection to the design variables.

        Args:
            value: Nodal coordinates in connectivity order.
        """
        if (
            value.shape != (self._view().node_count, 3)
            or value.device.type != "cpu"
            or value.dtype != torch.float64
        ):
            raise ValueError(
                "Expected reference coordinates with shape (node_count, 3) on CPU in float64"
            )
        self._design_nodes = value.contiguous()

    @property
    def set_nodes(self) -> dict[str, np.ndarray]:
        """
        Named zero-based node rows, including edits made in place by callers.

        Returns:
            Set nodes.
        """
        if self._set_nodes is None:
            with self._model.tensor_assembly() as model:
                names: Any
                rows: Any
                names, rows = torch.ops.torchfea.node_sets(model)
            self._set_nodes = {
                name: values.numpy() for name, values in zip(names, rows)
            }
            self._saved_node_sets = {
                name: value.copy() for name, value in self._set_nodes.items()
            }
        return self._set_nodes

    def _sync_node_sets(self) -> None:
        """Synchronize edited nodal sets with the native mesh."""
        if self._set_nodes is None:
            return
        for name in self._saved_node_sets.keys() - self._set_nodes.keys():
            check(lib.torchfea_set_node_set(self._model.ptr, name.encode(), None, 0, 1))
            del self._saved_node_sets[name]
        for name, value in self._set_nodes.items():
            rows: np.ndarray = np.asarray(value)
            if name in self._saved_node_sets and np.array_equal(
                rows, self._saved_node_sets[name]
            ):
                continue
            if rows.ndim != 1 or (
                rows.size
                and (
                    rows.dtype.kind not in "iu"
                    or rows.min() < 0
                    or rows.max() >= self._view().node_count
                )
            ):
                raise ValueError(f"Invalid node indices in set {name!r}")
            nodes: np.ndarray = np.ascontiguousarray(rows, dtype=np.int32)
            check(
                lib.torchfea_set_node_set(
                    self._model.ptr,
                    name.encode(),
                    nodes.ctypes.data_as(ct.POINTER(ct.c_int32)),
                    nodes.size,
                    0,
                )
            )
            self._saved_node_sets[name] = rows.copy()

    def add_node_set(self, name: str, node_indices: np.ndarray | torch.Tensor) -> str:
        """
        Add node set.

        Args:
            name: Name used for registration or lookup.
            node_indices: Zero-based node indices within the part.

        Returns:
            Name under which the object was registered.
        """
        self.set_nodes[name] = (
            node_indices.cpu().numpy()
            if isinstance(node_indices, torch.Tensor)
            else node_indices
        )
        return name

    def delete_node_set(self, name: str) -> None:
        """
        Delete node set.

        Args:
            name: Name used for registration or lookup.
        """
        if name not in self.set_nodes:
            raise ValueError(f"Node set '{name}' not found in the model.")
        del self.set_nodes[name]

    @property
    def elems(self) -> dict[str, BaseElement]:
        """
        Returns element blocks in their original local order with the imported material assignments.

        Returns:
            Element blocks in their original local order with the imported material
            assignments.
        """
        if self._elements is None:
            blocks: dict[Any, Any] = {}
            with self._model.tensor_assembly() as model:
                for cell_type in ("C3D4", "C3D6", "C3D8", "C3D10", "C3D15", "C3D20"):
                    labels: Any
                    cells: Any
                    density: Any
                    names: Any
                    laws: Any
                    regions: Any
                    counts: Any
                    params: Any
                    labels, cells, density, names, laws, regions, counts, params = (
                        torch.ops.torchfea.element_data(model, cell_type)
                    )
                    if not labels.numel():
                        continue
                    block: BaseElement = elements.initialize_element(
                        cell_type, labels, cells
                    )
                    block.density = density
                    offset: int = 0
                    for name, law, rows, count in zip(names, laws, regions, counts):
                        material: Any = getattr(elements.materials, law)(
                            *params[offset : offset + count]
                        )
                        block.set_materials(
                            material, name, rows.numpy() if rows.ndim else None
                        )
                        offset += count
                    blocks[cell_type] = block
            self._elements = blocks
        return self._elements

    def _apply_materials(self, model: ModelHandle) -> None:
        """
        Copies live material parameters into the immutable model snapshot used by this solve.

        Args:
            model: Handle to the native model definition.
        """
        if self._elements is None:
            return
        for cell_type, block in self._elements.items():
            apply_block_materials(model, cell_type, block)

    def get_mass_matrix(
        self, rotation_matrix: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Assemble the sparse mass entries for this object.

        Args:
            rotation_matrix: Rotation mapping local vector components into the
                global frame.

        Returns:
            Sparse mass indices and their corresponding values.
        """
        entries: list[tuple[torch.Tensor, torch.Tensor]] = [
            block.get_mass_matrix(rotation_matrix) for block in self.elems.values()
        ]
        return torch.cat([index for index, _ in entries], dim=1), torch.cat(
            [value for _, value in entries]
        )

    def get_mesh(self, surf_name: str | None = None) -> pv.DataSet:
        """
        Builds a PyVista exterior mesh from native connectivity and coordinates.

        Args:
            surf_name: Name of the requested mesh surface.

        Returns:
            PyVista exterior mesh from native connectivity and coordinates.
        """
        import pyvista as pv

        surface: str | None = surf_name or self.exterior_surface
        view: MeshView = self._view(surface)
        nodes: np.ndarray = self.nodes.detach().numpy()
        if surface:
            triangles: np.ndarray = self._copy(
                view.faces, (view.face_count, 3), torch.int32
            ).numpy()
            return pv.PolyData.from_regular_faces(nodes, triangles)
        types: dict[str, Any] = {
            "C3D4": pv.CellType.TETRA,
            "C3D6": pv.CellType.WEDGE,
            "C3D8": pv.CellType.HEXAHEDRON,
            "C3D10": pv.CellType.QUADRATIC_TETRA,
            "C3D15": pv.CellType.QUADRATIC_WEDGE,
            "C3D20": pv.CellType.QUADRATIC_HEXAHEDRON,
        }
        cells: dict[Any, Any] = {}
        for name, vtk_type in types.items():
            array: ct.c_void_p
            count: ct.c_size_t
            width: ct.c_size_t
            array, count, width = ct.c_void_p(), ct.c_size_t(), ct.c_size_t()
            check(
                lib.torchfea_mesh_cells(
                    self._model.ptr,
                    name.encode(),
                    ct.byref(array),
                    ct.byref(count),
                    ct.byref(width),
                )
            )
            if count.value:
                cells[vtk_type] = self._copy(
                    array.value, (count.value, width.value), torch.int32
                ).numpy()
        return pv.UnstructuredGrid(cells, nodes).extract_surface()


def apply_block_materials(
    model: ModelHandle, cell_type: str, block: BaseElement
) -> None:
    """
    Transfers the live material tensors for one block to the native snapshot.

    Args:
        model: Handle to the native model definition.
        cell_type: Abaqus element type used to select the integration kernel.
        block: Element block for this material or geometry operation.
    """
    names: list[Any]
    laws: list[Any]
    regions: list[Any]
    counts: list[Any]
    params: list[Any]
    names, laws, regions, counts, params = [], [], [], [], []
    for name, material in block.materials.items():
        law: str = type(material).__name__
        keys: tuple[str, str] | None = {
            "NeoHookean": ("mu", "kappa"),
            "NeoHookeanLnJ": ("mu", "kappa"),
            "LinearElastic": ("E", "nu"),
        }.get(law)
        if keys is None:
            keys = material._parameter_names
        names.append(name)
        laws.append(law)
        regions.append(
            torch.as_tensor(block.material_element_indices[name], dtype=torch.long)
            if block.material_element_indices
            else torch.tensor(-1, dtype=torch.long)
        )
        counts.append(len(keys))
        params.extend(getattr(material, key) for key in keys)
    with model.tensor_assembly() as source:
        updated: int = torch.ops.torchfea.with_materials(
            source, cell_type, names, laws, regions, counts, params
        )
    try:
        check(lib.torchfea_apply_material_snapshot(model.ptr, updated))
    finally:
        lib.torchfea_release_tensor_assembly(updated)
