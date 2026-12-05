"""Mesh views backed by the native solid part and instance."""

import ctypes as ct

import numpy as np
import torch

from .._native import MeshView, check, lib
from . import elements
from .part import Part


class ImportedPart(Part):
    def __init__(self, model, name):
        """Retains the model that owns the immutable native mesh."""
        self._model = model
        self.name = name
        self.exterior_surface = None
        self._design_nodes = None
        self._source_nodes = None
        self._elements = None
        self._set_nodes = None
        self._saved_node_sets = {}

    def _view(self, surface=None):
        """Borrows immutable native arrays for the selected surface."""
        view = MeshView()
        check(
            lib.torchfea_mesh(
                self._model.ptr, surface.encode() if surface else None, ct.byref(view)
            )
        )
        return view

    @staticmethod
    def _copy(address, shape, dtype):
        """Copies a borrowed native array into an owned CPU tensor."""
        tensor = torch.empty(shape, dtype=dtype, device="cpu")
        if tensor.numel():
            ct.memmove(
                tensor.data_ptr(), address, tensor.numel() * tensor.element_size()
            )
        return tensor

    @property
    def nodes(self):
        """Returns undeformed node coordinates in native mesh order."""
        if self._design_nodes is not None:
            return self._design_nodes
        if self._source_nodes is None:
            view = self._view()
            self._source_nodes = self._copy(
                view.nodes, (view.node_count, 3), torch.float64
            )
        return self._source_nodes

    @nodes.setter
    def nodes(self, value):
        """Assigns reference geometry, preserving its connection to the design variables."""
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
    def set_nodes(self):
        """Named zero-based node rows, including edits made in place by callers."""
        if self._set_nodes is None:
            with self._model.tensor_assembly() as model:
                names, rows = torch.ops.torchfea.node_sets(model)
            self._set_nodes = {
                name: values.numpy() for name, values in zip(names, rows)
            }
            self._saved_node_sets = {
                name: value.copy() for name, value in self._set_nodes.items()
            }
        return self._set_nodes

    def _sync_node_sets(self):
        if self._set_nodes is None:
            return
        for name in self._saved_node_sets.keys() - self._set_nodes.keys():
            check(lib.torchfea_set_node_set(self._model.ptr, name.encode(), None, 0, 1))
            del self._saved_node_sets[name]
        for name, value in self._set_nodes.items():
            rows = np.asarray(value)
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
            nodes = np.ascontiguousarray(rows, dtype=np.int32)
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

    def add_node_set(self, name, node_indices):
        self.set_nodes[name] = (
            node_indices.cpu().numpy()
            if isinstance(node_indices, torch.Tensor)
            else node_indices
        )
        return name

    def delete_node_set(self, name):
        if name not in self.set_nodes:
            raise ValueError(f"Node set '{name}' not found in the model.")
        del self.set_nodes[name]

    @property
    def elems(self):
        """Returns element blocks in their original local order with the imported material assignments."""
        if self._elements is None:
            blocks = {}
            with self._model.tensor_assembly() as model:
                for cell_type in ("C3D4", "C3D6", "C3D8", "C3D10", "C3D15", "C3D20"):
                    labels, cells, density, names, laws, regions, counts, params = (
                        torch.ops.torchfea.element_data(model, cell_type)
                    )
                    if not labels.numel():
                        continue
                    block = elements.initialize_element(cell_type, labels, cells)
                    block.density = density
                    offset = 0
                    for name, law, rows, count in zip(names, laws, regions, counts):
                        material = getattr(elements.materials, law)(
                            *params[offset : offset + count]
                        )
                        block.set_materials(
                            material, name, rows.numpy() if rows.ndim else None
                        )
                        offset += count
                    blocks[cell_type] = block
            self._elements = blocks
        return self._elements

    def _apply_materials(self, model):
        """Copies live material parameters into the immutable model snapshot used by this solve."""
        if self._elements is None:
            return
        for cell_type, block in self._elements.items():
            apply_block_materials(model, cell_type, block)

    def get_mass_matrix(self, rotation_matrix=None):
        entries = [
            block.get_mass_matrix(rotation_matrix) for block in self.elems.values()
        ]
        return torch.cat([index for index, _ in entries], dim=1), torch.cat(
            [value for _, value in entries]
        )

    def get_mesh(self, surf_name=None):
        """Builds a PyVista exterior mesh from native connectivity and coordinates."""
        import pyvista as pv

        surface = surf_name or self.exterior_surface
        view = self._view(surface)
        nodes = self.nodes.detach().numpy()
        if surface:
            triangles = self._copy(
                view.faces, (view.face_count, 3), torch.int32
            ).numpy()
            return pv.PolyData.from_regular_faces(nodes, triangles)
        types = {
            "C3D4": pv.CellType.TETRA,
            "C3D6": pv.CellType.WEDGE,
            "C3D8": pv.CellType.HEXAHEDRON,
            "C3D10": pv.CellType.QUADRATIC_TETRA,
            "C3D15": pv.CellType.QUADRATIC_WEDGE,
            "C3D20": pv.CellType.QUADRATIC_HEXAHEDRON,
        }
        cells = {}
        for name, vtk_type in types.items():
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


def apply_block_materials(model, cell_type, block):
    """Transfers the live material tensors for one block to the native snapshot."""
    names, laws, regions, counts, params = [], [], [], [], []
    for name, material in block.materials.items():
        law = type(material).__name__
        keys = {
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
        updated = torch.ops.torchfea.with_materials(
            source, cell_type, names, laws, regions, counts, params
        )
    try:
        check(lib.torchfea_apply_material_snapshot(model.ptr, updated))
    finally:
        lib.torchfea_release_tensor_assembly(updated)
