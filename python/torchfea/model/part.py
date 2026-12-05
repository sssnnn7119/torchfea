"""Mesh views backed by the native C3D4 part and instance."""

import ctypes as ct

import torch

from .._native import MeshView, check, lib


class Part:
    def __init__(self, model, name):
        """Retains the model that owns the immutable native mesh."""
        self._model = model
        self.name = name
        self.exterior_surface = None
        self._design_nodes = None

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
        view = self._view()
        return self._copy(view.nodes, (view.node_count, 3), torch.float64)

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
        tetrahedra = self._copy(
            view.elements, (view.element_count, 4), torch.int32
        ).numpy()
        return pv.UnstructuredGrid(
            {pv.CellType.TETRA: tetrahedra}, nodes
        ).extract_surface()


class Instance:
    def __init__(self, part):
        """References the imported part at its native instance placement."""
        self.part = part
        self.part_name = part.name

    @property
    def nodes(self):
        """Returns the instance coordinates in native node order."""
        return self.part.nodes
