from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import torch

from torchfea import _native
from torchfea.model._registry import _index_tensors

from .._binding import BindingOwner, NativeBinding
from . import elements
from ._registry import (
    ElementSets,
    FaceSets,
    IndexSets,
    Midpoints,
    NodeSets,
    Registry,
    registry_view,
)
from .elements import BaseElement, BaseSurface, Element_3D, surfaces
from .obj_base import _CoordinateObject

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pyvista import PolyData


class _Surfaces(NativeBinding):
    """
    Class representing a set of surfaces in the finite element model.

    Attributes:
        _surface_dict: Named surface definitions and their face references.
        _surface_elements: Cached integration cells for each named surface.
        _initialized: Whether the model's transient data have been initialized.
    """

    @property
    def _initialized(self) -> bool:
        """Return the native initialized value.

        Returns:
            Whether the model's transient data have been initialized.
        """
        return _native.surfaces_get_initialized(self._definition_fields)

    @_initialized.setter
    def _initialized(self, value: bool) -> None:
        """Update the native initialized value.

        Args:
            value: Whether the model's transient data have been initialized.
        """
        _native.surfaces_set_initialized(self._definition_fields, value)

    _surface_elements: dict[str, list[BaseSurface]]

    @property
    def _surface_dict(self) -> FaceSets:
        """Return writable native face selections."""
        return FaceSets(self._definition_fields)

    @_surface_dict.setter
    def _surface_dict(
        self, selections: Mapping[str, list[tuple[np.ndarray, int]]]
    ) -> None:
        """Replace all named oriented face selections.

        Args:
            selections: Element labels and side numbers in each surface.
        """
        _native.surfaces_replace_faces(
            self._definition_fields,
            {
                name: [
                    (torch.from_numpy(np.ascontiguousarray(rows)), side)
                    for rows, side in faces
                ]
                for name, faces in selections.items()
            },
        )

    @property
    def _connectivity(self) -> dict[str, list[torch.Tensor]]:
        """Read explicit face blocks from a native archive."""
        try:
            return _native.surfaces_get_connectivity(self._definition_fields)
        except (IndexError, RuntimeError) as error:
            raise AttributeError("_connectivity") from error

    @_connectivity.setter
    def _connectivity(self, cells: dict[str, list[torch.Tensor]]) -> None:
        """Restore archived face connectivity.

        Args:
            cells: Face blocks grouped by surface name.
        """
        _native.surfaces_set_connectivity(self._definition_fields, cells)

    def __new__(cls) -> Self:
        """Allocate a wrapper with a cache for Python integration-face objects."""
        obj = super().__new__(cls)
        obj._surface_elements = {}
        return obj

    def __init__(self) -> None:
        """Initialize Surfaces with the supplied configuration."""
        _native.surfaces_init(self._definition_fields)

    def initialize(self, part: Part) -> None:
        """
        Initialize the surface set before FEA.

        Args:
            part: Part definition providing local geometry and element blocks.
        """
        cache = {k: part.extract_surfaces(k) for k in self}
        for faces in cache.values():
            for face in faces:
                face.initialize(part)
        self._surface_elements = cache
        self._initialized = any(cache.values())

    def get_elements(self, name: str) -> list[BaseSurface]:
        """
        Get the surface elements by their name.

        Args:
            name (str): The name of the surface.

        Returns:
            list[BaseSurface]: The list of surface elements.
        """
        return self._surface_elements.get(name, [])

    def get_trimesh(self, name: str) -> torch.Tensor:
        """
        Get the triangles of a surface set by name.

        Args:
            name (str): Name of the surface set.

        Returns:
            torch.Tensor: Triangles of the surface set.
        """
        faces = self.get_elements(name)
        if not faces:
            raise ValueError(f"Surface set '{name}' not found in the model.")
        return torch.cat([face.trimesh for face in faces])

    def __getitem__(self, key: str) -> list[tuple[np.ndarray, int]]:
        """
        Get a surface by its name.

        Args:
            key (str): The name of the surface.

        Returns:
            list[tuple[np.ndarray, int]]: The surface data.
        """
        return self._surface_dict[key]

    def __setitem__(self, key: str, value: list[tuple[np.ndarray, int]]) -> None:
        """
        Set a surface by its name.

        Args:
            key (str): The name of the surface.
            value (list[tuple[np.ndarray, int]]): The surface data.
        """
        self._surface_dict[key] = value

    def __delitem__(self, key: str) -> None:
        """
        Deletes a named surface and its cached integration faces.

        Args:
            key: Name used to look up the stored entry.
        """
        del self._surface_dict[key]
        self._surface_elements.pop(key, None)
        self._initialized = False

    def __contains__(self, key: str) -> bool:
        """
        Check if a surface exists by its name.

        Args:
            key (str): The name of the surface.

        Returns:
            bool: True if the surface exists, False otherwise.
        """
        return key in self._surface_dict

    def __iter__(self) -> Iterator[str]:
        """Iterate over the registered surface names in insertion order.

        Returns:
            An iterator over the names in this surface set.
        """
        return iter(self._surface_dict)

    def keys(self) -> list[str]:
        """
        Get the keys of the surface set.

        Returns:
            list[str]: The list of surface names.
        """
        return list(self._surface_dict.keys())


class Part(BindingOwner):
    """
    Store a reusable mesh, its element blocks, named node sets and surfaces.

    """

    @property
    def nodes(self) -> torch.Tensor:
        """Return the native nodes value.

        Returns:
            Nodes.
        """
        return _native.part_get_nodes(self._definition_fields)

    @nodes.setter
    def nodes(self, value: torch.Tensor) -> None:
        """Update the native nodes value.

        Args:
            value: Nodes.
        """
        _native.part_set_nodes(self._definition_fields, value)

    @property
    def exterior_surface(self) -> str:
        """Return the native exterior_surface value.

        Returns:
            Exterior surface.
        """
        return _native.part_get_exterior_surface(self._definition_fields)

    @exterior_surface.setter
    def exterior_surface(self, value: str) -> None:
        """Update the native exterior_surface value.

        Args:
            value: Exterior surface.
        """
        _native.part_set_exterior_surface(self._definition_fields, value)

    @property
    def mass_matrix_indices(self) -> torch.Tensor | None:
        """Return the native mass_matrix_indices value.

        Returns:
            Mass matrix indices.
        """
        return _native.part_get_mass_matrix_indices(self._definition_fields)

    @mass_matrix_indices.setter
    def mass_matrix_indices(self, value: torch.Tensor | None) -> None:
        """Update the native mass_matrix_indices value.

        Args:
            value: Mass matrix indices.
        """
        _native.part_set_mass_matrix_indices(self._definition_fields, value)

    @property
    def mass_matrix_values(self) -> torch.Tensor | None:
        """Return the native mass_matrix_values value.

        Returns:
            Mass matrix values.
        """
        return _native.part_get_mass_matrix_values(self._definition_fields)

    @mass_matrix_values.setter
    def mass_matrix_values(self, value: torch.Tensor | None) -> None:
        """Update the native mass_matrix_values value.

        Args:
            value: Mass matrix values.
        """
        _native.part_set_mass_matrix_values(self._definition_fields, value)

    @property
    def mid_pt_idxmap_torch(self) -> torch.Tensor | None:
        """Return the native mid_pt_idxmap_torch value.

        Returns:
            Mid pt idxmap torch.
        """
        return _native.part_get_mid_pt_idxmap_torch(self._definition_fields)

    @mid_pt_idxmap_torch.setter
    def mid_pt_idxmap_torch(self, value: torch.Tensor | None) -> None:
        """Update the native mid_pt_idxmap_torch value.

        Args:
            value: Mid pt idxmap torch.
        """
        _native.part_set_mid_pt_idxmap_torch(self._definition_fields, value)

    @property
    def set_elements(self) -> IndexSets:
        """Return the registered element sets.

        Returns:
            Live mapping of set names to local indices.
        """
        return ElementSets(self._definition_fields)

    @set_elements.setter
    def set_elements(self, tables: Mapping[str, np.ndarray]) -> None:
        """Replace the element sets.

        Args:
            tables: Named local index arrays.
        """
        _native.part_replace_set_elements(
            self._definition_fields, _index_tensors(tables)
        )

    @property
    def set_nodes(self) -> IndexSets:
        """Return the registered node sets.

        Returns:
            Live mapping of set names to local indices.
        """
        return NodeSets(self._definition_fields)

    @set_nodes.setter
    def set_nodes(self, tables: Mapping[str, np.ndarray]) -> None:
        """Replace the node sets.

        Args:
            tables: Named local index arrays.
        """
        _native.part_replace_set_nodes(self._definition_fields, _index_tensors(tables))

    @property
    def surfaces(self) -> _Surfaces | None:
        """Resolve the surfaces from the native definition."""
        fields = _native.part_get_surfaces(self._definition_fields)
        surface = None if fields is None else self._wrap_fields(fields)
        self._child_wrappers[_native.part_get_surfaces] = surface
        return surface

    @surfaces.setter
    def surfaces(self, value: _Surfaces | None) -> None:
        """Bind the surfaces to its native owner.

        Args:
            value: Child wrapper or None to clear the field.
        """
        _native.part_set_surfaces(
            self._definition_fields, None if value is None else value._definition_fields
        )
        self._child_wrappers[_native.part_get_surfaces] = value

    @property
    def mid_pt_idxmap(self) -> Midpoints:
        """Return the editable edge-to-midpoint mapping."""
        return Midpoints(self._definition_fields)

    @mid_pt_idxmap.setter
    def mid_pt_idxmap(self, mapping: Mapping[tuple[int, int], int]) -> None:
        """Replace the midpoints of all directed edges.

        Args:
            mapping: Directed edge keys and midpoint node indices.
        """
        _native.part_replace_midpoints(
            self._definition_fields,
            torch.from_numpy(
                np.asarray(
                    [(*edge, n) for edge, n in mapping.items()], dtype=np.int64
                ).reshape(-1, 3)
            ),
        )

    @property
    def elems(self) -> Registry[Element_3D]:
        """Return the live elems collection on the native definition."""
        return registry_view(
            self,
            _native.part_get_elems,
            _native.part_get_elems(self._definition_fields),
        )

    @elems.setter
    def elems(self, values: Mapping[str, Element_3D]) -> None:
        """Replace the elems registered on this definition.

        Args:
            values: Child objects keyed by registration name.
        """
        registry = Registry(_native.DefinitionRegistry())
        registry.replace(values)
        _native.part_set_elems(self._definition_fields, registry._native)
        self._registry_wrappers[_native.part_get_elems] = registry._bindings

    def __init__(self, nodes: torch.Tensor) -> None:
        """
        Initialize Part with the supplied configuration.

        Args:
            nodes: Nodal coordinates in connectivity order.
        """
        _native.part_init(self._definition_fields, nodes)

    def initialize(self) -> None:
        """Bind model data and prepare the cached quantities used during assembly."""
        for block in self.elems.values():
            block.initialize(self.nodes)
        self.surfaces.initialize(self)

    # region CAD
    def add_element(self, element: BaseElement, name: str | None = None) -> str:
        """
        Add an element to the FEA model.

        Args:
            element: The element to be added.
            name: Name used for registration or lookup.

        Returns:
            The name of the element.
        """
        if name is None:
            return self.elems.add(None, element, "element")
        self.elems[name] = element
        return name

    def delete_element(self, name: str) -> None:
        """
        Delete an element from the FEA model.

        Args:
            name: The name of the element to be deleted.
        """
        if name in self.elems:
            del self.elems[name]
        else:
            raise ValueError(f"Element '{name}' not found in the model.")

    def add_node_set(self, name: str, node_indices: np.ndarray) -> str:
        """
        Add a node set to the part.

        Args:
            name (str): Name of the node set.
            node_indices (np.ndarray): Array of node indices to be included in the set.

        Returns:
            str: The name of the added node set.
        """
        if type(node_indices) is torch.Tensor:
            node_indices = node_indices.cpu().numpy()
        self.set_nodes[name] = node_indices
        return name

    def delete_node_set(self, name: str) -> None:
        """
        Delete a node set from the part.

        Args:
            name (str): Name of the node set to be deleted.
        """
        if name in self.set_nodes:
            del self.set_nodes[name]
        else:
            raise ValueError(f"Node set '{name}' not found in the model.")

    def add_element_set(self, name: str, element_indices: np.ndarray) -> str:
        """
        Register a named set of zero-based element indices.

        Element sets are deliberately lightweight: element connectivity remains
        owned by ``self.elems`` while the set provides a stable CAE selection
        for material assignment workflows and Abaqus-style export.

        Args:
            name: Name used for registration or lookup.
            element_indices: Local element rows assigned to the material region.

        Returns:
            Name under which the object was registered.
        """
        if isinstance(element_indices, torch.Tensor):
            element_indices = element_indices.detach().cpu().numpy()
        self.set_elements[name] = np.asarray(element_indices, dtype=int).ravel()
        return name

    def delete_element_set(self, name: str) -> None:
        """
        Delete a named element set.

        Args:
            name: Name used for registration or lookup.
        """
        if name not in self.set_elements:
            raise ValueError(f"Element set '{name}' not found in the model.")
        del self.set_elements[name]

    def add_surface_set(self, name: str, elements: list[tuple[np.ndarray, int]]) -> str:
        """
        Add a surface set to the FEA model.

        Args:
            name (str): Name of the surface set.
            elements (list[tuple[np.ndarray, int]]): A list of tuples, where each tuple contains an array of element indices and a surface index.

        Returns:
            str: Name of the added surface set.
        """
        if (
            name == getattr(self, "exterior_surface", "extern")
            and name in self.surfaces
        ):
            raise ValueError(f"Part exterior surface '{name}' cannot be overwritten.")
        self.surfaces[name] = elements
        self.surfaces._initialized = (
            False  # Mark surfaces as not initialized since we added new surface data
        )
        return name

    def delete_surface_set(self, name: str) -> None:
        """
        Delete a surface set from the FEA model.

        Args:
            name: Name of the surface set to delete.

        Raises:
            KeyError: If the surface set doesn't exist.
        """
        if name == getattr(self, "exterior_surface", "extern"):
            raise ValueError(f"Part exterior surface '{name}' cannot be deleted.")
        if name in self.surfaces:
            del self.surfaces[name]
        else:
            raise KeyError(f"Surface set '{name}' not found in the model.")

    def refine_RGC(self, RGC: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct the redundant coordinate field for this object.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Refine RGC.
        """
        for b in self.elems.values():
            RGC = b.refine_RGC(RGC, self.nodes)
        return RGC

    def merge_elements(
        self, element_name_list: list[str], element_name_new: str
    ) -> None:
        """
        Merge multiple elements into a single new element.

        Args:
            element_name_list: List of element names to merge.
            element_name_new: Name for the new merged element.

        Raises:
            ValueError: If elements are of different types or if any element name is not found.
        """
        kind, labels, cells = self._definition_fields.merge_blocks(element_name_list)
        if len(element_name_list) == 1 and element_name_list[0] == element_name_new:
            return
        block = (
            self.elems[element_name_list[0]]
            if len(element_name_list) == 1
            else elements.initialize_element(kind, labels, cells, self.nodes)
        )
        for n in element_name_list:
            if n != element_name_new:
                self.delete_element(n)
        self.add_element(block, element_name_new)

    def convert_linear_to_quadratic_elements(
        self,
        element_name_list: list[str],
        new_element_name_list: list[str],
        if_update_setnodes: bool = True,
    ) -> None:
        """
        Convert selected linear elements into quadratic elements.

        Args:
            element_name_list: Names of the existing linear elements.
            new_element_name_list: Names for the new quadratic elements.
            if_update_setnodes: Whether to update node-set membership when modifying connectivity.
        """
        keys = list(self.set_nodes) if if_update_setnodes else []
        nodes, kinds, cells, midpoints, sets = self._definition_fields.elevate_blocks(
            element_name_list, new_element_name_list, keys
        )
        new = []
        for n, kind, topology in zip(element_name_list, kinds, cells):
            old = self.elems[n]
            block = elements.initialize_element(kind, old._elems_index, topology)
            block.density, block.materials = old.density, old.materials
            for k, r in old.material_element_indices.items():
                block.material_element_indices[k] = r.astype(int)
            new.append(block)
        self.nodes = nodes
        for n in element_name_list:
            self.delete_element(n)
        for n, b in zip(new_element_name_list, new):
            self.add_element(b, n)
        self.mid_pt_idxmap_torch = midpoints
        _native.part_replace_midpoints(self._definition_fields, midpoints)
        for name, rows in zip(keys, sets):
            self.set_nodes[name] = rows.numpy()

    def extract_surfaces(self, name: str) -> list[BaseSurface]:
        """
        Get the triangles of a surface set by name.

        Args:
            name: Name of the surface set.

        Returns:
            List of triangles in the surface set.

        Raises:
            ValueError: If the surface set is not found.
        """
        if name not in self.surfaces:
            raise KeyError(name)
        return [
            surfaces.initialize_surfaces(cells)
            for cells in _native.part_get_named_surface(self._definition_fields, name)
        ]

    def export_inp(self, file_path: str, part_name: str = "Part-1") -> None:
        """
        Export the part to an Abaqus INP file.

        The generated INP includes:
        - node coordinates
        - element connectivity for all elements in the part
        - node sets from self.set_nodes
        - element sets from self.set_elements
        - surfaces from self.surfaces

        Args:
            file_path: Filesystem path for the requested operation.
            part_name: Name of the part definition used by this instance.
        """
        from pathlib import Path

        from ..inp import _document_result, _encode_fields

        tables = _part_export_fields(self, part_name)
        source: str = _document_result(
            _native.lib.torchfea_inp_export_part, _encode_fields(tables)
        )
        Path(file_path).write_bytes(source.encode("utf-8", "surrogateescape"))

    # endregion

    # region FEA

    def potential_energy(
        self, RGC: torch.Tensor, rotation_matrix: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Evaluate the potential energy at the supplied displacement.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            rotation_matrix: Rotation mapping local vector components into the
                global frame.

        Returns:
            Potential energy at the supplied displacement.
        """
        return _part_response(self, RGC, rotation_matrix, "energy")

    def structural_stiffness(
        self, RGC: torch.Tensor, rotation_matrix: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Assemble the sparse structural tangent at the supplied displacement.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            rotation_matrix: Rotation mapping local vector components into the
                global frame.

        Returns:
            Sparse structural tangent at the supplied displacement.
        """
        return _part_response(self, RGC, rotation_matrix, "tangent")

    def structural_force(
        self, RGC: torch.Tensor, rotation_matrix: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Assemble the internal force for the part at its current displacement.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            rotation_matrix: Rotation mapping local vector components into the
                global frame.

        Returns:
            Internal force for the part at its current displacement.
        """
        return _part_response(self, RGC, rotation_matrix, "force")

    # endregion

    # region dynamic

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
        return _part_response(self, None, rotation_matrix, "mass")

    # endregion

    def get_mesh(self, surf_name: str | None = None) -> PolyData:
        """
        Get the Part mesh for visualization.
        Args:
            surf_name (str, optional): Name of the surface set to visualize.
                If None, use the Part exterior surface. Defaults to None.
        Returns:
            pv.PolyData: The mesh of the Part.
        """
        return _part_mesh_view(self, surf_name, None, False)


class Instance(_CoordinateObject, BindingOwner):
    """
    Place a part in an assembly with a translation and rotation.

    Attributes:
        part_name: Name of the part definition used by this instance.
        part: Part definition providing local geometry and element blocks.
        rotation_matrix: Rotation mapping local vector components into the global
            frame.
        _translation: Translation from part to assembly coordinates.
        _rotation: Rotation vector placing the part in global axes.
    """

    @property
    def part_name(self) -> str:
        """Return the native part_name value.

        Returns:
            Name of the part definition used by this instance.
        """
        return _native.instance_get_part_name(self._definition_fields)

    @part_name.setter
    def part_name(self, value: str) -> None:
        """Update the native part_name value.

        Args:
            value: Name of the part definition used by this instance.
        """
        _native.instance_set_part_name(self._definition_fields, value)

    @property
    def _translation(self) -> torch.Tensor:
        """Return the native translation value.

        Returns:
            Translation from part to assembly coordinates.
        """
        return _native.instance_get_translation(self._definition_fields)

    @_translation.setter
    def _translation(self, value: torch.Tensor) -> None:
        """Update the native translation value.

        Args:
            value: Translation from part to assembly coordinates.
        """
        _native.instance_set_translation(self._definition_fields, value)

    @property
    def _rotation(self) -> torch.Tensor:
        """Return the native rotation value.

        Returns:
            Rotation vector placing the part in global axes.
        """
        return _native.instance_get_rotation(self._definition_fields)

    @_rotation.setter
    def _rotation(self, value: torch.Tensor) -> None:
        """Update the native rotation value.

        Args:
            value: Rotation vector placing the part in global axes.
        """
        _native.instance_set_rotation(self._definition_fields, value)

    @property
    def rotation_matrix(self) -> torch.Tensor | None:
        """Return the native rotation_matrix value.

        Returns:
            Rotation mapping local vector components into the global.
        """
        return _native.instance_get_rotation_matrix(self._definition_fields)

    @rotation_matrix.setter
    def rotation_matrix(self, value: torch.Tensor | None) -> None:
        """Update the native rotation_matrix value.

        Args:
            value: Rotation mapping local vector components into the global.
        """
        _native.instance_set_rotation_matrix(self._definition_fields, value)

    @property
    def part(self) -> Part | None:
        """Resolve the part from the native definition."""
        fields = _native.instance_get_part(self._definition_fields)
        return self._wrap_fields(fields) if fields is not None else None

    @part.setter
    def part(self, value: Part | None) -> None:
        """Bind the part to its native owner.

        Args:
            value: Child wrapper or None to clear the field.
        """
        _native.instance_set_part(
            self._definition_fields, None if value is None else value._definition_fields
        )
        self._child_wrappers[_native.instance_get_part] = value

    def __init__(
        self,
        part_name: str,
        translation: list[float] | None = None,
        rotation: list[float] | None = None,
    ) -> None:
        """
        Create an instance of a part.

        Args:
            part_name: Name of the Part owned by the Assembly.
            translation: Optional instance translation vector.
            rotation: Optional instance rotation vector.
        """
        _native.instance_init(self._definition_fields, part_name, translation, rotation)

    @property
    def exterior_surface(self) -> str | None:
        """
        Forward the Part exterior surface name for instance-level access.

        Returns:
            Text corresponding to the requested exterior surface.
        """
        if self.part is None:
            raise RuntimeError(
                f"Instance '{self.part_name}' is not linked to a Part yet; "
                "set the exterior surface on the Part before initialization."
            )
        return self.part.exterior_surface

    @exterior_surface.setter
    def exterior_surface(self, name: str) -> None:
        """
        Forward an instance assignment to its owning Part.

        Args:
            name: Name used for registration or lookup.
        """
        if self.part is None:
            raise RuntimeError(
                f"Instance '{self.part_name}' is not linked to a Part yet; "
                "set the exterior surface on the Part before initialization."
            )
        self.part.exterior_surface = str(name).strip()

    @property
    def elems(self) -> dict[str, BaseElement]:
        """
        Elems.

        Returns:
            Elems.
        """
        return self.part.elems

    @property
    def nodes(self) -> torch.Tensor:
        """
        Nodes.

        Returns:
            Nodes.
        """
        return _native.placed_nodes(self.part.nodes, self._rotation, self._translation)

    @property
    def surfaces(self) -> _Surfaces:
        """
        Surfaces.

        Returns:
            Surfaces.
        """
        return self.part.surfaces

    @property
    def set_nodes(self) -> dict[str, np.ndarray]:
        """
        Set nodes.

        Returns:
            Set nodes.
        """
        return self.part.set_nodes

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Update the masks identifying independent degrees of freedom.

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        return _instance_fields(self, RGC_remain_index, True)

    def get_mass_matrix(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Assemble the sparse mass entries for this object.

        Returns:
            Sparse mass indices and their corresponding values.
        """
        return _instance_response(self, None, "mass")

    def refine_RGC(self, RGC: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Reconstruct the redundant coordinate field for this object.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Refine RGC.
        """
        return _instance_fields(self, RGC, False)

    def potential_energy(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        """
        Evaluate the potential energy at the supplied displacement.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Potential energy at the supplied displacement.
        """
        return _instance_response(self, RGC, "energy")

    def structural_stiffness(
        self,
        RGC: list[torch.Tensor],
        if_onlyforce: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        """
        Assemble the sparse structural tangent at the supplied displacement.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            if_onlyforce: Whether to omit assembly of the tangent matrix.
            *args: Additional positional arguments accepted by the underlying
                implementation.
            **kwargs: Additional keyword arguments accepted by the underlying
                implementation.

        Returns:
            Sparse structural tangent at the supplied displacement.
        """
        return _instance_response(self, RGC, "force" if if_onlyforce else "tangent")

    def extract_surfaces(self, name: str) -> list[BaseSurface]:
        """
        Extract surfaces.

        Args:
            name: Name used for registration or lookup.

        Returns:
            Surfaces.
        """
        surfaces: list[BaseSurface] = self.part.extract_surfaces(name)
        return surfaces

    def get_mesh(
        self, RGC: list[torch.Tensor] | None = None, surf_name: str | None = None
    ) -> PolyData:
        """
        Get the mesh of the instance for visualization.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            surf_name: Name of the surface set to visualize. If None, use the Part
                exterior surface. Defaults to None.

        Returns:
            The mesh of the instance.
        """
        return _part_mesh_view(self, surf_name, RGC, True)

    def show(
        self, RGC: list[torch.Tensor] | None = None, surf_name: str | None = None
    ) -> None:
        """
        Show.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.
            surf_name: Name of the requested mesh surface.
        """
        import pyvista as pv

        mesh: PolyData = self.get_mesh(RGC=RGC, surf_name=surf_name)
        if mesh.n_points == 0:
            print("No surface to show.")
            return
        plotter: Any = pv.Plotter()
        try:
            plotter.add_mesh(mesh, color="lightblue", show_edges=True)
            plotter.show()
        finally:
            plotter.close()


def _part_mesh_view(
    obj: Part | Instance,
    name: str | None,
    coordinates: list[torch.Tensor] | None,
    placed: bool,
    /,
) -> PolyData:
    """Build a placed or local PyVista mesh.

    Args:
        obj: Python object whose fields are being visited.
        name: Name of the field or registered selection.
        coordinates: Per-instance coordinate fields.
        placed: Use instance coordinates and orientation.

    Returns:
        PyVista surface in the requested coordinate system.
    """
    from pyvista import PolyData

    if name is None:
        name = getattr(obj, "exterior_surface", "extern")
    if placed and name == "":
        return PolyData()
    nodes = obj.nodes.detach()
    if coordinates is not None:
        nodes = nodes + coordinates[obj._RGC_index].detach()
    return PolyData.from_regular_faces(
        nodes.cpu().numpy(), obj.surfaces.get_trimesh(name).cpu().numpy()
    )


def _part_export_fields(part: Part, name: str, /) -> list[Any]:
    """Collect live mesh tables for the C ABI Abaqus writer.

    Args:
        part: Part defining the local mesh.
        name: Name of the field or registered selection.

    Returns:
        Mesh tables consumed by the native Abaqus writer.
    """
    blocks = [
        [type(b).__name__, b._elems_index.tolist(), b._elems.tolist()]
        for b in part.elems.values()
    ]
    surfaces = [
        [key, [(ids.reshape(-1).tolist(), side) for ids, side in part.surfaces[key]]]
        for key in part.surfaces
    ]
    return [
        name,
        part.nodes.tolist(),
        blocks,
        list(part.set_nodes.items()),
        list(part.set_elements.items()),
        surfaces,
    ]


def _part_response(
    part: Part,
    rgc: torch.Tensor | None,
    rotation: torch.Tensor | None,
    mode: str,
    /,
) -> Any:
    """Collect element energy or COO fields.

    Args:
        part: Part defining the local mesh.
        rgc: Redundant coordinates at the requested configuration.
        rotation: Optional instance rotation matrix.
        mode: Requested response type.

    Returns:
        Energy or assembled index/value pairs in local coordinates.
    """
    entries = []
    for b in part.elems.values():
        if mode == "energy":
            entry = b.potential_Energy(rgc, rotation_matrix=rotation)
        elif mode == "mass":
            entry = b.get_mass_matrix(rotation_matrix=rotation)
        else:
            entry = (
                b.structural_Force(rgc, rotation_matrix=rotation, if_onlyforce=True)
                if mode == "force"
                else b.structural_Force(rgc, rotation_matrix=rotation)
            )
        entries.append(entry)
    return (
        _native.part_energy(rgc, entries)
        if mode == "energy"
        else tuple(_native.collect_entries(entries, []))
    )


def _instance_response(
    instance: Instance, rgc: list[torch.Tensor] | None, mode: str, /
) -> Any:
    """Collect placed element energy or COO fields.

    Args:
        instance: Placed part in the assembly.
        rgc: Redundant coordinates at the requested configuration.
        mode: Requested response type.

    Returns:
        Energy or indexed contributions in assembly coordinates.
    """
    part = instance.part
    kw = {"rotation_matrix": instance.rotation_matrix}
    if mode == "mass":
        result = part.get_mass_matrix(**kw)
    else:
        local = rgc[instance._RGC_index]
        if mode == "energy":
            return part.potential_energy(local, **kw)
        result = (
            part.structural_force(local, **kw)
            if mode == "force"
            else part.structural_stiffness(local, **kw)
        )
    return tuple(
        v if i % 2 else v + instance._index_start for i, v in enumerate(result)
    )


def _instance_fields[T](instance: Instance, fields: list[T], mask: bool, /) -> list[T]:
    """Update a placed field or DOF mask list.

    Args:
        instance: Placed part in the assembly.
        fields: Fields owned by the model or archive.
        mask: Apply the degree-of-freedom selection hooks.

    Returns:
        Per-instance fields after applying the registered hooks.
    """
    i = instance._RGC_index
    if mask:
        for b in instance.part.elems.values():
            fields[i] = b.set_required_DoFs(fields[i])
    else:
        fields[i] = instance.part.refine_RGC(fields[i])
    return fields
