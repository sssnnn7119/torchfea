from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from ..interfaces import Serializable
from ..utils import Rotation
from . import elements
from .elements import BaseElement, BaseSurface, Element_3D, surfaces
from .obj_base import BaseObj

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pyvista import PolyData

    from .. import Assembly
    from ._imported_part import ImportedPart


class _Surfaces(Serializable):
    """
    Class representing a set of surfaces in the finite element model.

    Attributes:
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
        _surface_dict: Named surface definitions and their face references.
        _surface_elements: Cached integration cells for each named surface.
        _initialized: Whether the model's transient data have been initialized.
    """

    _serialized_attributes_exclude: ClassVar[list[str]] = [
        "_surface_elements",
        "_initialized",
    ]

    def __init__(self) -> None:
        """Initialize Surfaces with the supplied configuration."""
        self._surface_dict: dict[str, list[tuple[np.ndarray, int]]] = {}
        self._surface_elements: dict[str, list[BaseSurface]] = {}
        self._initialized: bool = False

    def initialize(self, part: Part) -> None:
        """
        Initialize the surface set before FEA.

        Args:
            part: Part definition providing local geometry and element blocks.
        """
        self._surface_elements = {}
        for name in self._surface_dict:
            element_now: list[BaseSurface] = part.extract_surfaces(name)
            self._surface_elements[name] = element_now

            # initialize the surface elements
            for se in element_now:
                se.initialize(part)
                self._initialized = True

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
        surface_elements: list[BaseSurface] = self.get_elements(name)
        if len(surface_elements) == 0:
            raise ValueError(f"Surface set '{name}' not found in the model.")

        triangles: list[Any] = []
        for se in surface_elements:
            triangles.append(se.trimesh)
        return torch.cat(triangles, dim=0)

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
        getattr(self, "_connectivity", {}).pop(key, None)
        self._surface_dict[key] = value

    def __delitem__(self, key: str) -> None:
        """
        Deletes a named surface and its cached integration faces.

        Args:
            key: Name used to look up the stored entry.
        """
        getattr(self, "_connectivity", {}).pop(key, None)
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


class Part(Serializable):
    """
    Store a reusable mesh, its element blocks, named node sets and surfaces.

    Attributes:
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
    """

    _serialized_attributes_exclude: ClassVar[list[str]] = [
        "mass_matrix_indices",
        "mass_matrix_values",
        "mid_pt_idxmap_torch",
        "_gmsh_surface_sets",
        "_gmsh_surface_nodes",
        "_gmsh_volume_elements",
        "_gmsh_vertex_nodes",
    ]

    def __init__(self, nodes: torch.Tensor) -> None:
        """
        Initialize Part with the supplied configuration.

        Args:
            nodes: Nodal coordinates in connectivity order.
        """
        self.nodes: torch.Tensor = nodes.cpu()
        """
        Nodes of the part.
        Shape: (num_nodes, 3)
        """
        self.elems: dict[str, Element_3D] = {}
        """
        Elements of the part.
        """

        self.set_nodes: dict[str, np.ndarray] = {}
        """Set of nodes for the part."""

        self.set_elements: dict[str, np.ndarray] = {}
        """Named element sets for selection, export, and CAE preprocessing."""

        self.surfaces: _Surfaces = _Surfaces()
        """Surfaces of the part."""

        self.exterior_surface: str = "extern"
        """Name of the immutable all-boundary surface set for this Part."""

        self.mass_matrix_indices: torch.Tensor = None
        """
        Indices of the mass matrix.
        """
        self.mass_matrix_values: torch.Tensor = None
        """
        Values of the mass matrix.
        """

        self.mid_pt_idxmap: dict[tuple[int, int], int] = {}
        """A mapping from edge (node index pair) to midpoint node index, used for quadratic element conversion."""

        self.mid_pt_idxmap_torch: torch.Tensor = None
        """Same mapping as mid_pt_idxmap but in torch.Tensor format for efficient lookup during FEA calculations.

        [0]: node index 0 of the edge
        [1]: node index 1 of the edge
        [2]: midpoint node index corresponding to the edge
        """

    def initialize(self) -> None:
        """Bind model data and prepare the cached quantities used during assembly."""
        for e in self.elems.values():
            e.initialize(self.nodes)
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
            number: int = len(self.elems)
            while f"element-{number}" in self.elems:
                number += 1
            name = f"element-{number}"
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
        RGC_out: torch.Tensor = RGC
        for e in self.elems.values():
            RGC_out = e.refine_RGC(RGC_out, self.nodes)
        return RGC_out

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
        if len(element_name_list) < 2:
            elems0: Element_3D = self.elems[element_name_list[0]]
            self.add_element(elems0, name=element_name_new)
            self.delete_element(element_name_list[0])
            return

        # Check if all elements exist
        for name in element_name_list:
            if name not in self.elems:
                raise ValueError(f"Element '{name}' not found in the model")

        # Check if all elements are of the same type
        element_type: str = self.elems[element_name_list[0]].__class__.__name__
        for name in element_name_list[1:]:
            if self.elems[name].__class__.__name__ != element_type:
                raise ValueError(
                    f"Cannot merge elements of different types: {type(self.elems[name])} and {element_type}"
                )

        # Create a new element of the same type
        merged_elems: list[Any] | torch.Tensor = []
        merged_index: list[Any] | torch.Tensor = []
        for name in element_name_list:
            merged_elems.append(self.elems[name]._elems)
            merged_index.append(self.elems[name]._elems_index)
        merged_elems = torch.cat(merged_elems, dim=0)
        merged_index = torch.cat(merged_index, dim=0)
        merged_element: BaseElement = elements.initialize_element(
            element_type=element_type,
            elems_index=merged_index,
            elems=merged_elems,
            nodes=self.nodes,
        )

        # Add merged element to the model
        self.add_element(merged_element, name=element_name_new)

        # Clean up the original elements if needed
        for name in element_name_list:
            self.delete_element(name)

        return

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
        if len(element_name_list) != len(new_element_name_list):
            raise ValueError(
                "element_name_list and new_element_name_list must have the same length."
            )

        if len(set(new_element_name_list)) != len(new_element_name_list):
            raise ValueError("new_element_name_list contains duplicate names.")

        supported_conversion: dict[str, str] = {
            "C3D4": "C3D10",
            "C3D6": "C3D15",
            "C3D8": "C3D20",
            "C3D8R": "C3D20",
        }

        selected: list[tuple[str, str, BaseElement]] = []
        reserved_new_names: set[str] = set(self.elems.keys())

        for old_name, new_name in zip(element_name_list, new_element_name_list):
            if old_name not in self.elems:
                raise ValueError(f"Element '{old_name}' not found in the model.")
            if new_name in reserved_new_names and new_name != old_name:
                raise ValueError(
                    f"New element name '{new_name}' already exists in the model."
                )

            element: BaseElement = self.elems[old_name]
            old_type: str = element.__class__.__name__
            if old_type not in supported_conversion:
                raise ValueError(f"Unsupported linear element type '{old_type}'.")

            expected_new_type: str = supported_conversion[old_type]
            if new_name != expected_new_type and new_name != old_name:
                # We only verify the class type, not the text of the name,
                # because user may pass an arbitrary new element name.
                pass

            selected.append((old_name, new_name, element))

        edge_to_mid_index: dict[tuple[int, int], int] = {}
        node_count: int = self.nodes.shape[0]

        # extract all edges
        edges_all: list[Any] | np.ndarray = []
        for _, _, element in selected:
            linear_edges_idx: list[list[int]] = self._get_linear_edges_for_element_type(
                element.__class__.__name__
            )
            elems: torch.Tensor = element._elems
            linear_edges: np.ndarray = elems[:, linear_edges_idx].cpu().numpy()
            edges_all.append(linear_edges.reshape(-1, 2))
        edges_all = np.concatenate(edges_all, axis=0)
        edges_all = np.sort(
            edges_all, axis=1
        )  # sort node indices in each edge to avoid duplicates like (1,2) and (2,1)
        large_number: Any = edges_all.max() + 1
        edge_hash: Any = edges_all[:, 0] * large_number + edges_all[:, 1]
        unique_indices: Any
        _, unique_indices = np.unique(edge_hash, return_index=True)
        unique_edges: np.ndarray = edges_all[unique_indices]

        # create the mapping from edge to midpoint node index
        for i, (n1, n2) in enumerate(unique_edges):
            edge_to_mid_index[(n1.item(), n2.item())] = node_count + i
            edge_to_mid_index[(n2.item(), n1.item())] = (
                node_count + i
            )  # add both directions for easy lookup

        # create mid nodes for unique edges
        new_node_tensor: torch.Tensor = self.nodes[unique_edges].mean(dim=1)
        self.nodes = torch.cat([self.nodes, new_node_tensor], dim=0)

        for old_name, new_name, element in selected:
            old_type = element.__class__.__name__
            new_type: str = supported_conversion[old_type]
            new_connectivity: torch.Tensor = self._build_quadratic_connectivity(
                old_type, element._elems, edge_to_mid_index
            )

            new_element: BaseElement = elements.initialize_element(
                element_type=new_type,
                elems_index=element._elems_index,
                elems=new_connectivity,
                part=self,
            )
            new_element.density = element.density
            if isinstance(element.materials, dict):
                new_element.materials = dict(element.materials)
            else:
                new_element.materials = element.materials
            if hasattr(element, "material_element_indices"):
                new_element.material_element_indices = {
                    name: np.asarray(indices, dtype=int).copy()
                    for name, indices in element.material_element_indices.items()
                }

            if new_name == old_name:
                self.delete_element(old_name)
                self.add_element(new_element, name=new_name)
            else:
                self.delete_element(old_name)
                self.add_element(new_element, name=new_name)

        self.mid_pt_idxmap = edge_to_mid_index
        self.mid_pt_idxmap_torch = torch.tensor(
            [[n1, n2, mid_idx] for (n1, n2), mid_idx in edge_to_mid_index.items()],
            dtype=torch.long,
        )

        if if_update_setnodes:
            for key in self.set_nodes:
                set_nodes: np.ndarray = self.set_nodes[key]
                new_set_nodes: set[Any] = set(set_nodes.tolist())
                for n1, n2 in unique_edges:
                    if n1 in new_set_nodes and n2 in new_set_nodes:
                        mid_idx: int = edge_to_mid_index[(n1, n2)]
                        new_set_nodes.add(mid_idx)
                self.set_nodes[key] = np.sort(np.array(list(new_set_nodes)))

    def _get_linear_edges_for_element_type(self, element_type: str) -> list[list[int]]:
        """
        Look up the vertex pairs that bound each edge of a linear cell.

        Args:
            element_type: Abaqus element type identifying the block.

        Returns:
            Get linear edges for element type.
        """
        if element_type == "C3D4":
            return [[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]]
        if element_type == "C3D6":
            return [
                [0, 1],
                [1, 2],
                [0, 2],
                [3, 4],
                [4, 5],
                [3, 5],
                [0, 3],
                [1, 4],
                [2, 5],
            ]
        if element_type in ["C3D8", "C3D8R"]:
            return [
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 0],
                [4, 5],
                [5, 6],
                [6, 7],
                [7, 4],
                [0, 4],
                [1, 5],
                [2, 6],
                [3, 7],
            ]
        raise ValueError(
            f"Unsupported element type '{element_type}' for edge extraction."
        )

    def _build_quadratic_connectivity(
        self,
        element_type: str,
        elems: torch.Tensor,
        edge_to_mid_index: dict[tuple[int, int], int],
    ) -> torch.Tensor:
        """
        Insert edge midpoints into the quadratic element connectivity.

        Args:
            element_type: Abaqus element type identifying the block.
            elems: Zero-based element connectivity in node order.
            edge_to_mid_index: Mapping from an undirected edge to its shared midpoint node index.

        Returns:
            Build quadratic connectivity.
        """

        def mid(i: int, j: int) -> torch.Tensor:
            """
            Mid.

            Args:
                i: I.
                j: J.

            Returns:
                Mid.
            """
            edge0: np.ndarray = elems[:, i].cpu().numpy()
            edge1: np.ndarray = elems[:, j].cpu().numpy()
            mid_idx: torch.Tensor = torch.tensor(
                [edge_to_mid_index[(n1, n2)] for n1, n2 in zip(edge0, edge1)],
                dtype=torch.long,
                device=elems.device,
            )
            return mid_idx

        if element_type == "C3D4":
            return torch.stack(
                [
                    elems[:, 0],
                    elems[:, 1],
                    elems[:, 2],
                    elems[:, 3],
                    mid(0, 1),
                    mid(1, 2),
                    mid(0, 2),
                    mid(0, 3),
                    mid(1, 3),
                    mid(2, 3),
                ],
                dim=1,
            )

        if element_type == "C3D6":
            return torch.stack(
                [
                    elems[:, 0],
                    elems[:, 1],
                    elems[:, 2],
                    elems[:, 3],
                    elems[:, 4],
                    elems[:, 5],
                    mid(0, 1),
                    mid(1, 2),
                    mid(0, 2),
                    mid(3, 4),
                    mid(4, 5),
                    mid(3, 5),
                    mid(0, 3),
                    mid(1, 4),
                    mid(2, 5),
                ],
                dim=1,
            )

        if element_type in ["C3D8", "C3D8R"]:
            return torch.stack(
                [
                    elems[:, 0],
                    elems[:, 1],
                    elems[:, 2],
                    elems[:, 3],
                    elems[:, 4],
                    elems[:, 5],
                    elems[:, 6],
                    elems[:, 7],
                    mid(0, 1),
                    mid(1, 2),
                    mid(2, 3),
                    mid(3, 0),
                    mid(4, 5),
                    mid(5, 6),
                    mid(6, 7),
                    mid(7, 4),
                    mid(0, 4),
                    mid(1, 5),
                    mid(2, 6),
                    mid(3, 7),
                ],
                dim=1,
            )

        raise ValueError(
            f"Unsupported element type '{element_type}' for quadratic connectivity."
        )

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
        if name in getattr(self.surfaces, "_connectivity", {}):
            return [
                surfaces.initialize_surfaces(rows)
                for rows in self.surfaces._connectivity[name]
            ]
        surface: list[Any] = []
        for surf_index in self.surfaces[name]:
            elem_ind: np.ndarray = surf_index[0]
            surf_ind: int = surf_index[1]
            for e in self.elems.values():
                s_now: list[BaseSurface] = e.extract_surface(surf_ind, elem_ind)
                surface += s_now
        if len(surface) == 0:
            raise ValueError(f"Surface {surf_ind} not found in the model.")
        else:
            return surfaces.merge_surfaces(surface)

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
        with open(file_path, "w", encoding="utf-8", newline="\n") as f:
            f.write("** Generated by torchfea Part.export_inp\n")
            f.write(f"*Part, name={part_name}\n")

            # Write nodes
            f.write("*Node\n")
            for node_id, node in enumerate(self.nodes, start=1):
                coords: list[Any] = node.tolist()
                f.write(f"{node_id}, {coords[0]}, {coords[1]}, {coords[2]}\n")

            # Write elements grouped by Abaqus element type
            elements_by_type: dict[str, list[BaseElement]] = {}
            for element in self.elems.values():
                elem_type: str = element.__class__.__name__
                elements_by_type.setdefault(elem_type, []).append(element)

            for elem_type, element_list in elements_by_type.items():
                f.write(f"*Element, type={elem_type}\n")
                for element in element_list:
                    connectivity: torch.Tensor = element._elems
                    element_ids: torch.Tensor = element._elems_index
                    for elem_row, elem_id in zip(connectivity, element_ids):
                        node_ids: list[str] = [
                            str(int(node_id.item()) + 1) for node_id in elem_row
                        ]
                        f.write(
                            f"{int(elem_id.item()) + 1}, " + ", ".join(node_ids) + "\n"
                        )

            # Write node sets
            for set_name, node_list in self.set_nodes.items():
                sorted_nodes: list[Any] = sorted(
                    np.asarray(node_list, dtype=int).tolist()
                )
                if len(sorted_nodes) == 0:
                    continue
                f.write(f"*Nset, nset={set_name}\n")
                for i in range(0, len(sorted_nodes), 10):
                    line_nodes: list[Any] = sorted_nodes[i : i + 10]
                    f.write(
                        ", ".join(str(node_id + 1) for node_id in line_nodes) + "\n"
                    )

            # Write surfaces
            for set_name, element_list in self.set_elements.items():
                sorted_elements: list[Any] = sorted(
                    np.asarray(element_list, dtype=int).tolist()
                )
                if not sorted_elements:
                    continue
                f.write(f"*Elset, elset={set_name}\n")
                for i in range(0, len(sorted_elements), 10):
                    f.write(
                        ", ".join(
                            str(element_id + 1)
                            for element_id in sorted_elements[i : i + 10]
                        )
                        + "\n"
                    )

            for surface_name in self.surfaces:
                surface_items: Any = self.surfaces[surface_name]
                if len(surface_items) == 0:
                    continue
                f.write(f"*Surface, type=ELEMENT, name={surface_name}\n")
                for elem_ids, surface_index in surface_items:
                    if isinstance(elem_ids, np.ndarray):
                        elem_ids_iter: list[int] = elem_ids.ravel().tolist()
                    elif isinstance(elem_ids, (list, tuple)):
                        elem_ids_iter = list(elem_ids)
                    else:
                        elem_ids_iter = [int(elem_ids)]
                    for elem_id in elem_ids_iter:
                        f.write(f"{int(elem_id) + 1}, S{int(surface_index) + 1}\n")

            f.write("*End Part\n")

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
        p: torch.Tensor = torch.tensor(0.0)
        for e in self.elems.values():
            p = p + e.potential_Energy(RGC, rotation_matrix=rotation_matrix)
        return p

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
        K_values: list[Any] | torch.Tensor = []
        K_indices: list[Any] | torch.Tensor = []
        R_values: list[Any] | torch.Tensor = []
        R_indices: list[Any] | torch.Tensor = []
        for e in self.elems.values():
            Ra_indice: torch.Tensor
            Ra_values: torch.Tensor
            Ka_indice: torch.Tensor
            Ka_value: torch.Tensor
            Ra_indice, Ra_values, Ka_indice, Ka_value = e.structural_Force(
                RGC=RGC, rotation_matrix=rotation_matrix
            )
            K_values.append(Ka_value)
            K_indices.append(Ka_indice)
            R_values.append(Ra_values)
            R_indices.append(Ra_indice)

        K_indices = torch.cat(K_indices, dim=1)
        K_values = torch.cat(K_values, dim=0)
        R_indices = torch.cat(R_indices, dim=0)
        R_values = torch.cat(R_values, dim=0)
        return R_indices, R_values, K_indices, K_values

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
        R_values: list[Any] | torch.Tensor = []
        R_indices: list[Any] | torch.Tensor = []
        for e in self.elems.values():
            Ra_indice: torch.Tensor
            Ra_values: torch.Tensor
            Ra_indice, Ra_values = e.structural_Force(
                RGC=RGC, rotation_matrix=rotation_matrix, if_onlyforce=True
            )
            R_values.append(Ra_values)
            R_indices.append(Ra_indice)
        R_indices = torch.cat(R_indices, dim=0)
        R_values = torch.cat(R_values, dim=0)
        return R_indices, R_values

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
        M_indices: list[Any] | torch.Tensor = []
        M_values: list[Any] | torch.Tensor = []
        for e in self.elems.values():
            Me_indice: torch.Tensor
            Me_value: torch.Tensor
            Me_indice, Me_value = e.get_mass_matrix(rotation_matrix=rotation_matrix)
            M_indices.append(Me_indice)
            M_values.append(Me_value)

        M_indices = torch.cat(M_indices, dim=1)
        M_values = torch.cat(M_values, dim=0)

        return M_indices, M_values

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
        import pyvista as pv

        if surf_name is None:
            surf_name = getattr(self, "exterior_surface", "extern")
            triangles: np.ndarray = self.surfaces.get_trimesh(surf_name).cpu().numpy()
        else:
            triangles = self.surfaces.get_trimesh(surf_name).cpu().numpy()
        nodes_transformed: np.ndarray = self.nodes.detach().cpu().numpy()

        mesh: PolyData = pv.PolyData(
            nodes_transformed,
            np.hstack([np.full((triangles.shape[0], 1), 3), triangles]),
        )
        return mesh


class Instance(BaseObj):
    """
    Place a part in an assembly with a translation and rotation.

    Attributes:
        _serialized_attributes_exclude: Transient attributes excluded from the
            serialized definition.
        part_name: Name of the part definition used by this instance.
        part: Part definition providing local geometry and element blocks.
        rotation_matrix: Rotation mapping local vector components into the global
            frame.
        _translation: Translation from part to assembly coordinates.
        _rotation: Rotation vector placing the part in global axes.
    """

    _serialized_attributes_exclude: ClassVar[list[str]] = [
        "part",
    ]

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

        super().__init__()

        self.part_name: str = part_name

        self.part: Part | ImportedPart | None = None

        if translation is not None:
            self._translation: torch.Tensor = torch.as_tensor(
                translation, dtype=torch.get_default_dtype(), device="cpu"
            )
        else:
            self._translation: torch.Tensor = torch.zeros(3, device="cpu")
            """the translation vector of the instance"""

        if rotation is not None:
            self._rotation: torch.Tensor = torch.as_tensor(
                rotation, dtype=torch.get_default_dtype(), device="cpu"
            )
        else:
            self._rotation: torch.Tensor = torch.zeros(3, device="cpu")
            """the rotation vector of the instance defined in exponential map"""

        self.rotation_matrix: torch.Tensor = (
            Rotation.from_rotvec(self._rotation).as_matrix()
            if torch.any(self._rotation != 0)
            else None
        )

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
        return self._transform(self.part.nodes, self._rotation) + self._translation.to(
            self.part.nodes
        )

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

    @staticmethod
    def _transform(
        vector0: torch.Tensor, rotation_vector: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Rotate a 3D vector by a rotation vector

        Args:
            vector0: 3D vector (n, 3)
            rotation_vector: rotation vector (3,)

        Returns:
            3D vector (n, 3)
        """
        vector0 = vector0.view(-1, 3)
        if rotation_vector is None:
            return vector0

        return Rotation.from_rotvec(rotation_vector.to(vector0)).apply(vector0)

    def set_required_DoFs(self, RGC_remain_index: list[np.ndarray]) -> list[np.ndarray]:
        """
        Update the masks identifying independent degrees of freedom.

        Args:
            RGC_remain_index: Mask or indices identifying retained redundant degrees
                of freedom.

        Returns:
            Updated masks identifying the retained redundant coordinate components.
        """
        for e in self.part.elems.values():
            RGC_remain_index[self._RGC_index] = e.set_required_DoFs(
                RGC_remain_index[self._RGC_index]
            )
        return RGC_remain_index

    def set_RGC_index(self, index: int) -> None:
        """
        Record the object's position in the list of coordinate fields.

        Args:
            index: Zero-based position in the requested collection.
        """
        super().set_RGC_index(index)

    def initialize(self, assembly: Assembly) -> None:
        """
        Bind model data and prepare the cached quantities used during assembly.

        Args:
            assembly: Assembly providing the model geometry and registered objects.
        """
        super().initialize(assembly=assembly)

    def get_mass_matrix(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Assemble the sparse mass entries for this object.

        Returns:
            Sparse mass indices and their corresponding values.
        """
        mass_indices: torch.Tensor
        mass_values: torch.Tensor
        mass_indices, mass_values = self.part.get_mass_matrix(self.rotation_matrix)
        return mass_indices + self._index_start, mass_values

    def refine_RGC(self, RGC: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Reconstruct the redundant coordinate field for this object.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Refine RGC.
        """
        RGC_out: list[torch.Tensor] = RGC
        RGC_out[self._RGC_index] = self.part.refine_RGC(RGC[self._RGC_index])
        return RGC_out

    def potential_energy(self, RGC: list[torch.Tensor]) -> torch.Tensor:
        """
        Evaluate the potential energy at the supplied displacement.

        Args:
            RGC: Per-object redundant coordinate fields before reduction.

        Returns:
            Potential energy at the supplied displacement.
        """
        return self.part.potential_energy(
            RGC=RGC[self._RGC_index], rotation_matrix=self.rotation_matrix
        )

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
        if if_onlyforce:
            R_indices: torch.Tensor
            R_values: torch.Tensor
            R_indices, R_values = self.part.structural_force(
                RGC[self._RGC_index], rotation_matrix=self.rotation_matrix
            )
            return R_indices + self._index_start, R_values

        K_indices: torch.Tensor
        K_values: torch.Tensor
        R_indices, R_values, K_indices, K_values = self.part.structural_stiffness(
            RGC[self._RGC_index], rotation_matrix=self.rotation_matrix
        )
        return (
            R_indices + self._index_start,
            R_values,
            K_indices + self._index_start,
            K_values,
        )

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
        import pyvista as pv

        if hasattr(self.part, "_view"):
            mesh: PolyData = self.part.get_mesh(surf_name)
            if RGC is not None:
                rows: Any = mesh.point_data.get(
                    "vtkOriginalPointIds", np.arange(mesh.n_points)
                )
                mesh.points = (
                    mesh.points + RGC[self._RGC_index][rows].detach().cpu().numpy()
                )
            return mesh
        if surf_name is None:
            surf_name = self.exterior_surface
        if surf_name == "":
            return pv.PolyData()

        triangles: np.ndarray = self.surfaces.get_trimesh(surf_name).cpu().numpy()
        nodes_transformed: np.ndarray = self.nodes.detach().cpu().numpy()

        if RGC is not None:
            nodes_transformed = (
                nodes_transformed + RGC[self._RGC_index].detach().cpu().numpy()
            )

        mesh = pv.PolyData(
            nodes_transformed,
            np.hstack([np.full((triangles.shape[0], 1), 3), triangles]),
        )
        return mesh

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
