#pragma once

#include "part/part.h"

namespace torchfea::cad
{
    /// A triangulated shell or preview, in zero-based local numbering.
    struct TriangleMesh
    {
        torch::Tensor m_nodes;        ///< Coordinates [N,3].
        torch::Tensor m_triangles;    ///< Vertex rows [T,3].
        torch::Tensor m_surface_tags; ///< Gmsh surface tag per preview face, optional on input.
    };

    /// One linear volume mesh independent of the Gmsh session.
    struct MeshData
    {
        torch::Tensor m_nodes;                                      ///< CPU float64 coordinates [N,3].
        torch::Tensor m_connectivity;                               ///< CPU int64 node rows [E,4].
        std::map<std::string, std::vector<int64_t>> m_node_sets;    ///< Named local node rows.
        std::map<std::string, std::vector<int64_t>> m_element_sets; ///< Block-local rows for material assignment.
        std::map<std::string, SurfaceDefinition> m_surfaces;        ///< Named C3D4 face groups.

        /// Creates one material-free block named C3D4.
        /// @param[in] p_order One for linear, two for promotion during runtime construction.
        /// @return Independent part definition ready for material assignments.
        PartDefinition to_part(uint8_t p_order = 1) const;
    };
}
