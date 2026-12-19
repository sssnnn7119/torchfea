#pragma once

#include "cad/mesh.h"

namespace torchfea::cad
{
    /// Volume bounded by one watertight triangle shell and optional sealed cavities.
    class CADBoundary
    {
    public:
        /// @param[in] p_mesh Closed outer shell.
        /// @param[in] p_name Surface and node set name.
        void set_exterior(TriangleMesh p_mesh, std::string p_name = "surface_0_All");
        /// @param[in] p_mesh Closed interior shell.
        /// @param[in] p_name Optional surface and node set name.
        /// @return Assigned name.
        std::string add_cavity(TriangleMesh p_mesh, std::string p_name = {});
        /// @param[in] p_mesh_size Positive target length for the volume mesh.
        /// @return Tetrahedral mesh preserving the supplied surface triangles.
        MeshData mesh_data(double p_mesh_size) const;
        /// @param[in] p_mesh_size Positive target length for the volume mesh.
        /// @param[in] p_order One or two.
        /// @return One material-free part.
        PartDefinition mesh(double p_mesh_size, uint8_t p_order = 1) const
        {
            return this->mesh_data(p_mesh_size).to_part(p_order);
        }

    private:
        std::pair<std::string, TriangleMesh> m_exterior;              ///< Outer shell, always first in the volume.
        std::vector<std::pair<std::string, TriangleMesh>> m_cavities; ///< Named interior boundaries.
    };
}
