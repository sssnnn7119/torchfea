#pragma once
#include "model/elements/element_block.h"
#include "model/elements/material_region.h"
#include <map>
#include <stdexcept>
#include <span>
namespace torchfea
{
    /// Stores global mesh buffers for array-based ABI access and numerical reduction.
    struct PlacedMesh
    {
        std::string m_name;
        std::map<std::string, size_t> m_instance_sizes;
        std::vector<std::string> m_instance_order;
        std::map<std::string, std::string> m_block_types, m_block_instances;
        std::vector<Point> m_nodes;
        std::map<std::string, std::vector<int32_t>> m_cells; // Mesh views in element order per type.
        std::map<std::string, std::vector<int32_t>> m_labels;
        std::map<std::string, std::vector<double>> m_densities;
        std::map<std::string, std::vector<MaterialRegion>> m_regions;
        std::vector<ElementBlock> m_element_blocks;
        std::map<std::string, std::vector<int>> m_node_sets;
        std::map<std::string, std::vector<Face>> m_surfaces; // Triangles for mesh display.
        std::map<std::string, std::map<int, std::vector<int32_t>>>
            m_surface_cells; // Original integration faces.

        /// Resolves a local collection name to the placed mesh table.
        ///
        /// @param[in] p_instance Instance.
        /// @param[in] p_name Registered name used for lookup.
        /// @return Local collection name to the placed mesh table.
        std::string table_name(const std::string &p_instance, const std::string &p_name) const
        {
            if (this->m_instance_sizes.empty() && p_instance == this->m_name)
                return p_name;
            if (!this->m_instance_sizes.contains(p_instance))
                throw std::invalid_argument("Unknown instance " + p_instance);
            return std::to_string(p_instance.size()) + ":" + p_instance + p_name;
        }
        /// Resolves the reference cell of a named element block.
        ///
        /// @param[in] p_name Registered name used for lookup.
        /// @return Reference cell of a named element block.
        const std::string &block_type(const std::string &p_name) const
        {
            if (this->m_block_types.empty())
                return p_name;
            return this->m_block_types.at(p_name);
        }
    };

    /// Builds a contiguous mesh while retaining instance-local collections.
    class MeshBuilder
    {
        PlacedMesh m_mesh;
        std::vector<std::pair<std::string, size_t>> m_offsets;

      public:
        /// Appends a placed instance and records its global node range.
        ///
        /// @param[in] p_name Registered name used for lookup.
        /// @param[in] p_coordinates Coordinates.
        void add_instance(const std::string &p_name, std::span<const double> p_coordinates);
        /// Appends local node indices for a solid block, surface or node set.
        ///
        /// @param[in] p_instance Instance.
        /// @param[in] p_name Registered name used for lookup.
        /// @param[in] p_type Type.
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        void add_table(size_t p_instance, const std::string &p_name, const std::string &p_type,
                       std::span<const int32_t> p_indices);
        /// Transfers ownership of the validated mesh.
        ///
        /// @return Owned part with the assembled mesh and named regions.
        PlacedMesh finish() &&;
        /// Stores mesh tables, labels, and material assignments in archive order.
        ///
        /// @param[in] p_part PlacedMesh containing the mesh and its named regions.
        /// @return Serialized mesh data excluding nodal coordinates.
        static std::string encode_layout(const PlacedMesh &p_part);
        /// Restores placed tables against the coordinate rows of a model archive.
        ///
        /// @param[in] p_layout Serialized mesh data excluding nodal coordinates.
        /// @param[in] p_nodes Nodal coordinates in mesh order.
        /// @return PlacedMesh reconstructed from the layout and supplied coordinates.
        static PlacedMesh decode_layout(const std::string &p_layout, std::span<const Point> p_nodes);
    };
} // namespace torchfea
