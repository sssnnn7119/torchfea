#pragma once
#include "model/elements/element_block.h"
#include <map>
#include "model/elements/material_region.h"
namespace torchfea
{
    struct Part
    {
        std::string m_name;
        std::map<std::string, size_t> m_instance_sizes;
        std::vector<std::string> m_instance_order;
        std::map<std::string, std::string> m_block_types, m_block_instances;
        /// Resolves a local collection name to the placed mesh table.
        ///
        /// @param[in] p_instance Instance.
        /// @param[in] p_name Registered name used for lookup.
        /// @return Local collection name to the placed mesh table.
        std::string table_name(const std::string &p_instance, const std::string &p_name) const;
        /// Resolves the reference cell of a named element block.
        ///
        /// @param[in] p_name Registered name used for lookup.
        /// @return Reference cell of a named element block.
        const std::string &block_type(const std::string &p_name) const;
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
    };
} // namespace torchfea
