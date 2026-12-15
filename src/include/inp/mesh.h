#pragma once

#include "inp/records.h"

namespace torchfea::inp
{
    /// Borrowed mesh records for one import or query. Recreate after editing the record list.
    struct Mesh
    {
        /// Node blocks in input order.
        std::vector<const Nodes *> m_node_blocks;

        /// Elements in input order.
        std::vector<const Elements *> m_elements;

        /// Node sets in input order.
        std::vector<const NodeSet *> m_node_sets;

        /// Element sets in input order.
        std::vector<const ElementSet *> m_element_sets;

        /// Surfaces in input order.
        std::vector<const Surface *> m_surfaces;

        /// Sections in input order.
        std::vector<const SolidSection *> m_sections;

        /// Collects mesh keywords from one document or part for solver import.
        ///
        /// @param[in] p_content Direct children of the document or part.
        explicit Mesh(const RecordList &p_content);

        /// Copies the source node labels in block order.
        ///
        /// @return Original Abaqus node labels in record order.
        std::vector<int64_t> get_node_labels() const;

        /// Copies the source reference coordinates in node block order.
        ///
        /// @return Independent CPU float64 Cartesian coordinates [node,3].
        torch::Tensor get_coordinates() const;

        /// Resolves node labels across repeated or nested node sets.
        ///
        /// @param[in] p_name Node set name.
        /// @return Unique sorted Abaqus labels.
        std::vector<int64_t> get_node_set_labels(const std::string &p_name) const;

        /// Resolves element labels across repeated or nested element sets.
        ///
        /// @param[in] p_name Element set name.
        /// @return Unique sorted Abaqus labels.
        std::vector<int64_t> get_element_set_labels(const std::string &p_name) const;
    };
} // namespace torchfea::inp
