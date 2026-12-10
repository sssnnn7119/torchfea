#pragma once

#include "inp/records.h"

namespace torchfea::inp
{
    /// Borrowed mesh records for one import or query. Recreate after editing the record list.
    struct Mesh
    {
        /// Collects mesh keywords from one document or part for solver import.
        ///
        /// @param[in] p_content Direct children of the document or part.
        explicit Mesh(const RecordList &p_content);

        /// @return Original Abaqus node labels in block order as a one-dimensional int64 tensor.
        torch::Tensor get_node_labels() const;
        /// @return Cartesian coordinates in the same order as get_node_labels(), shape [node, 3].
        torch::Tensor get_coordinates() const;
        /// Resolves node labels across repeated or nested node sets.
        ///
        /// @param[in] p_name Node set name.
        /// @return Unique sorted Abaqus labels.
        torch::Tensor node_set_labels(const std::string &p_name) const;
        /// Resolves element labels across repeated or nested element sets.
        ///
        /// @param[in] p_name Element set name.
        /// @return Unique sorted Abaqus labels.
        torch::Tensor element_set_labels(const std::string &p_name) const;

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
    };
} // namespace torchfea::inp
