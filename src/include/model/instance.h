#pragma once
#include "model/part.h"
#include <memory>
#include <optional>
namespace torchfea
{
    struct Instance
    {
        std::string m_name;
        std::shared_ptr<const Part> m_part;
        std::map<std::string, std::optional<std::vector<int>>> m_node_set_changes;

        /// Looks up a required node set and reports a missing name.
        ///
        /// @param[in] p_name Registered name used for lookup.
        /// @return Required node set and reports a missing name.
        const std::vector<int> &require_node_set(const std::string &p_name) const
        {
            const auto *nodes = node_set(p_name);
            if (!nodes)
                throw std::invalid_argument("Unknown node set " + p_name);
            return *nodes;
        }
        /// Looks up a node set by name.
        ///
        /// @param[in] p_name Registered name used for lookup.
        /// @return Node set by name.
        const std::vector<int> *node_set(const std::string &p_name) const
        {
            const auto change = m_node_set_changes.find(p_name);
            if (change != m_node_set_changes.end())
                return change->second ? &*change->second : nullptr;
            const auto found = m_part->m_node_sets.find(p_name);
            return found == m_part->m_node_sets.end() ? nullptr : &found->second;
        }
    };
} // namespace torchfea
