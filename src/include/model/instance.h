#pragma once
#include "model/part.h"
#include "model/obj_base.h"
#include <functional>
#include <memory>
#include <optional>
#include <utility>
namespace torchfea
{
    struct Instance : BaseObject
    {
        /// Creates a placement whose part will be assigned during model construction.
        Instance() = default;
        /// Creates a placement that owns a reference to its immutable part geometry.
        /// @param[in] p_name Instance name.
        /// @param[in] p_part Part shared by this placement.
        Instance(std::string p_name, std::shared_ptr<const Part> p_part)
            : m_name(std::move(p_name)), m_part(std::move(p_part)) {}
        /// Returns the number of Cartesian nodal components in the placement.
        size_t redundant_dof_count() const override { return m_part ? 3 * m_part->m_nodes.size() : 0; }

        std::string m_name;
        std::shared_ptr<const Part> m_part;
        std::map<std::string, std::optional<std::vector<int>>> m_node_set_changes;

        /// Looks up a required node set and reports a missing name.
        ///
        /// @param[in] p_name Registered name used for lookup.
        /// @return Required node set and reports a missing name.
        const std::vector<int> &require_node_set(const std::string &p_name) const
        {
            const auto nodes = node_set(p_name);
            if (!nodes)
                throw std::invalid_argument("Unknown node set " + p_name);
            return nodes->get();
        }
        /// Looks up a node set by name.
        ///
        /// @param[in] p_name Registered name used for lookup.
        /// @return Node set by name.
        std::optional<std::reference_wrapper<const std::vector<int>>> node_set(const std::string &p_name) const
        {
            const auto change = m_node_set_changes.find(p_name);
            if (change != m_node_set_changes.end())
                return change->second ? std::optional{std::cref(*change->second)} : std::nullopt;
            const auto found = m_part->m_node_sets.find(p_name);
            return found == m_part->m_node_sets.end() ? std::nullopt : std::optional{std::cref(found->second)};
        }
    };
} // namespace torchfea
