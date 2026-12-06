#include "model/constraints/couple.h"
#include "model/instance.h"
#include <algorithm>
#include <stdexcept>

namespace torchfea
{
    Couple::Couple(std::string p_instance, std::string p_node_set, int p_reference_point, std::string p_name)
        : m_instance(std::move(p_instance)), m_node_set(std::move(p_node_set)),
          m_reference_point(p_reference_point), m_name(std::move(p_name)) {}

    void Couple::assign_owners(const Instance &p_instance, size_t p_reference_count,
                               std::span<int> p_owners) const
    {
        if (m_reference_point < 0 || static_cast<size_t>(m_reference_point) >= p_reference_count)
            throw std::invalid_argument("Invalid coupling target");
        const auto node_set = p_instance.m_part->table_name(m_instance, m_node_set);
        for (int node_index : p_instance.require_node_set(node_set))
        {
            if (p_owners[node_index] >= 0)
                throw std::invalid_argument("Overlapping boundary/coupling");
            p_owners[node_index] = m_reference_point;
        }
    }

    std::vector<int> coupled_node_owners(const Instance &p_instance, const std::vector<Couple> &p_constraints,
                                         std::size_t p_reference_count)
    {
        std::vector<int> owners(p_instance.m_part->m_nodes.size(), -1);

        for (const auto &couple : p_constraints)
            couple.assign_owners(p_instance, p_reference_count, owners);
        return owners;
    }
} // namespace torchfea
