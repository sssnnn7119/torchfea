#include "model/constraints/couple.h"
#include "model/instance.h"
#include <algorithm>
#include <stdexcept>

namespace torchfea
{
    std::vector<int> coupled_node_owners(const Instance &p_instance, const std::vector<Couple> &p_constraints,
                                         std::size_t p_reference_count, const std::vector<bool> &p_fixed)
    {
        std::vector<int> owners(p_instance.m_part->m_nodes.size(), -1);
        std::vector<bool> used(p_reference_count);
        for (const auto &couple : p_constraints)
        {
            if (couple.m_instance != p_instance.m_name || couple.m_reference_point < 0 ||
                size_t(couple.m_reference_point) >= used.size())
            {
                throw std::invalid_argument("Invalid coupling target");
            }
            for (int node_index : p_instance.m_part->m_node_sets.at(couple.m_node_set))
            {
                if (p_fixed[node_index] || owners[node_index] >= 0)
                {
                    throw std::invalid_argument("Overlapping boundary/coupling");
                }
                owners[node_index] = couple.m_reference_point;
                used[couple.m_reference_point] = true;
            }
        }
        if (std::find(used.begin(), used.end(), false) != used.end())
        {
            throw std::invalid_argument("Unconnected reference point");
        }
        return owners;
    }
} // namespace torchfea
