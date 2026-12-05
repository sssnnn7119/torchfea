#include "model/constraints/couple.h"
#include "model/instance.h"
#include <algorithm>
#include <stdexcept>

namespace torchfea
{
    std::vector<int> coupled_node_owners(const Instance &p_instance, const std::vector<Couple> &p_constraints,
                                         std::size_t p_reference_count)
    {
        std::vector<int> owners(p_instance.m_part->m_nodes.size(), -1);

        for (const auto &couple : p_constraints)
        {
            if (couple.m_reference_point < 0 ||
                size_t(couple.m_reference_point) >= p_reference_count)
            {
                throw std::invalid_argument("Invalid coupling target");
            }
            for (int node_index : p_instance.require_node_set(p_instance.m_part->table_name(couple.m_instance, couple.m_node_set)))
            {
                if (owners[node_index] >= 0)
                {
                    throw std::invalid_argument("Overlapping boundary/coupling");
                }
                owners[node_index] = couple.m_reference_point;
            }
        }
        return owners;
    }
} // namespace torchfea
