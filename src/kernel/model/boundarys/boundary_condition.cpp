#include "model/boundarys/boundary_condition.h"
#include "model/instance.h"
#include <stdexcept>

namespace torchfea
{
    std::vector<bool> fixed_nodes(const Instance &p_instance,
                                  const std::vector<BoundaryCondition> &p_boundaries)
    {
        std::vector<bool> fixed(p_instance.m_part->m_nodes.size());
        for (const auto &boundary : p_boundaries)
        {
            if (boundary.m_instance != p_instance.m_name)
            {
                throw std::invalid_argument("Unknown boundary instance " + boundary.m_instance);
            }
            for (int node_index : p_instance.m_part->m_node_sets.at(boundary.m_node_set))
            {
                fixed[node_index] = true;
            }
        }
        return fixed;
    }
} // namespace torchfea
