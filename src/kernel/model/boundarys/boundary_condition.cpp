#include "model/boundarys/boundary_condition.h"
#include "model/instance.h"

namespace torchfea
{
    std::vector<int> fixed_components(const Instance &p_instance,
                                      const std::vector<BoundaryCondition> &p_boundaries)
    {
        std::vector<int> fixed(p_instance.m_part->m_nodes.size());
        for (const auto &bc : p_boundaries)
            if (bc.m_reference < 0)
                for (int node : p_instance.require_node_set(p_instance.m_part->table_name(bc.m_instance, bc.m_node_set)))
                    fixed[node] |= bc.m_axes;
        return fixed;
    }
} // namespace torchfea
