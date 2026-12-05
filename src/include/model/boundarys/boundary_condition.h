#pragma once
#include <string>
#include <vector>
namespace torchfea
{
    struct Instance;
    struct BoundaryCondition
    {
        std::string m_instance, m_node_set;
        std::string m_name;
    };
    /// Collects the fixed nodes of all prescribed boundaries.
    /// @param[in] p_instance Instance providing the named node sets.
    /// @param[in] p_boundaries Boundary conditions active on the instance.
    /// @return A fixed-node mask in mesh order.
    std::vector<bool> fixed_nodes(const Instance &p_instance,
                                  const std::vector<BoundaryCondition> &p_boundaries);
} // namespace torchfea
