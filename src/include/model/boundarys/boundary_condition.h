#pragma once
#include <string>
#include <vector>
namespace torchfea
{
    struct Instance;
    struct BoundaryCondition
    {
        std::string m_instance, m_node_set, m_name;
        int m_axes = 7;       // Bit positions match indexDoF.
        int m_reference = -1; // Node set when negative, otherwise a six-component reference point.
    };
    std::vector<int> fixed_components(const Instance &p_instance,
                                      const std::vector<BoundaryCondition> &p_boundaries);
} // namespace torchfea
