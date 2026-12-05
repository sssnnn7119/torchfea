#pragma once
#include <string>
#include <vector>
#include <cstddef>
namespace torchfea
{
    struct Instance;
    struct Couple
    {
        std::string m_instance, m_node_set;
        int m_reference_point;
        std::string m_name;
    };
    /// Assigns coupled nodes to controlling reference points and checks for overlapping constraints.
    /// @param[in] p_instance Instance providing the named node sets.
    /// @param[in] p_constraints Rigid couplings active on the instance.
    /// @param[in] p_reference_count Number of available reference points.
    /// @param[in] p_fixed Fixed-node mask in mesh order.
    /// @return Reference point index for each coupled node, or -1 otherwise.
    std::vector<int> coupled_node_owners(const Instance &p_instance, const std::vector<Couple> &p_constraints,
                                         std::size_t p_reference_count, const std::vector<bool> &p_fixed);
} // namespace torchfea
