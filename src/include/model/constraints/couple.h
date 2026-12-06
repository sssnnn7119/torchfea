#pragma once
#include "model/constraints/base.h"
#include <string>
#include <vector>
#include <cstddef>
namespace torchfea
{
    struct Instance;
    struct Couple : BaseConstraint
    {
        /// Creates a coupling for archive reconstruction.
        Couple() = default;
        /// Couples a named node set to an existing reference point.
        /// @param[in] p_instance Instance owning the node set.
        /// @param[in] p_node_set Local node-set name.
        /// @param[in] p_reference_point Index of the controlling reference point.
        /// @param[in] p_name Constraint name.
        Couple(std::string p_instance, std::string p_node_set, int p_reference_point, std::string p_name);
        /// Assigns the reference point to each node of this rigid coupling.
        /// @param[in] p_instance Placed nodes and node sets.
        /// @param[in] p_reference_count Number of available reference points.
        /// @param[in,out] p_owners Controlling reference-point index per node, or -1 when unassigned.
        void assign_owners(const Instance &p_instance, size_t p_reference_count,
                           std::span<int> p_owners) const override;

        std::string m_instance, m_node_set;
        int m_reference_point = -1;
        std::string m_name;
    };
    /// Assigns coupled nodes to controlling reference points and checks for overlapping constraints.
    /// @param[in] p_instance Instance providing the named node sets.
    /// @param[in] p_constraints Rigid couplings active on the instance.
    /// @param[in] p_reference_count Number of available reference points.
    /// @return Reference point index for each coupled node, or -1 otherwise.
    std::vector<int> coupled_node_owners(const Instance &p_instance, const std::vector<Couple> &p_constraints,
                                         std::size_t p_reference_count);
} // namespace torchfea
