#pragma once

#include "component.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace torchfea
{
    /// Unassembled force entries in full coordinates.
    struct ForceContribution
    {
        torch::Tensor m_indices; ///< Global indices [n].
        torch::Tensor m_values;  ///< Force values [n].
    };

    /// Consistent force and tangent from the same component evaluation.
    struct ForceAndTangent
    {
        ForceContribution m_force; ///< Local contributions to full force.
        torch::Tensor m_indices;   ///< Tangent COO coordinates [2,k].
        torch::Tensor m_values;    ///< Tangent coefficients [k].

        /// Expands one dense local tangent into its row-major COO coordinates.
        /// @param[in] p_indices Full coordinates of the force entries.
        /// @return Ordered row and column indices [2,n*n].
        static torch::Tensor dense_coo_indices(const torch::Tensor &p_indices)
        {
            const auto size = p_indices.numel();
            return torch::stack({p_indices.repeat_interleave(size), p_indices.repeat({size})});
        }

        /// Builds one row-major 3x3 COO block for each distinct ordered node pair.
        ///
        /// @param[in] p_connectivity Element or face groups [entity,node] in evaluation order.
        /// @param[in] p_num_nodes Number of nodes in the prepared part, including midside nodes.
        /// @param[in] p_offset First displacement coordinate of this part or instance.
        /// @return Unique COO indices [2,9*pairs] and a block index per local [entity,a,b].
        static std::pair<torch::Tensor, torch::Tensor> coo_indices(const std::vector<torch::Tensor> &p_connectivity,
                                                                   int64_t p_num_nodes, int64_t p_offset);
    };

    /// Provides component contributions before boundary and constraint elimination.
    class EnergyProvider
    {
    public:
        /// Allows destruction through the energy contribution interface.
        virtual ~EnergyProvider() = default;

        /// Evaluates the potential energy of this component.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @return Potential energy of this component.
        virtual torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const = 0;

        /// Evaluates this component's force entries in full coordinates.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @return Full-coordinate force entries.
        virtual ForceContribution get_force(const torch::Tensor &p_rgc) const = 0;

        /// Evaluates force and its consistent full-coordinate tangent together.
        ///
        /// @param[in] p_rgc Full displacement vector.
        /// @return Force and its full-coordinate tangent.
        virtual ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const = 0;
    };
} // namespace torchfea
