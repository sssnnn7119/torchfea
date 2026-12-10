#pragma once
#include "model/component.h"

namespace torchfea
{
    /// Unassembled force entries in full coordinates.
    struct ForceContribution
    {
        torch::Tensor m_indices;  ///< Global indices [n].
        torch::Tensor m_values;   ///< Force values [n].
    };
    /// Consistent force and tangent from the same component evaluation.
    struct ForceAndTangent
    {
        /// @param[in] p_dofs Full component indices [entity,local degree of freedom].
        /// @return COO coordinates for consecutive dense local tangent blocks.
        static torch::Tensor coo_indices(const torch::Tensor &p_dofs);
        ForceContribution m_force;  ///< Local contributions to full force.
        torch::Tensor m_indices;    ///< Tangent COO coordinates [2,k].
        torch::Tensor m_values;     ///< Tangent coefficients [k].
    };
    /// Provides component contributions before boundary and constraint elimination.
    class EnergyProvider : public Component
    {
    public:
        /// @param[in] p_rgc Full displacement vector.
        /// @return Potential energy of this component.
        virtual torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const = 0;
        /// @param[in] p_rgc Full displacement vector.
        /// @return Full-coordinate force entries.
        virtual ForceContribution get_force(const torch::Tensor &p_rgc) const = 0;
        /// @param[in] p_rgc Full displacement vector.
        /// @return Force and its full-coordinate tangent.
        virtual ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const = 0;
    };
}  // namespace torchfea
