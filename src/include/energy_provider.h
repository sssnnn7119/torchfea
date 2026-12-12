#pragma once

#include "component.h"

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
        ForceContribution m_force;  ///< Local contributions to full force.
        torch::Tensor m_indices;    ///< Tangent COO coordinates [2,k].
        torch::Tensor m_values;     ///< Tangent coefficients [k].

        /// Expands entity displacement indices into dense local COO tangent coordinates.
        ///
        /// @param[in] p_dofs Full component indices [entity,local degree of freedom].
        /// @return COO coordinates for consecutive dense local tangent blocks.
        static torch::Tensor coo_indices(const torch::Tensor &p_dofs);
    };

    /// Provides component contributions before boundary and constraint elimination.
    class EnergyProvider : public ComponentRuntime
    {
    public:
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
}  // namespace torchfea
