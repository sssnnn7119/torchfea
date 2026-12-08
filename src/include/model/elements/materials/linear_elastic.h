#pragma once

#include "model/elements/materials/base.h"

namespace torchfea
{
    class LinearElastic : public Materials_Base
    {
      public:
        /// Initialize a linear elastic material for large deformation.
        LinearElastic(MaterialParameter p_E, MaterialParameter p_nu);
        /// Evaluates energy using invariants computed from F.
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F = {}) const override;
        /// Compute the strain energy density for large deformation linear elasticity.
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F, const torch::Tensor &p_I1,
                                               const torch::Tensor &p_J = {}) const;
        /// Constitutive response for the ``Element_3D`` total-Lagrangian form.
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(
            const torch::Tensor &p_F, torch::Tensor p_J = {}, torch::Tensor p_Jneg = {},
            torch::Tensor p_invF = {}, torch::Tensor p_I1 = {}) const override;
        int m_type;
        torch::Tensor m_E;
        torch::Tensor m_nu;
        torch::Tensor m_lambda_;
        torch::Tensor m_mu;

      private:
        /// Broadcast material parameter to [g, e] shape.
        torch::Tensor _broadcast_param(const torch::Tensor &p_x, const torch::Tensor &p_F) const;
    };
} // namespace torchfea
