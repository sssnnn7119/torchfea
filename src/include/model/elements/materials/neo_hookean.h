#pragma once

#include "model/elements/materials/base.h"

namespace torchfea
{
    class NeoHookean : public Materials_Base
    {
      public:
        /// Initializes the material parameters.
        NeoHookean(MaterialParameter p_mu, MaterialParameter p_kappa);
        /// Accesses the material parameter.
        torch::Tensor mu() const;
        /// Accesses the material parameter.
        void mu(MaterialParameter p_value);
        /// Accesses the material parameter.
        torch::Tensor kappa() const;
        /// Accesses the material parameter.
        void kappa(MaterialParameter p_value);
        /// Returns the energy density for the supplied deformation gradients.
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F = {}) const override;
        /// Returns the transposed first Piola stress and its consistent tangent.
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(
            const torch::Tensor &p_F, torch::Tensor p_J = {}, torch::Tensor p_Jneg = {},
            torch::Tensor p_invF = {}, torch::Tensor p_I1 = {}) const override;
        int m_type;

      private:
        torch::Tensor m_mu;
        torch::Tensor m_kappa;
    };
} // namespace torchfea
