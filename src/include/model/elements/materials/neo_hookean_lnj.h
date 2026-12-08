#pragma once

#include "model/elements/materials/neo_hookean.h"

namespace torchfea
{
    class NeoHookeanLnJ : public NeoHookean
    {
      public:
        using NeoHookean::NeoHookean;
        /// Returns the energy density for the supplied deformation gradients.
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F = {}) const override;
        /// Returns the transposed first Piola stress and its consistent tangent.
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(
            const torch::Tensor &p_F, torch::Tensor p_J = {}, torch::Tensor p_Jneg = {},
            torch::Tensor p_invF = {}, torch::Tensor p_I1 = {}) const override;
    };
} // namespace torchfea
