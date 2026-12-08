#pragma once

#include "model/elements/materials/base.h"

#include <array>

namespace torchfea
{
    // Python _InvariantHyperelastic starts with a reserved C++ identifier.
    class InvariantHyperelastic : public Materials_Base
    {
      public:
        static constexpr int m_type = 1;
        /// Evaluates energy using invariants computed from F.
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F = {}) const override;
        /// Returns the energy density for the supplied deformation gradients.
        virtual torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F, const torch::Tensor &p_I1,
                                                       torch::Tensor p_J = {}) const;
        /// Returns the transposed first Piola stress and its consistent tangent.
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(
            const torch::Tensor &p_F, torch::Tensor p_J = {}, torch::Tensor p_Jneg = {},
            torch::Tensor p_invF = {}, torch::Tensor p_I1 = {}) const override;

      protected:
        /// Preserves tensor parameters and converts scalars to the default dtype.
        static torch::Tensor _as_parameter(MaterialParameter p_value);
        /// Broadcast a scalar, Gaussian-wise, or element-wise parameter.
        static torch::Tensor _parameter_field(torch::Tensor p_value, const torch::Tensor &p_F);
        /// Return W and its first/second invariant derivatives.
        virtual std::array<torch::Tensor, 10> _energy_derivatives(const torch::Tensor &p_I1bar,
                                                                  const torch::Tensor &p_I2bar,
                                                                  const torch::Tensor &p_J) const;
    };
} // namespace torchfea
