#pragma once

#include "model/elements/materials/invariant_hyperelastic.h"

namespace torchfea
{
    class MooneyRivlin : public InvariantHyperelastic
    {
      public:
        /// Initializes the material parameters.
        MooneyRivlin(MaterialParameter p_c10, MaterialParameter p_c01, MaterialParameter p_kappa);
        torch::Tensor m_c10;
        torch::Tensor m_c01;
        torch::Tensor m_kappa;

      protected:
        /// Returns energy and its first and second invariant derivatives.
        std::array<torch::Tensor, 10> _energy_derivatives(const torch::Tensor &p_I1bar,
                                                          const torch::Tensor &p_I2bar,
                                                          const torch::Tensor &p_J) const override;
    };
} // namespace torchfea
