#pragma once

#include "model/elements/materials/invariant_hyperelastic.h"

namespace torchfea
{
    class ArrudaBoyce : public InvariantHyperelastic
    {
      public:
        /// Initializes the material parameters.
        ArrudaBoyce(MaterialParameter p_mu, MaterialParameter p_N, MaterialParameter p_kappa);
        torch::Tensor m_mu;
        torch::Tensor m_N;
        torch::Tensor m_kappa;

      protected:
        /// Returns energy and its first and second invariant derivatives.
        std::array<torch::Tensor, 10> _energy_derivatives(const torch::Tensor &p_I1bar,
                                                          const torch::Tensor &p_I2bar,
                                                          const torch::Tensor &p_J) const override;
    };
} // namespace torchfea
