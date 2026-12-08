#pragma once

#include "model/elements/materials/invariant_hyperelastic.h"

namespace torchfea
{
    class Yeoh : public InvariantHyperelastic
    {
      public:
        /// Initializes the material parameters.
        Yeoh(MaterialParameter p_c1, MaterialParameter p_c2, MaterialParameter p_c3, MaterialParameter p_kappa);
        torch::Tensor m_c1;
        torch::Tensor m_c2;
        torch::Tensor m_c3;
        torch::Tensor m_kappa;

      protected:
        /// Returns energy and its first and second invariant derivatives.
        std::array<torch::Tensor, 10> _energy_derivatives(const torch::Tensor &p_I1bar,
                                                          const torch::Tensor &p_I2bar,
                                                          const torch::Tensor &p_J) const override;
    };
} // namespace torchfea
