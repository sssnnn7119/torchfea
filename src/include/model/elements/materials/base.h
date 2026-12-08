#pragma once

#include "interfaces.h"

#include <torch/types.h>

#include <utility>
#include <variant>

namespace torchfea
{
    using MaterialParameter = std::variant<double, torch::Tensor>;

    class Materials_Base : public Serializable
    {
      public:
        /// Returns P transposed and its derivative with respect to F for each integration point.
        virtual std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(
            const torch::Tensor &p_F, torch::Tensor p_J = {}, torch::Tensor p_Jneg = {},
            torch::Tensor p_invF = {}, torch::Tensor p_I1 = {}) const = 0;
        /// Returns the energy density at each integration point.
        virtual torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F) const = 0;
    };
} // namespace torchfea
