#pragma once

#include "interfaces.h"

#include <torch/types.h>

#include <utility>
#include <variant>

namespace torchfea
{

    /// Constitutive interface for strain energy, stress and tangent evaluation.
    class Materials_Base : public Serializable
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(Serializable::m_archive_name, "Materials_Base");

        /// Returns P transposed and its derivative with respect to F for each integration point.
        ///
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @param[in] p_J Volume ratio det(F) at each integration point.
        /// @param[in] p_Jneg Precomputed isochoric factor J raised to the power -2/3.
        /// @param[in] p_invF Inverse deformation gradients with the same axes as p_F.
        /// @param[in] p_I1 First-invariant argument supplied by the solid element.
        /// @return Transposed first Piola stress s and its consistent material tangent C at each
        ///     integration point.
        virtual std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(
            const torch::Tensor &p_F, torch::Tensor p_J = {}, torch::Tensor p_Jneg = {},
            torch::Tensor p_invF = {}, torch::Tensor p_I1 = {}) const = 0;
        /// Returns the energy density at each integration point.
        ///
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @return Strain energy per unit reference volume [quadrature point, element].
        virtual torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F) const = 0;
    };
} // namespace torchfea
