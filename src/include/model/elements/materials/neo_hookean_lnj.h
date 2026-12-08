#pragma once

#include "model/elements/materials/neo_hookean.h"

namespace torchfea
{
    /// Compressible neo-Hookean material with logarithmic volumetric energy.
    class NeoHookeanLnJ : public NeoHookean
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(NeoHookean::m_archive_name, "NeoHookeanLnJ");

        using NeoHookean::NeoHookean;
        /// Returns the energy density for the supplied deformation gradients.
        ///
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @return Strain energy per unit reference volume [quadrature point, element].
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F = {}) const override;
        /// Returns the transposed first Piola stress and its consistent tangent.
        ///
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @param[in] p_J Volume ratio det(F) at each integration point.
        /// @param[in] p_Jneg Precomputed isochoric factor J raised to the power -2/3.
        /// @param[in] p_invF Inverse deformation gradients with the same axes as p_F.
        /// @param[in] p_I1 First-invariant argument supplied by the solid element.
        /// @return Transposed first Piola stress s and its consistent material tangent C at each
        ///     integration point.
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(
            const torch::Tensor &p_F, torch::Tensor p_J = {}, torch::Tensor p_Jneg = {},
            torch::Tensor p_invF = {}, torch::Tensor p_I1 = {}) const override;
    };
} // namespace torchfea
