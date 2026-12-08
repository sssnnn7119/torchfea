#pragma once

#include "model/elements/materials/base.h"

#include <array>
#include <utility>
#include <variant>

namespace torchfea
{
    // Python _InvariantHyperelastic starts with a reserved C++ identifier.
    /// Constitutive base for energies expressed in isochoric invariants and the volume ratio.
    class InvariantHyperelastic : public Materials_Base
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(Materials_Base::m_archive_name, "_InvariantHyperelastic");

        /// Python constitutive model type code.
        static constexpr int m_type = 1;
        /// Evaluates energy using invariants computed from F.
        ///
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @return Strain energy per unit reference volume [quadrature point, element].
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F = {}) const override;
        /// Returns the energy density for the supplied deformation gradients.
        ///
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @param[in] p_I1 First-invariant argument supplied by the solid element.
        /// @param[in] p_J Volume ratio det(F) at each integration point.
        /// @return Strain energy per unit reference volume [quadrature point, element].
        virtual torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F, const torch::Tensor &p_I1,
                                                       torch::Tensor p_J = {}) const;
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

      protected:
        /// Preserves tensor parameters and converts scalars to the default dtype.
        ///
        /// @param[in] p_value Material coefficient supplied as a scalar or differentiable tensor.
        /// @return The supplied tensor handle or a one-element tensor in the default floating dtype.
        static torch::Tensor _as_parameter(std::variant<double, torch::Tensor> p_value);
        /// Broadcast a scalar, Gaussian-wise, or element-wise parameter.
        ///
        /// @param[in] p_value Material coefficient supplied as a scalar or differentiable tensor.
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @return Parameter values broadcast to [quadrature point, element].
        static torch::Tensor _parameter_field(torch::Tensor p_value, const torch::Tensor &p_F);
        /// Return W and its first/second invariant derivatives.
        ///
        /// @param[in] p_I1bar First invariant of the isochoric right Cauchy–Green tensor.
        /// @param[in] p_I2bar Second invariant of the isochoric right Cauchy–Green tensor.
        /// @param[in] p_J Volume ratio det(F) at each integration point.
        /// @return W, W1, W2, WJ, W11, W12, W22, W1J, W2J and WJJ. Subscripts denote partial derivatives
        ///     with respect to I1bar, I2bar and J.
        virtual std::array<torch::Tensor, 10> _energy_derivatives(const torch::Tensor &p_I1bar,
                                                                  const torch::Tensor &p_I2bar,
                                                                  const torch::Tensor &p_J) const;
    };
} // namespace torchfea
