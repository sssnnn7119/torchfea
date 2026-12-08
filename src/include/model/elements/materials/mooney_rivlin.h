#pragma once

#include "model/elements/materials/invariant_hyperelastic.h"

#include <variant>

namespace torchfea
{
    /// Two-invariant Mooney–Rivlin hyperelastic material.
    class MooneyRivlin : public InvariantHyperelastic
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(InvariantHyperelastic::m_archive_name, "MooneyRivlin");

        /// Initializes the material parameters.
        ///
        /// @param[in] p_c10 Coefficient of the first isochoric invariant term.
        /// @param[in] p_c01 Coefficient of the second isochoric invariant term.
        /// @param[in] p_kappa Bulk modulus in stress units.
        MooneyRivlin(std::variant<double, torch::Tensor> p_c10, std::variant<double, torch::Tensor> p_c01,
                     std::variant<double, torch::Tensor> p_kappa);
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Coefficient of the first isochoric invariant term.
        torch::Tensor m_c10;
        /// Coefficient of the second isochoric invariant term.
        torch::Tensor m_c01;
        /// Bulk modulus in stress units.
        torch::Tensor m_kappa;

      protected:
        /// Returns energy and its first and second invariant derivatives.
        ///
        /// @param[in] p_I1bar First invariant of the isochoric right Cauchy–Green tensor.
        /// @param[in] p_I2bar Second invariant of the isochoric right Cauchy–Green tensor.
        /// @param[in] p_J Volume ratio det(F) at each integration point.
        /// @return W, W1, W2, WJ, W11, W12, W22, W1J, W2J and WJJ. Subscripts denote partial derivatives
        ///     with respect to I1bar, I2bar and J.
        std::array<torch::Tensor, 10> _energy_derivatives(const torch::Tensor &p_I1bar,
                                                          const torch::Tensor &p_I2bar,
                                                          const torch::Tensor &p_J) const override;
    };
} // namespace torchfea
