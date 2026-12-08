#pragma once

#include "model/elements/materials/invariant_hyperelastic.h"

#include <variant>

namespace torchfea
{
    /// Gent hyperelastic material with limiting chain extensibility.
    class Gent : public InvariantHyperelastic
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(InvariantHyperelastic::m_archive_name, "Gent");

        /// Initializes the material parameters.
        ///
        /// @param[in] p_mu Shear modulus or Ogden shear coefficients, in stress units.
        /// @param[in] p_Jm Limiting value of the first isochoric invariant minus three.
        /// @param[in] p_kappa Bulk modulus in stress units.
        Gent(std::variant<double, torch::Tensor> p_mu, std::variant<double, torch::Tensor> p_Jm,
             std::variant<double, torch::Tensor> p_kappa);
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Shear modulus or Ogden shear coefficients, in stress units.
        torch::Tensor m_mu;
        /// Limiting value of the first isochoric invariant minus three.
        torch::Tensor m_Jm;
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
