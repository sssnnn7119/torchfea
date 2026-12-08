#pragma once

#include "model/elements/materials/invariant_hyperelastic.h"

#include <utility>
#include <variant>

namespace torchfea
{
    /// Ogden hyperelastic material based on principal stretches.
    class Ogden : public InvariantHyperelastic
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(InvariantHyperelastic::m_archive_name, "Ogden");

        /// Initializes the material parameters.
        ///
        /// @param[in] p_mu Shear modulus or Ogden shear coefficients, in stress units.
        /// @param[in] p_alpha Dimensionless Ogden exponents paired with the shear coefficients.
        /// @param[in] p_kappa Bulk modulus in stress units.
        Ogden(std::variant<double, torch::Tensor> p_mu, std::variant<double, torch::Tensor> p_alpha,
              std::variant<double, torch::Tensor> p_kappa);
        using InvariantHyperelastic::strain_energy_density_C3;
        /// Returns the energy density for the supplied deformation gradients.
        ///
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @param[in] p_I1 First-invariant argument supplied by the solid element.
        /// @param[in] p_J Volume ratio det(F) at each integration point.
        /// @return Strain energy per unit reference volume [quadrature point, element].
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F, const torch::Tensor &p_I1,
                                               torch::Tensor p_J = {}) const override;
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
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Shear modulus or Ogden shear coefficients, in stress units.
        torch::Tensor m_mu;
        /// Dimensionless Ogden exponents paired with the shear coefficients.
        torch::Tensor m_alpha;
        /// Bulk modulus in stress units.
        torch::Tensor m_kappa;

      private:
        /// Return eigenvalues of a symmetric 3x3 tensor without a LAPACK call.
        ///
        /// @param[in] p_C Symmetric matrices with trailing axes [3, 3].
        /// @return Three eigenvalues per input matrix.
        static torch::Tensor _symmetric_eigenvalues_3x3(torch::Tensor p_C);
        /// Normalizes the vector along its last dimension.
        ///
        /// @param[in] p_vector Vector components along the last tensor axis.
        /// @return Input vectors scaled to unit length with a lower bound on the divisor.
        static torch::Tensor _normalize_vector(const torch::Tensor &p_vector);
        /// Return an analytic eigensystem for a symmetric 3x3 tensor.
        ///
        /// @param[in] p_C Symmetric matrices with trailing axes [3, 3].
        /// @return Eigenvalues and a matrix of corresponding eigenvectors in columns.
        static std::pair<torch::Tensor, torch::Tensor> _symmetric_eigensystem_3x3(torch::Tensor p_C);
        /// Computes the spectral quantities used in the Ogden stress and tangent.
        ///
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @param[in] p_J Volume ratio det(F) at each integration point.
        /// @return Right Cauchy–Green tensor C, eigenvalues, eigenvectors, stretch_power_sum, isochoric
        ///     factors q and spectral tensors H.
        std::array<torch::Tensor, 6> _spectral_quantities(const torch::Tensor &p_F,
                                                          const torch::Tensor &p_J) const;
        /// Assembles the stress and tangent from the spectral decomposition.
        ///
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @param[in] p_J Volume ratio det(F) at each integration point.
        /// @param[in] p_invF Inverse deformation gradients with the same axes as p_F.
        /// @param[in] p_kappa Bulk modulus in stress units.
        /// @return Transposed first Piola stress s and its consistent material tangent C.
        std::pair<torch::Tensor, torch::Tensor> _material_Constitutive_C3_core(
            const torch::Tensor &p_F, const torch::Tensor &p_J, const torch::Tensor &p_invF,
            const torch::Tensor &p_kappa) const;
    };
} // namespace torchfea
