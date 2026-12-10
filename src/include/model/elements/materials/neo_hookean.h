#pragma once

#include "model/elements/materials/base.h"

#include <utility>
#include <variant>

namespace torchfea
{
    /// Compressible neo-Hookean solid parameterized by shear and bulk moduli.
    class NeoHookean : public MaterialsBase
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(MaterialsBase::m_archive_name, "NeoHookean");

        /// Initializes the material parameters.
        ///
        /// @param[in] p_mu Shear modulus or Ogden shear coefficients, in stress units.
        /// @param[in] p_kappa Bulk modulus in stress units.
        NeoHookean(std::variant<double, torch::Tensor> p_mu, std::variant<double, torch::Tensor> p_kappa);
        /// Accesses the material parameter.
        ///
        /// @return The stored shear modulus tensor.
        torch::Tensor get_mu() const;
        /// Accesses the material parameter.
        ///
        /// @param[in] p_value Shear modulus or Ogden shear coefficients, in stress units.
        void set_mu(std::variant<double, torch::Tensor> p_value);
        /// Accesses the material parameter.
        ///
        /// @return The stored bulk modulus tensor.
        torch::Tensor get_kappa() const;
        /// Accesses the material parameter.
        ///
        /// @param[in] p_value Bulk modulus in stress units.
        void set_kappa(std::variant<double, torch::Tensor> p_value);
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
        /// Detaches this object's tensor attributes for the solver cleanup traversal.
        ///
        /// @param[in,out] p_graph Traversal retaining object identities and shared storage.
        void detach_tensor_attributes(detail::TensorGraph &p_graph) override;

        /// Python constitutive model type code.
        int m_type;

      private:
        /// Shear modulus or Ogden shear coefficients, in stress units.
        torch::Tensor m_mu;
        /// Bulk modulus in stress units.
        torch::Tensor m_kappa;
    };
} // namespace torchfea
