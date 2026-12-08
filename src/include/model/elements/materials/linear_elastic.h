#pragma once

#include "model/elements/materials/base.h"

#include <utility>
#include <variant>

namespace torchfea
{
    /// Large-deformation elastic material parameterized by Young's modulus and Poisson's ratio.
    class LinearElastic : public Materials_Base
    {
      public:
        /// Stable Python-compatible name used by model archives.
        static constexpr auto m_archive_name = archive_name(Materials_Base::m_archive_name, "LinearElastic");

        /// Initialize a linear elastic material for large deformation.
        ///
        /// @param[in] p_E Young's modulus in stress units.
        /// @param[in] p_nu Poisson's ratio.
        LinearElastic(std::variant<double, torch::Tensor> p_E, std::variant<double, torch::Tensor> p_nu);
        /// Evaluates energy using invariants computed from F.
        ///
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @return Strain energy per unit reference volume [quadrature point, element].
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F = {}) const override;
        /// Compute the strain energy density for large deformation linear elasticity.
        ///
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @param[in] p_I1 First-invariant argument supplied by the solid element.
        /// @param[in] p_J Volume ratio det(F) at each integration point.
        /// @return Strain energy per unit reference volume [quadrature point, element].
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F, const torch::Tensor &p_I1,
                                               const torch::Tensor &p_J = {}) const;
        /// Constitutive response for the ``Element_3D`` total-Lagrangian form.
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
        /// Young's modulus in stress units.
        torch::Tensor m_E;
        /// Poisson's ratio.
        torch::Tensor m_nu;
        /// First Lamé parameter derived from Young's modulus and Poisson's ratio.
        torch::Tensor m_lambda_;
        /// Shear modulus or Ogden shear coefficients, in stress units.
        torch::Tensor m_mu;

      private:
        /// Broadcast material parameter to [g, e] shape.
        ///
        /// @param[in] p_x Scalar or tensor material parameter.
        /// @param[in] p_F Deformation gradients [quadrature point, element, 3, 3].
        /// @return Parameter values broadcast to [quadrature point, element].
        torch::Tensor _broadcast_param(const torch::Tensor &p_x, const torch::Tensor &p_F) const;
    };
} // namespace torchfea
