#pragma once
#include "model/elements/materials/base.h"

namespace torchfea
{
    /// Computes the compressible Neo-Hookean response.
    class NeoHookean : public BaseMaterial
    {
      public:
        /// Retains shear and bulk moduli for the quadratic volume law.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_kappa Bulk modulus.
        /// @param[in] p_cell_parameters Whether the parameters are indexed by cell.
        NeoHookean(const Tensor &p_mu, const Tensor &p_kappa, bool p_cell_parameters = false);
        /// Computes the Neo-Hookean energy density at each integration point.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @return Strain energy density.
        Tensor strain_energy_density(const Tensor &p_gradient) const;
        /// Computes stress and tangent using optional precomputed kinematic fields.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_determinant Jacobian determinant.
        /// @param[in] p_isochoric_scale Isochoric scale.
        /// @param[in] p_inverse Inverse deformation gradient.
        /// @param[in] p_first_invariant First isochoric invariant.
        /// @return Stress and tangent in the editable element convention.
        std::tuple<Tensor, Tensor> constitutive(const Tensor &p_gradient,
                                                const std::optional<Tensor> &p_determinant,
                                                const std::optional<Tensor> &p_isochoric_scale,
                                                const std::optional<Tensor> &p_inverse,
                                                const std::optional<Tensor> &p_first_invariant) const;

      protected:
        /// Retains the moduli and selects the volumetric energy used by the model.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_kappa Bulk modulus.
        /// @param[in] p_cell_parameters Whether the parameters are indexed by cell.
        /// @param[in] p_logarithmic Whether the volumetric energy is quadratic in log(J).
        NeoHookean(const Tensor &p_mu, const Tensor &p_kappa, bool p_cell_parameters, bool p_logarithmic);

      private:
        /// Evaluates energy and the requested derivatives for a batch of elements.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_parameters Selected shear and bulk modulus fields.
        /// @param[in] p_derivatives Requests first Piola stress.
        /// @param[in] p_tangent Requests the material tangent.
        /// @return Energy density, stress and tangent in the solid integration convention.
        MaterialResponse evaluate_field(const Tensor &p_gradient, at::TensorList p_parameters,
                                        bool p_derivatives, bool p_tangent) const override;

        /// Evaluates isochoric Neo-Hookean and quadratic volumetric terms.
        ///
        /// @param[in] p_gradient Deformation gradients [cell, reference axis, spatial axis].
        /// @param[in] p_mu Shear modulus per cell.
        /// @param[in] p_kappa Bulk modulus per cell.
        /// @param[in] p_derivatives Requests first Piola stress and material tangent.
        /// @param[in] p_tangent Whether to assemble the tangent as well as the residual.
        /// @return Energy density and the requested derivatives with respect to the gradient.
        static MaterialResponse quadratic_response(const Tensor &p_gradient, const Tensor &p_mu,
                                                   const Tensor &p_kappa, bool p_derivatives,
                                                   bool p_tangent = true);
        /// Evaluates the neo-Hookean strain-energy density.
        ///
        /// @param[in] p_gradient Deformation gradient at each integration point.
        /// @param[in] p_mu Shear modulus of the material.
        /// @param[in] p_kappa Bulk modulus of the material.
        /// @param[in] p_logarithmic Whether to use the logarithmic volumetric energy.
        /// @return Neo-Hookean strain-energy density.
        static Tensor energy_kernel(const Tensor &p_gradient, const Tensor &p_mu, const Tensor &p_kappa,
                                    bool p_logarithmic);
        /// Evaluates the neo-Hookean stress and material tangent.
        ///
        /// @param[in] p_gradient Deformation gradient at each integration point.
        /// @param[in] p_mu Shear modulus of the material.
        /// @param[in] p_kappa Bulk modulus of the material.
        /// @param[in] p_logarithmic Whether to use the logarithmic volumetric energy.
        /// @param[in] p_determinant Determinant of the deformation gradient.
        /// @param[in] p_isochoric_scale Volume correction for the isochoric response.
        /// @param[in] p_inverse Whether to apply the inverse mapping.
        /// @param[in] p_first_invariant First invariant of the deformation tensor.
        /// @return Stress and tangent tensors.
        static std::tuple<Tensor, Tensor>
        constitutive_kernel(const Tensor &p_gradient, const Tensor &p_mu, const Tensor &p_kappa,
                            bool p_logarithmic, const std::optional<Tensor> &p_determinant = {},
                            const std::optional<Tensor> &p_isochoric_scale = {},
                            const std::optional<Tensor> &p_inverse = {},
                            const std::optional<Tensor> &p_first_invariant = {});
        bool m_logarithmic;
    };

    /// Uses logarithmic volumetric energy with the Neo-Hookean isochoric response.
    class NeoHookeanLnJ final : public NeoHookean
    {
      public:
        /// Retains shear and bulk moduli for the logarithmic volume law.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_kappa Bulk modulus.
        NeoHookeanLnJ(const Tensor &p_mu, const Tensor &p_kappa);
    };
} // namespace torchfea
