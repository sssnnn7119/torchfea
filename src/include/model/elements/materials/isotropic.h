#pragma once
#include "model/elements/materials/base.h"

namespace torchfea
{
    enum class IsotropicLaw
    {
        MooneyRivlin,
        Yeoh,
        Gent,
        ArrudaBoyce,
        Ogden
    };

    /// Exposes the energy and constitutive response shared by isotropic hyperelastic laws.
    class IsotropicMaterial : public BaseMaterial
    {
      public:
        /// Computes strain energy density at each integration point.
        /// @param[in] p_gradient Deformation gradients [quadrature, cell, spatial, reference].
        /// @param[in] p_determinant Optional determinant of the deformation gradients.
        /// @return One energy density per quadrature point and cell.
        Tensor strain_energy_density(const Tensor &p_gradient,
                                     const std::optional<Tensor> &p_determinant = {}) const;
        /// Computes transposed first Piola stress and its consistent tangent.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_determinant Optional determinant of the deformation gradients.
        /// @param[in] p_inverse Optional inverse deformation gradients.
        /// @return Stress and tangent in the editable element convention.
        std::tuple<Tensor, Tensor> constitutive(const Tensor &p_gradient,
                                                const std::optional<Tensor> &p_determinant = {},
                                                const std::optional<Tensor> &p_inverse = {}) const;

      protected:
        using BaseMaterial::BaseMaterial;
        /// Computes the energy using the parameters selected for this batch.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_determinant Optional deformation determinants.
        /// @return One energy density per quadrature point and cell.
        virtual Tensor energy_field(at::TensorList p_parameters, const Tensor &p_gradient,
                                    const std::optional<Tensor> &p_determinant) const = 0;
        /// Computes the constitutive fields using the parameters selected for this batch.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_determinant Optional deformation determinants.
        /// @param[in] p_inverse Optional inverse deformation gradients.
        /// @return Transposed first Piola stress and its consistent tangent.
        virtual std::tuple<Tensor, Tensor>
        constitutive_field(at::TensorList p_parameters, const Tensor &p_gradient,
                           const std::optional<Tensor> &p_determinant,
                           const std::optional<Tensor> &p_inverse) const = 0;

      private:
        /// Adapts the constitutive fields to the numerical solid integration convention.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_parameters Constitutive parameters selected for the batch.
        /// @param[in] p_derivatives Requests the first Piola stress.
        /// @param[in] p_tangent Requests the material tangent.
        /// @return Energy density, stress and tangent.
        MaterialResponse evaluate_field(const Tensor &p_gradient, at::TensorList p_parameters,
                                        bool p_derivatives, bool p_tangent) const override;
    };

    /// Applies the chain rule for laws expressed in the modified invariants and volume.
    class InvariantHyperelastic : public IsotropicMaterial
    {
      protected:
        using IsotropicMaterial::IsotropicMaterial;
        struct InvariantDerivatives
        {
            Tensor m_energy;
            Tensor m_first, m_second, m_volume;
            Tensor m_first_first, m_first_second, m_second_second, m_first_volume, m_second_volume,
                m_volume_volume;
        };
        /// Returns energy and its first and second invariant derivatives for the concrete law.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_first First modified invariant.
        /// @param[in] p_second Second modified invariant.
        /// @param[in] p_volume Deformation determinant.
        /// @return Energy and derivatives with respect to the invariants and volume.
        virtual InvariantDerivatives invariant_derivatives(at::TensorList p_parameters, const Tensor &p_first,
                                                           const Tensor &p_second,
                                                           const Tensor &p_volume) const = 0;

      private:
        /// Maps the deformation field to the scalar strain energy density of the selected invariant law.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_determinant Optional deformation determinants.
        /// @return Element energy density at each integration point.
        Tensor energy_field(at::TensorList p_parameters, const Tensor &p_gradient,
                            const std::optional<Tensor> &p_determinant) const override;
        /// Transforms the invariant derivatives into stress and consistent material tangent.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_determinant Optional deformation determinants.
        /// @param[in] p_inverse Optional inverse deformation gradients.
        /// @return Transposed first Piola stress and material tangent.
        std::tuple<Tensor, Tensor> constitutive_field(at::TensorList p_parameters, const Tensor &p_gradient,
                                                      const std::optional<Tensor> &p_determinant,
                                                      const std::optional<Tensor> &p_inverse) const override;
    };

    class MooneyRivlin final : public InvariantHyperelastic
    {
      public:
        /// Retains the MooneyRivlin parameters.
        /// @param[in] p_c10 First modified-invariant coefficient.
        /// @param[in] p_c01 Second modified-invariant coefficient.
        /// @param[in] p_kappa Bulk modulus.
        MooneyRivlin(const Tensor &p_c10, const Tensor &p_c01, const Tensor &p_kappa);

      private:
        /// Computes the energy and its first and second invariant derivatives.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_first First modified invariant.
        /// @param[in] p_second Second modified invariant.
        /// @param[in] p_volume Deformation determinant.
        /// @return Energy and derivatives with respect to the invariants and volume.
        InvariantDerivatives invariant_derivatives(at::TensorList p_parameters, const Tensor &p_first,
                                                   const Tensor &p_second,
                                                   const Tensor &p_volume) const override;
    };

    class Yeoh final : public InvariantHyperelastic
    {
      public:
        /// Retains the Yeoh parameters.
        /// @param[in] p_c1 Linear invariant coefficient.
        /// @param[in] p_c2 Quadratic invariant coefficient.
        /// @param[in] p_c3 Cubic invariant coefficient.
        /// @param[in] p_kappa Bulk modulus.
        Yeoh(const Tensor &p_c1, const Tensor &p_c2, const Tensor &p_c3, const Tensor &p_kappa);

      private:
        /// Computes the energy and its first and second invariant derivatives.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_first First modified invariant.
        /// @param[in] p_second Second modified invariant.
        /// @param[in] p_volume Deformation determinant.
        /// @return Energy and derivatives with respect to the invariants and volume.
        InvariantDerivatives invariant_derivatives(at::TensorList p_parameters, const Tensor &p_first,
                                                   const Tensor &p_second,
                                                   const Tensor &p_volume) const override;
    };

    class Gent final : public InvariantHyperelastic
    {
      public:
        /// Retains the Gent parameters.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_limit Limiting modified first invariant.
        /// @param[in] p_kappa Bulk modulus.
        Gent(const Tensor &p_mu, const Tensor &p_limit, const Tensor &p_kappa);

      private:
        /// Computes the energy and its first and second invariant derivatives.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_first First modified invariant.
        /// @param[in] p_second Second modified invariant.
        /// @param[in] p_volume Deformation determinant.
        /// @return Energy and derivatives with respect to the invariants and volume.
        InvariantDerivatives invariant_derivatives(at::TensorList p_parameters, const Tensor &p_first,
                                                   const Tensor &p_second,
                                                   const Tensor &p_volume) const override;
    };

    class ArrudaBoyce final : public InvariantHyperelastic
    {
      public:
        /// Retains the ArrudaBoyce parameters.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_chain_segments Number of chain segments.
        /// @param[in] p_kappa Bulk modulus.
        ArrudaBoyce(const Tensor &p_mu, const Tensor &p_chain_segments, const Tensor &p_kappa);

      private:
        /// Computes the energy and its first and second invariant derivatives.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_first First modified invariant.
        /// @param[in] p_second Second modified invariant.
        /// @param[in] p_volume Deformation determinant.
        /// @return Energy and derivatives with respect to the invariants and volume.
        InvariantDerivatives invariant_derivatives(at::TensorList p_parameters, const Tensor &p_first,
                                                   const Tensor &p_second,
                                                   const Tensor &p_volume) const override;
    };

    /// Evaluates an isotropic law in principal stretches.
    class Ogden final : public IsotropicMaterial
    {
      public:
        /// Retains the Ogden parameters.
        /// @param[in] p_mu Vector of shear coefficients.
        /// @param[in] p_alpha Vector of principal-stretch exponents.
        /// @param[in] p_kappa Bulk modulus.
        Ogden(const Tensor &p_mu, const Tensor &p_alpha, const Tensor &p_kappa);

      private:
        /// Computes energy from principal stretches.
        /// @param[in] p_parameters Ogden coefficients and exponents with bulk modulus.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_determinant Optional deformation determinants.
        /// @return One energy density per quadrature point and cell.
        Tensor energy_field(at::TensorList p_parameters, const Tensor &p_gradient,
                            const std::optional<Tensor> &p_determinant) const override;
        /// Computes the spectral stress and consistent material tangent.
        /// @param[in] p_parameters Ogden coefficients and exponents with bulk modulus.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_determinant Optional deformation determinants.
        /// @param[in] p_inverse Optional inverse deformation gradients.
        /// @return Transposed first Piola stress and material tangent.
        std::tuple<Tensor, Tensor> constitutive_field(at::TensorList p_parameters, const Tensor &p_gradient,
                                                      const std::optional<Tensor> &p_determinant,
                                                      const std::optional<Tensor> &p_inverse) const override;
        /// Identifies spectral coefficients shared by the material.
        /// @param[in] p_index Position in constitutive argument order.
        /// @return Whether the parameter contains one entry per Ogden term.
        bool coefficient_list(size_t p_index) const override;
    };

    /// Constructs the isotropic material selected by an existing tensor operator.
    /// @param[in] p_law Constitutive law in the public operator enumeration.
    /// @param[in] p_parameters Parameters in constitutive argument order.
    /// @return An owned material ready for constitutive evaluation.
    std::unique_ptr<IsotropicMaterial> make_isotropic_material(IsotropicLaw p_law,
                                                               at::TensorList p_parameters);
} // namespace torchfea
