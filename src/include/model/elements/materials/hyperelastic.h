#pragma once
#include "model/elements/materials/base.h"

namespace torchfea
{
    /// Computes the compressible Neo-Hookean response.
    class NeoHookean : public Materials_Base
    {
      public:
        /// Returns the material's named constitutive parameters for serialization.
        Fields _serialize() const override { return {{"_mu", this->m_mu}, {"_kappa", this->m_kappa} , {"type", int64_t{1}}}; }

        /// Retains shear and bulk moduli for the quadratic volume law.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_kappa Bulk modulus.
        /// @param[in] p_cell_parameters Whether the parameters are indexed by cell.
        NeoHookean(const Tensor &p_mu, const Tensor &p_kappa, bool p_cell_parameters = false);
        /// Computes the Neo-Hookean energy density at each integration point.
        /// @param[in] p_F Deformation gradients in quadrature and cell order.
        /// @return Strain energy density.
        Tensor strain_energy_density_C3(const Tensor &p_F) const;
        /// Computes stress and tangent using optional precomputed kinematic fields.
        /// @param[in] p_F Deformation gradients in quadrature and cell order.
        /// @param[in] p_J Jacobian determinant.
        /// @param[in] p_Jneg Isochoric scale.
        /// @param[in] p_invF Inverse deformation gradient.
        /// @param[in] p_I1 First isochoric invariant.
        /// @return Stress and tangent in the editable element convention.
        std::tuple<Tensor, Tensor> material_Constitutive_C3(const Tensor &p_F,
                                                const std::optional<Tensor> &p_J,
                                                const std::optional<Tensor> &p_Jneg,
                                                const std::optional<Tensor> &p_invF,
                                                const std::optional<Tensor> &p_I1) const;

      protected:
        /// Retains the moduli and selects the volumetric energy used by the model.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_kappa Bulk modulus.
        /// @param[in] p_cell_parameters Whether the parameters are indexed by cell.
        /// @param[in] p_logarithmic Whether the volumetric energy is quadratic in log(J).
        NeoHookean(const Tensor &p_mu, const Tensor &p_kappa, bool p_cell_parameters, bool p_logarithmic);

      protected:
        Tensor m_mu;
        Tensor m_kappa;
        /// Collects the concrete material's parameters in constitutive argument order.
        std::vector<Tensor> _parameter_tensors() const override { return {this->m_mu, this->m_kappa}; }

      private:
        bool m_logarithmic;

        /// Evaluates energy and the requested derivatives for a batch of elements.
        /// @param[in] p_F Deformation gradients in quadrature and cell order.
        /// @param[in] p_parameters Selected shear and bulk modulus fields.
        /// @param[in] p_derivatives Requests first Piola stress.
        /// @param[in] p_tangent Requests the material tangent.
        /// @return Energy density, stress and tangent in the solid integration convention.
        MaterialResponse evaluate_field(const Tensor &p_F, at::TensorList p_parameters,
                                        bool p_derivatives, bool p_tangent) const override;

        /// Evaluates the neo-Hookean strain-energy density.
        ///
        /// @param[in] p_F Deformation gradient at each integration point.
        /// @param[in] p_mu Shear modulus of the material.
        /// @param[in] p_kappa Bulk modulus of the material.
        /// @param[in] p_logarithmic Whether to use the logarithmic volumetric energy.
        /// @return Neo-Hookean strain-energy density.
        static Tensor energy_kernel(const Tensor &p_F, const Tensor &p_mu, const Tensor &p_kappa,
                                    bool p_logarithmic);
        /// Evaluates the neo-Hookean stress and material tangent.
        ///
        /// @param[in] p_F Deformation gradient at each integration point.
        /// @param[in] p_mu Shear modulus of the material.
        /// @param[in] p_kappa Bulk modulus of the material.
        /// @param[in] p_logarithmic Whether to use the logarithmic volumetric energy.
        /// @param[in] p_J Determinant of the deformation gradient.
        /// @param[in] p_Jneg Volume correction for the isochoric response.
        /// @param[in] p_invF Whether to apply the inverse mapping.
        /// @param[in] p_I1 First invariant of the deformation tensor.
        /// @return Stress and tangent tensors.
        static std::tuple<Tensor, Tensor>
        constitutive_kernel(const Tensor &p_F, const Tensor &p_mu, const Tensor &p_kappa,
                            bool p_logarithmic, const std::optional<Tensor> &p_J = {},
                            const std::optional<Tensor> &p_Jneg = {},
                            const std::optional<Tensor> &p_invF = {},
                            const std::optional<Tensor> &p_I1 = {});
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

    enum class IsotropicLaw
    {
        MooneyRivlin,
        Yeoh,
        Gent,
        ArrudaBoyce,
        Ogden
    };

    /// Exposes the energy and constitutive response shared by isotropic hyperelastic laws.
    class _InvariantHyperelastic : public Materials_Base
    {
      public:
        /// Computes strain energy density at each integration point.
        /// @param[in] p_F Deformation gradients [quadrature, cell, spatial, reference].
        /// @param[in] p_J Optional determinant of the deformation gradients.
        /// @return One energy density per quadrature point and cell.
        Tensor strain_energy_density_C3(const Tensor &p_F,
                                     const std::optional<Tensor> &p_J = {}) const;
        /// Computes transposed first Piola stress and its consistent tangent.
        /// @param[in] p_F Deformation gradients in quadrature and cell order.
        /// @param[in] p_J Optional determinant of the deformation gradients.
        /// @param[in] p_invF Optional inverse deformation gradients.
        /// @return Stress and tangent in the editable element convention.
        std::tuple<Tensor, Tensor> material_Constitutive_C3(const Tensor &p_F,
                                                const std::optional<Tensor> &p_J = {},
                                                const std::optional<Tensor> &p_invF = {}) const;

      protected:
        using Materials_Base::Materials_Base;
        /// Computes the energy using the parameters selected for this batch.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_F Deformation gradients in quadrature and cell order.
        /// @param[in] p_J Optional deformation determinants.
        /// @return One energy density per quadrature point and cell.
        virtual Tensor energy_field(at::TensorList p_parameters, const Tensor &p_F,
                                    const std::optional<Tensor> &p_J) const;
        /// Computes the constitutive fields using the parameters selected for this batch.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_F Deformation gradients in quadrature and cell order.
        /// @param[in] p_J Optional deformation determinants.
        /// @param[in] p_invF Optional inverse deformation gradients.
        /// @return Transposed first Piola stress and its consistent tangent.
        virtual std::tuple<Tensor, Tensor>
        constitutive_field(at::TensorList p_parameters, const Tensor &p_F,
                           const std::optional<Tensor> &p_J,
                           const std::optional<Tensor> &p_invF) const;

      private:
        /// Adapts the constitutive fields to the numerical solid integration convention.
        /// @param[in] p_F Deformation gradients in quadrature and cell order.
        /// @param[in] p_parameters Constitutive parameters selected for the batch.
        /// @param[in] p_derivatives Requests the first Piola stress.
        /// @param[in] p_tangent Requests the material tangent.
        /// @return Energy density, stress and tangent.
        MaterialResponse evaluate_field(const Tensor &p_F, at::TensorList p_parameters,
                                        bool p_derivatives, bool p_tangent) const override;

      protected:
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
        virtual InvariantDerivatives _energy_derivatives(at::TensorList p_parameters, const Tensor &p_first,
                                                           const Tensor &p_second,
                                                           const Tensor &p_volume) const;
    };

    class MooneyRivlin final : public _InvariantHyperelastic
    {
      public:
        /// Returns the material's named constitutive parameters for serialization.
        Fields _serialize() const override { return {{"c10", this->m_c10}, {"c01", this->m_c01}, {"kappa", this->m_kappa}}; }

        /// Retains the MooneyRivlin parameters.
        /// @param[in] p_c10 First modified-invariant coefficient.
        /// @param[in] p_c01 Second modified-invariant coefficient.
        /// @param[in] p_kappa Bulk modulus.
        MooneyRivlin(const Tensor &p_c10, const Tensor &p_c01, const Tensor &p_kappa);

      protected:
        Tensor m_c10;
        Tensor m_c01;
        Tensor m_kappa;
        /// Collects the concrete material's parameters in constitutive argument order.
        std::vector<Tensor> _parameter_tensors() const override { return {this->m_c10, this->m_c01, this->m_kappa}; }

      private:
        /// Computes the energy and its first and second invariant derivatives.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_first First modified invariant.
        /// @param[in] p_second Second modified invariant.
        /// @param[in] p_volume Deformation determinant.
        /// @return Energy and derivatives with respect to the invariants and volume.
        InvariantDerivatives _energy_derivatives(at::TensorList p_parameters, const Tensor &p_first,
                                                   const Tensor &p_second,
                                                   const Tensor &p_volume) const override;
    };

    class Yeoh final : public _InvariantHyperelastic
    {
      public:
        /// Returns the material's named constitutive parameters for serialization.
        Fields _serialize() const override { return {{"c1", this->m_c1}, {"c2", this->m_c2}, {"c3", this->m_c3}, {"kappa", this->m_kappa}}; }

        /// Retains the Yeoh parameters.
        /// @param[in] p_c1 Linear invariant coefficient.
        /// @param[in] p_c2 Quadratic invariant coefficient.
        /// @param[in] p_c3 Cubic invariant coefficient.
        /// @param[in] p_kappa Bulk modulus.
        Yeoh(const Tensor &p_c1, const Tensor &p_c2, const Tensor &p_c3, const Tensor &p_kappa);

      protected:
        Tensor m_c1;
        Tensor m_c2;
        Tensor m_c3;
        Tensor m_kappa;
        /// Collects the concrete material's parameters in constitutive argument order.
        std::vector<Tensor> _parameter_tensors() const override { return {this->m_c1, this->m_c2, this->m_c3, this->m_kappa}; }

      private:
        /// Computes the energy and its first and second invariant derivatives.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_first First modified invariant.
        /// @param[in] p_second Second modified invariant.
        /// @param[in] p_volume Deformation determinant.
        /// @return Energy and derivatives with respect to the invariants and volume.
        InvariantDerivatives _energy_derivatives(at::TensorList p_parameters, const Tensor &p_first,
                                                   const Tensor &p_second,
                                                   const Tensor &p_volume) const override;
    };

    class Gent final : public _InvariantHyperelastic
    {
      public:
        /// Returns the material's named constitutive parameters for serialization.
        Fields _serialize() const override { return {{"mu", this->m_mu}, {"Jm", this->m_Jm}, {"kappa", this->m_kappa}}; }

        /// Retains the Gent parameters.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_limit Limiting modified first invariant.
        /// @param[in] p_kappa Bulk modulus.
        Gent(const Tensor &p_mu, const Tensor &p_limit, const Tensor &p_kappa);

      protected:
        Tensor m_mu;
        Tensor m_Jm;
        Tensor m_kappa;
        /// Collects the concrete material's parameters in constitutive argument order.
        std::vector<Tensor> _parameter_tensors() const override { return {this->m_mu, this->m_Jm, this->m_kappa}; }

      private:
        /// Computes the energy and its first and second invariant derivatives.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_first First modified invariant.
        /// @param[in] p_second Second modified invariant.
        /// @param[in] p_volume Deformation determinant.
        /// @return Energy and derivatives with respect to the invariants and volume.
        InvariantDerivatives _energy_derivatives(at::TensorList p_parameters, const Tensor &p_first,
                                                   const Tensor &p_second,
                                                   const Tensor &p_volume) const override;
    };

    class ArrudaBoyce final : public _InvariantHyperelastic
    {
      public:
        /// Returns the material's named constitutive parameters for serialization.
        Fields _serialize() const override { return {{"mu", this->m_mu}, {"N", this->m_N}, {"kappa", this->m_kappa}}; }

        /// Retains the ArrudaBoyce parameters.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_chain_segments Number of chain segments.
        /// @param[in] p_kappa Bulk modulus.
        ArrudaBoyce(const Tensor &p_mu, const Tensor &p_chain_segments, const Tensor &p_kappa);

      protected:
        Tensor m_mu;
        Tensor m_N;
        Tensor m_kappa;
        /// Collects the concrete material's parameters in constitutive argument order.
        std::vector<Tensor> _parameter_tensors() const override { return {this->m_mu, this->m_N, this->m_kappa}; }

      private:
        /// Computes the energy and its first and second invariant derivatives.
        /// @param[in] p_parameters Constitutive parameters.
        /// @param[in] p_first First modified invariant.
        /// @param[in] p_second Second modified invariant.
        /// @param[in] p_volume Deformation determinant.
        /// @return Energy and derivatives with respect to the invariants and volume.
        InvariantDerivatives _energy_derivatives(at::TensorList p_parameters, const Tensor &p_first,
                                                   const Tensor &p_second,
                                                   const Tensor &p_volume) const override;
    };

    /// Evaluates an isotropic law in principal stretches.
    class Ogden final : public _InvariantHyperelastic
    {
      public:
        /// Returns the material's named constitutive parameters for serialization.
        Fields _serialize() const override { return {{"mu", this->m_mu}, {"alpha", this->m_alpha}, {"kappa", this->m_kappa}}; }

        /// Retains the Ogden parameters.
        /// @param[in] p_mu Vector of shear coefficients.
        /// @param[in] p_alpha Vector of principal-stretch exponents.
        /// @param[in] p_kappa Bulk modulus.
        Ogden(const Tensor &p_mu, const Tensor &p_alpha, const Tensor &p_kappa);

      protected:
        Tensor m_mu;
        Tensor m_alpha;
        Tensor m_kappa;
        /// Collects the concrete material's parameters in constitutive argument order.
        std::vector<Tensor> _parameter_tensors() const override { return {this->m_mu, this->m_alpha, this->m_kappa}; }

      private:
        /// Computes energy from principal stretches.
        /// @param[in] p_parameters Ogden coefficients and exponents with bulk modulus.
        /// @param[in] p_F Deformation gradients in quadrature and cell order.
        /// @param[in] p_J Optional deformation determinants.
        /// @return One energy density per quadrature point and cell.
        Tensor energy_field(at::TensorList p_parameters, const Tensor &p_F,
                            const std::optional<Tensor> &p_J) const override;
        /// Computes the spectral stress and consistent material tangent.
        /// @param[in] p_parameters Ogden coefficients and exponents with bulk modulus.
        /// @param[in] p_F Deformation gradients in quadrature and cell order.
        /// @param[in] p_J Optional deformation determinants.
        /// @param[in] p_invF Optional inverse deformation gradients.
        /// @return Transposed first Piola stress and material tangent.
        std::tuple<Tensor, Tensor> constitutive_field(at::TensorList p_parameters, const Tensor &p_F,
                                                      const std::optional<Tensor> &p_J,
                                                      const std::optional<Tensor> &p_invF) const override;
        /// Identifies spectral coefficients shared by the material.
        /// @param[in] p_index Position in constitutive argument order.
        /// @return Whether the parameter contains one entry per Ogden term.
        bool coefficient_list(size_t p_index) const override;
    };

    /// Constructs the isotropic material selected by an existing tensor operator.
    /// @param[in] p_law Constitutive law in the public operator enumeration.
    /// @param[in] p_parameters Parameters in constitutive argument order.
    /// @return An owned material ready for constitutive evaluation.
    std::unique_ptr<_InvariantHyperelastic> make_isotropic_material(IsotropicLaw p_law,
                                                               at::TensorList p_parameters);
} // namespace torchfea
