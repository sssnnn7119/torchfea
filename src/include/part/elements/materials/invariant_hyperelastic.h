#pragma once

#include "part/elements/materials/base.h"

namespace torchfea
{
    /// Compressible solids with an isochoric potential depending on I1 and linearly on I2.
    class InvariantHyperelasticRuntime : public MaterialsBaseRuntime
    {
    public:
        torch::Tensor m_kappa; ///< Bulk modulus on the calculation device.

        /// Evaluates the isochoric and volumetric energy.
        /// @param[in] p_F Deformation gradients [element,quadrature,3,3].
        /// @return Energy densities [element,quadrature].
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F) const override;

        /// Differentiates the modified invariants and the determinant analytically.
        /// @param[in] p_F Deformation gradients [element,quadrature,3,3].
        /// @param[in] p_tangent Whether to evaluate the consistent tangent.
        /// @return First Piola stress and optional derivative with respect to F.
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(const torch::Tensor &p_F,
                                                                         bool p_tangent) const override;

    protected:
        /// Scalar volume potential used by this constitutive law.
        enum class Volume
        {
            quadratic,    ///< Squared volume change.
            logarithmic,  ///< Squared logarithm of the volume ratio.
            abaqus_arruda ///< Abaqus eight-chain volumetric term.
        };

        /// Energy and nonzero derivatives with respect to the modified invariants.
        struct Derivatives
        {
            torch::Tensor m_energy; ///< Isochoric energy per reference volume.
            torch::Tensor m_w1;     ///< First derivative with respect to I1.
            torch::Tensor m_w11;    ///< Optional second derivative with respect to I1.
            torch::Tensor m_w2;     ///< Optional constant derivative with respect to I2.
        };

        /// @param[in] p_kappa Bulk modulus field.
        /// @param[in] p_device Calculation device.
        /// @param[in] p_volume Volumetric potential.
        /// @param[in] p_second Whether the potential uses the second invariant.
        InvariantHyperelasticRuntime(const torch::Tensor &p_kappa, torch::Device p_device, Volume p_volume,
                                     bool p_second);

    private:
        Volume m_volume; ///< Volumetric potential.
        bool m_second;     ///< Enables second invariant calculations.

        /// @param[in] p_I1 First modified invariant [element,quadrature].
        /// @param[in] p_I2 Second modified invariant when requested.
        /// @return Isochoric energy and its scalar derivatives.
        virtual Derivatives _derivatives(const torch::Tensor &p_I1, const torch::Tensor &p_I2) const = 0;
    };
}  // namespace torchfea
