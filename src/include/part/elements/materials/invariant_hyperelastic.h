#pragma once

#include "part/elements/materials/base.h"

namespace torchfea
{
    /// Shared constitutive laws for isotropic invariant-based materials.
    class InvariantHyperelastic : public MaterialsBase
    {
    public:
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

        /// @return Independent copy of the prepared bulk modulus on the current device.
        torch::Tensor get_kappa() const { return this->m_kappa.clone(); }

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
        Volume m_volume_type = Volume::quadratic; ///< Volumetric law.
        bool m_second = false;                    ///< Whether the second invariant is used.
        torch::Tensor m_kappa;                    ///< Bulk modulus on the calculation device.

        /// @param[in] p_I1 First modified invariant [element,quadrature].
        /// @param[in] p_I2 Second modified invariant when requested.
        /// @return Isochoric energy and its scalar derivatives.
        virtual InvariantHyperelastic::Derivatives _derivatives(const torch::Tensor &p_I1,
                                                                const torch::Tensor &p_I2) const = 0;
    };
} // namespace torchfea
