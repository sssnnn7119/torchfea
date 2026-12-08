#pragma once

#include "model/elements/materials/invariant_hyperelastic.h"

namespace torchfea
{
    class Ogden : public InvariantHyperelastic
    {
      public:
        /// Initializes the material parameters.
        Ogden(MaterialParameter p_mu, MaterialParameter p_alpha, MaterialParameter p_kappa);
        using InvariantHyperelastic::strain_energy_density_C3;
        /// Returns the energy density for the supplied deformation gradients.
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F, const torch::Tensor &p_I1,
                                               torch::Tensor p_J = {}) const override;
        /// Returns the transposed first Piola stress and its consistent tangent.
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(
            const torch::Tensor &p_F, torch::Tensor p_J = {}, torch::Tensor p_Jneg = {},
            torch::Tensor p_invF = {}, torch::Tensor p_I1 = {}) const override;
        torch::Tensor m_mu;
        torch::Tensor m_alpha;
        torch::Tensor m_kappa;

      private:
        /// Return eigenvalues of a symmetric 3x3 tensor without a LAPACK call.
        static torch::Tensor _symmetric_eigenvalues_3x3(torch::Tensor p_C);
        /// Normalizes the vector along its last dimension.
        static torch::Tensor _normalize_vector(const torch::Tensor &p_vector);
        /// Return an analytic eigensystem for a symmetric 3x3 tensor.
        static std::pair<torch::Tensor, torch::Tensor> _symmetric_eigensystem_3x3(torch::Tensor p_C);
        /// Computes the spectral quantities used in the Ogden stress and tangent.
        std::array<torch::Tensor, 6> _spectral_quantities(const torch::Tensor &p_F,
                                                          const torch::Tensor &p_J) const;
        /// Assembles the stress and tangent from the spectral decomposition.
        std::pair<torch::Tensor, torch::Tensor> _material_Constitutive_C3_core(
            const torch::Tensor &p_F, const torch::Tensor &p_J, const torch::Tensor &p_invF,
            const torch::Tensor &p_kappa) const;
    };
} // namespace torchfea
