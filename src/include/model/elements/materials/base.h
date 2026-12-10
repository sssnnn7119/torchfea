#pragma once
#include "model/component.h"

namespace torchfea
{
    /// Constitutive model owned by an element block.
    class MaterialsBase : public Component
    {
    public:
        /// @return Independent material parameters for an assembler, retaining their autograd graph.
        virtual std::shared_ptr<const MaterialsBase> build_runtime() const = 0;
        /// @param[in] p_F Deformation gradients [element, quadrature, 3, 3].
        /// @return Stored energy densities [element, quadrature].
        virtual torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F) const = 0;
        /// @param[in] p_F Deformation gradients [element, quadrature, 3, 3].
        /// @param[in] p_tangent Whether to evaluate the consistent tangent.
        /// @return First Piola stress [e,q,i,J] and optional derivative [e,q,i,J,k,L].
        virtual std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(const torch::Tensor &p_F,
                                                                                 bool p_tangent) const = 0;
    };
}  // namespace torchfea
