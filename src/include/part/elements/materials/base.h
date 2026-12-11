#pragma once

#include "component.h"

#include <memory>
#include <utility>

namespace torchfea
{
    /// Constitutive model owned by an element block.
    class MaterialsBase : public Component
    {
    public:
        /// Constructs an independent constitutive calculation object retaining its input graphs.
        ///
        /// @param[in] p_device Device on which the material runtime copies are prepared.
        /// @return Prepared material calculation object with independent graph-connected runtime values.
        virtual std::shared_ptr<const MaterialsBase> build_runtime(torch::Device p_device) const = 0;

        /// Evaluates stored energy density at solid integration points.
        ///
        /// @param[in] p_F Deformation gradients [element, quadrature, 3, 3].
        /// @return Stored energy densities [element, quadrature].
        virtual torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F) const = 0;

        /// Evaluates first Piola stress and the optional consistent constitutive tangent.
        ///
        /// @param[in] p_F Deformation gradients [element, quadrature, 3, 3].
        /// @param[in] p_tangent Whether to evaluate the consistent tangent.
        /// @return First Piola stress [e,q,i,J] and optional derivative [e,q,i,J,k,L].
        virtual std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(const torch::Tensor &p_F,
                                                                                 bool p_tangent) const = 0;
    };
}  // namespace torchfea
