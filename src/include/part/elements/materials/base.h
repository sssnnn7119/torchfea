#pragma once

#include "component.h"

#include <memory>
#include <utility>

namespace torchfea
{
    /// Constitutive calculations independent of material definitions and input records.
    class MaterialsBaseRuntime : public ComponentRuntime
    {
    public:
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

    /// Constitutive inputs preparing independent calculation runtimes for element blocks.
    class MaterialsBase : public Component
    {
    public:
        /// Prepares a standalone constitutive runtime retaining the source parameter graphs.
        ///
        /// @param[in] p_device Device on which runtime copies are prepared.
        /// @return Independent read-only constitutive calculations owning their prepared tensors.
        virtual std::shared_ptr<const MaterialsBaseRuntime> build_runtime(torch::Device p_device) const = 0;
    };
}  // namespace torchfea
