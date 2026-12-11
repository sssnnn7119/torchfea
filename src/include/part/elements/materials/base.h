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
    };

    /// Common update operation for material models with device-local constitutive runtimes.
    /// @tparam D Material definition.
    /// @tparam P Tensor-valued material parameters.
    /// @tparam R Constitutive runtime.
    template <class D, class P, class R>
    class TypedMaterial : public TypedComponent<D, P, R, MaterialsBase>
    {
    public:
        using TypedComponent<D, P, R, MaterialsBase>::TypedComponent;

        /// Refreshes all registered devices using the current material parameters.
        ///
        /// @param[in] p_device Additional device to prepare. The first update defaults to CPU.
        void build_runtimes(std::optional<torch::Device> p_device = {})
        {
            this->_build_runtimes(p_device, [this](torch::Device p_target)
            {
                return R(this->_get_parameters(), p_target);
            });
        }
    };
}  // namespace torchfea
