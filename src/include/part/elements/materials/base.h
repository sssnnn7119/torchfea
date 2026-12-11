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
        /// Prepares constitutive calculations for one device.
        ///
        /// @param[in] p_device Target calculation device.
        /// @return Material snapshot shared by elements on this device.
        std::shared_ptr<const MaterialsBaseRuntime> build_runtimes(torch::Device p_device = torch::kCPU)
        {
            RuntimeBuild build;
            auto runtime = this->build_runtimes(resolve_device(p_device), build);
            build.commit();
            return runtime;
        }

        /// Shares one constitutive snapshot across the current device tree.
        ///
        /// @param[in] p_device Concrete calculation device.
        /// @param[in,out] p_build Current hierarchy preparation.
        /// @return Material calculation shared by all referring elements.
        virtual std::shared_ptr<const MaterialsBaseRuntime> build_runtimes(torch::Device p_device, RuntimeBuild &p_build) = 0;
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

        using MaterialsBase::build_runtimes;

        /// Prepares the material once in this device tree.
        ///
        /// @param[in] p_device Concrete calculation device.
        /// @param[in,out] p_build Current hierarchy preparation.
        /// @return Shared constitutive calculation.
        std::shared_ptr<const MaterialsBaseRuntime> build_runtimes(torch::Device p_device, RuntimeBuild &p_build) final
        {
            if (auto runtime = this->_built_runtime(p_device, p_build))
            {
                return runtime;
            }
            return this->_link_runtime(p_build, std::make_shared<R>(this->_get_parameters(), p_device));
        }
    };
}  // namespace torchfea
