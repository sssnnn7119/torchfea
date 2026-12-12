#pragma once

#include "component.h"

#include <memory>
#include <utility>

namespace torchfea
{
    class MaterialsBase;

    /// Continuous inputs accepted by the MaterialsBase family.
    struct MaterialParameters : ComponentParameters
    {
        using Model = MaterialsBase; ///< Model interface using these inputs.
    };

    /// Shared constitutive definition used to instantiate an element-owned material.
    struct MaterialDefinition : ComponentDefinition
    {
        using Model = MaterialsBase; ///< Model interface created by this definition.
        using Parent = BaseElement; ///< Direct model owner.

        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<MaterialsBase> create_component() const = 0;
    };

    /// Constitutive calculations independent of material definitions and input records.
    class MaterialsBaseRuntime : public ComponentRuntime
    {
    public:
        using Model = MaterialsBase; ///< Model interface preparing this runtime.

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
    class MaterialsBase : public Component, public std::enable_shared_from_this<MaterialsBase>
    {
    public:
        using Model = MaterialsBase; ///< Heterogeneous model interface.
        using Definition = MaterialDefinition; ///< Family topology.
        using Parameters = MaterialParameters; ///< Family inputs.
        using Runtime = MaterialsBaseRuntime; ///< Family runtime.

        virtual ~MaterialsBase() = default;

        /// @return Definition of this material model.
        virtual const MaterialDefinition &get_definition() const override = 0;

        /// @return Direct owner of this model.
        std::weak_ptr<const BaseElement> get_parent() const noexcept { return this->m_parent; }

        /// @param[in] p_parent Direct owner in the completed model tree.
        void bind_parent(std::weak_ptr<const BaseElement> p_parent)
        {
            this->m_parent = std::move(p_parent);
            this->bind_parents();
        }

        /// Prepares constitutive calculations for one device.
        ///
        /// @param[in] p_device Target calculation device.
        /// @return Material snapshot shared by elements on this device.
        virtual std::shared_ptr<const MaterialsBaseRuntime> build_runtimes(torch::Device p_device = torch::kCPU) = 0;

    private:
        std::weak_ptr<const BaseElement> m_parent; ///< Direct model owner.
    };

}  // namespace torchfea
