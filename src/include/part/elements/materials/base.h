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

        /// Creates the concrete material selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<MaterialsBase> create_component() const = 0;
    };

    /// Constitutive calculations independent of material definitions and input records.
    class MaterialsBaseRuntime : public Runtime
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

    protected:
        /// Broadcasts a material input on the element and quadrature axes.
        /// @param[in] p_value Scalar, per-point, per-element or two-dimensional field.
        /// @param[in] p_reference Scalar field [element,quadrature] defining dtype and device.
        /// @return Parameter values [element,quadrature]. A matching point count takes precedence.
        static torch::Tensor _field(const torch::Tensor &p_value, const torch::Tensor &p_reference)
        {
            auto value = p_value.to(p_reference);
            if (value.dim() == 1 && value.size(0) != p_reference.size(1) && value.size(0) == p_reference.size(0))
            {
                value = value.unsqueeze(1);
            }
            return value.expand_as(p_reference);
        }
    };

    /// Constitutive inputs preparing independent calculation runtimes for element blocks.
    class MaterialsBase : public Component, public std::enable_shared_from_this<MaterialsBase>
    {
    public:
        using Model = MaterialsBase; ///< Heterogeneous model interface.
        using Definition = MaterialDefinition; ///< Family topology.
        using Parameters = MaterialParameters; ///< Family inputs.
        using Runtime = MaterialsBaseRuntime; ///< Family runtime.

        /// Allows destruction through the MaterialsBase interface.
        virtual ~MaterialsBase() = default;

        /// Reads the persistent definition independently of the model's working parameters.
        ///
        /// @return Definition of this material model.
        virtual const MaterialDefinition &get_definition() const override = 0;

        /// Locates the owning element block without extending its lifetime.
        ///
        /// @return Weak parent reference, empty before binding or expired after the owner is released.
        std::weak_ptr<const BaseElement> get_parent() const noexcept { return this->m_parent; }

        /// Accesses constitutive data through the material family interface.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable material snapshot borrowed until the device slot is cleared or replaced.
        virtual MaterialsBaseRuntime &get_runtime(torch::Device p_device = torch::kCPU) override = 0;

        /// Reads constitutive data without modifying the prepared material.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only material snapshot borrowed until the device slot is cleared or replaced.
        virtual const MaterialsBaseRuntime &get_runtime(torch::Device p_device = torch::kCPU) const override = 0;

    protected:
        /// Prepares a constituent law in the same solid and device tree as its enclosing material.
        /// @param[in,out] p_child Constituent owned by this material.
        /// @param[in] p_device Device requested during assembly preparation.
        /// @return Constitutive snapshot shared with the child model.
        std::shared_ptr<const MaterialsBaseRuntime> _create_child_runtime(MaterialsBase &p_child,
                                                                         torch::Device p_device) const
        {
            p_child.bind_parent(this->m_parent);
            return p_child.create_runtime(p_device);
        }

    private:
        std::weak_ptr<const BaseElement> m_parent; ///< Direct model owner.

        /// Records a weak link to the owning element block after the model tree is complete.
        ///
        /// @param[in] p_parent Direct owner in the completed model tree.
        virtual void bind_parent(std::weak_ptr<const BaseElement> p_parent)
        {
            this->m_parent = std::move(p_parent);
        }

        /// Prepares constitutive calculations for one device.
        ///
        /// @param[in] p_device Target calculation device.
        /// @return Material snapshot shared by elements on this device.
        virtual std::shared_ptr<const MaterialsBaseRuntime> create_runtime(torch::Device p_device) = 0;

        friend class Element3D;
    };
}  // namespace torchfea
