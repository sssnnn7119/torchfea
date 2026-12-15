#pragma once

#include "component.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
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
    struct MaterialDefinition : TaggedDefinition
    {
        using Model = MaterialsBase; ///< Model interface created by this definition.
        using Parent = BaseElement;  ///< Direct model owner.

        /// Creates the concrete material selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        std::shared_ptr<MaterialsBase> create_component() const { return this->clone()->_create_component(); }

        /// @return Independent snapshot of the concrete definition and all child inputs.
        virtual std::shared_ptr<const MaterialDefinition> clone() const = 0;

        /// Registers one concrete material definition before model archives are read.
        /// @tparam D Concrete definition providing a stable type name and field reader.
        /// @return True for a new type name. Existing readers remain unchanged.
        template <class D> static bool register_type()
        {
            return !D::m_type.empty() && _registry().emplace(D::m_type, D::read_fields).second;
        }

        /// Reads the type name and the corresponding definition fields.
        /// @param[in,out] p_in Archive member positioned at the type name.
        /// @return Concrete definition, or an empty pointer for an unknown type.
        static std::shared_ptr<const MaterialDefinition> deserialize(archive::Reader &p_in);

    private:
        /// @return Component sharing this already frozen definition.
        virtual std::shared_ptr<MaterialsBase> _create_component() const = 0;

        friend class Element3D;
        friend class MaterialsBase;

        using Registry = std::map<std::string, std::function<std::shared_ptr<const MaterialDefinition>(
                                                   archive::Reader &)>>; ///< Registered material readers.

        /// @return Readers owned by the material family.
        static Registry &_registry();
    };

    /// Constitutive law and prepared coefficients for an element block.
    class MaterialsBase : public Component, public std::enable_shared_from_this<MaterialsBase>
    {
    public:
        using Model = MaterialsBase;           ///< Heterogeneous model interface.
        using Definition = MaterialDefinition; ///< Family topology.
        using Parameters = MaterialParameters; ///< Family inputs.

        /// Creates a device-local component without copying immutable inputs.
        /// @param[in] p_device Target device.
        /// @return Concrete component for the selected device.
        virtual std::shared_ptr<MaterialsBase> shallow_copy(torch::Device p_device) const = 0;

        /// Allows destruction through the MaterialsBase interface.
        virtual ~MaterialsBase() = default;

        /// Reads the immutable inputs retained by this component.
        ///
        /// @return Definition of this material model.
        virtual const MaterialDefinition &get_definition() const override = 0;

        /// Locates the owning element block without extending its lifetime.
        ///
        /// @return Weak parent reference, empty before binding or expired after the owner is released.
        std::weak_ptr<const BaseElement> get_parent() const noexcept { return this->m_parent; }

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
        /// Creates a child material from the enclosing model's frozen inputs.
        /// @param[in] p_definition Child of the frozen material definition.
        /// @return Subordinate material with its own prepared coefficients.
        static std::shared_ptr<MaterialsBase> _create_material(const MaterialDefinition &p_definition)
        {
            return p_definition._create_component();
        }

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

        /// Records the owning element when the model tree is initialized.
        /// @param[in] p_parent Element shared by this law and its constituents.
        virtual void bind_parent(std::weak_ptr<const BaseElement> p_parent) { this->m_parent = std::move(p_parent); }

        /// Associates a constituent with the same element and material region as this law.
        /// @param[in,out] p_child Constituent owned by this composite material.
        void _bind_child(MaterialsBase &p_child) const
        {
            p_child.m_region_name = this->m_region_name;
            p_child.bind_parent(this->m_parent);
        }

        /// @return Material registration name used for element row selection.
        const std::string &_get_region_name() const { return this->m_region_name; }

    private:
        std::weak_ptr<const BaseElement> m_parent; ///< Owning element block.
        std::string m_region_name;                 ///< Material name in the owning element block.

        friend class Element3D;
    };
} // namespace torchfea
