#pragma once

#include "component.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>

namespace torchfea
{
    class Element3D;
    class ElementEnergy;

    /// Continuous inputs of a material-independent element energy.
    struct ElementEnergyParameters : ComponentParameters
    {
        using Model = ElementEnergy; ///< Model family consuming these inputs.
    };

    /// Polymorphic configuration retained by a solid block, including after order promotion.
    struct ElementEnergyDefinition : TaggedDefinition
    {
        using Model = ElementEnergy; ///< Model family selected by this definition.

        /// @return Independent working model for one block.
        virtual std::shared_ptr<ElementEnergy> create_component() const = 0;

        /// Registers one concrete energy definition before model archives are read.
        /// @tparam D Concrete definition providing a stable type name and field reader.
        /// @return True for a new type name. Existing readers remain unchanged.
        template <class D> static bool register_type()
        {
            return !D::m_type.empty() && _registry().emplace(D::m_type, D::read_fields).second;
        }

        /// Reads the type name and the corresponding definition fields.
        /// @param[in,out] p_in Archive member positioned at the type name.
        /// @return Concrete definition, or an empty pointer for an unknown type.
        static std::shared_ptr<const ElementEnergyDefinition> deserialize(archive::Reader &p_in);

    private:
        using Registry = std::map<std::string, std::function<std::shared_ptr<const ElementEnergyDefinition>(
                                                   archive::Reader &)>>; ///< Registered energy readers.

        /// @return Readers owned by the energy family.
        static Registry &_registry();
    };

    /// Optional child of a solid block. The parent prepares its integration data first.
    class ElementEnergy : public Component, public std::enable_shared_from_this<ElementEnergy>
    {
    public:
        using Model = ElementEnergy;                ///< Model interface.
        using Definition = ElementEnergyDefinition; ///< Persistent configuration.
        using Parameters = ElementEnergyParameters; ///< Working inputs.

        /// Creates a device-local component without copying immutable inputs.
        /// @param[in] p_device Target device.
        /// @return Concrete component for the selected device.
        virtual std::shared_ptr<ElementEnergy> shallow_copy(torch::Device p_device) const = 0;

        /// @return Definition containing the active CPU inputs for model identification.
        virtual std::shared_ptr<const ElementEnergyDefinition> get_input_definition() const = 0;

        /// Sets the inputs used by the next preparation.
        ///
        /// @param[in] p_parameters Independent working inputs of the concrete type.
        virtual void set_parameters(const ComponentParameters &p_parameters) = 0;

        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @return Total integrated energy of this term over the block.
        virtual torch::Tensor get_potential_energy(const torch::Tensor &p_u) const = 0;

        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @param[in] p_tangent Whether to evaluate the second variation.
        /// @return Local force [e,a,i] and tangent [e,a,b,i,j], undefined when not requested.
        virtual std::pair<torch::Tensor, torch::Tensor> get_force_and_tangent(const torch::Tensor &p_u,
                                                                              bool p_tangent = true) const = 0;

        /// Prepares coefficients after the reference geometry is available.
        void prepare() override = 0;

        /// @return Solid owning this response.
        std::weak_ptr<const Element3D> get_parent() const { return this->m_parent; }

    private:
        std::weak_ptr<const Element3D> m_parent; ///< Non-owning model link.

        friend class Element3D;
    };
} // namespace torchfea
