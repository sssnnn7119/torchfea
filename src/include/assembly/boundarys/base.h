#pragma once

#include "component.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>

namespace torchfea
{
    class BaseBoundary;

    /// Continuous inputs accepted by the BaseBoundary family.
    struct BoundaryParameters : EmptyParameters
    {
        using Model = BaseBoundary; ///< Model interface using these inputs.
    };

    /// Prescribed-coordinate definition with a factory for its boundary condition.
    struct BoundaryDefinition : TaggedDefinition
    {
        using Model = BaseBoundary; ///< Model interface created by this definition.
        using Parent = Assembly;    ///< Direct model owner.

        /// Creates the concrete boundary selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        std::shared_ptr<BaseBoundary> create_component() const { return this->clone()->_create_component(); }

        /// @return Independent snapshot of the concrete definition and all child inputs.
        virtual std::shared_ptr<const BoundaryDefinition> clone() const = 0;

        /// Registers one concrete boundary definition before model archives are read.
        /// @tparam D Concrete definition providing a stable type name and field reader.
        /// @return True for a new type name. Existing readers remain unchanged.
        template <class D> static bool register_type()
        {
            return !D::m_type.empty() && _registry().emplace(D::m_type, D::read_fields).second;
        }

        /// Reads the type name and the corresponding definition fields.
        /// @param[in,out] p_in Archive member positioned at the type name.
        /// @return Concrete definition, or an empty pointer for an unknown type.
        static std::shared_ptr<const BoundaryDefinition> deserialize(archive::Reader &p_in);

    private:
        /// @return Component sharing this already frozen definition.
        virtual std::shared_ptr<BaseBoundary> _create_component() const = 0;

        friend class Assembly;

        using Registry = std::map<std::string, std::function<std::shared_ptr<const BoundaryDefinition>(
                                                   archive::Reader &)>>; ///< Registered boundary readers.

        /// @return Readers owned by the boundary family.
        static Registry &_registry();
    };

    /// Selects full coordinates fixed at zero in this analysis.
    class BaseBoundary : public AssemblyMember, public std::enable_shared_from_this<BaseBoundary>
    {
    public:
        using Model = BaseBoundary;            ///< Heterogeneous model interface.
        using Definition = BoundaryDefinition; ///< Family topology.
        using Parameters = BoundaryParameters; ///< Family inputs.

        /// Creates a device-local component without copying immutable inputs.
        /// @param[in] p_device Target device.
        /// @return Concrete component for the selected device.
        virtual std::shared_ptr<BaseBoundary> shallow_copy(torch::Device p_device) const = 0;

        /// @return Read-only model indices of the affected coordinates.
        const std::vector<int64_t> &get_output_dofs() const { return this->m_output_dofs; }

        /// Removes the prescribed coordinates after load activation and constraint elimination.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override
        {
            for (const auto dof : this->m_output_dofs)
            {
                p_mask[dof] = 0;
            }
        }

        /// Allows destruction through the BaseBoundary interface.
        virtual ~BaseBoundary() = default;

        /// Reads the immutable inputs retained by this component.
        ///
        /// @return Definition of this boundary model.
        virtual const BoundaryDefinition &get_definition() const override = 0;

    protected:
        std::vector<int64_t> m_output_dofs; ///< Model indices of affected coordinates.

        /// Resolves the prescribed coordinates on CPU so Assembly can eliminate them.
        virtual void build_dofs() = 0;

        friend class Assembly;
    };
} // namespace torchfea
