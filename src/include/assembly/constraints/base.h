#pragma once

#include "energy_provider.h"

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>

namespace torchfea
{
    class BaseConstraint;

    /// Continuous inputs accepted by the BaseConstraint family.
    struct ConstraintParameters : EmptyParameters
    {
        using Model = BaseConstraint; ///< Model interface using these inputs.
    };

    /// Describes a kinematic relation and creates its model.
    struct ConstraintDefinition : TaggedDefinition
    {
        using Model = BaseConstraint; ///< Model interface created by this definition.
        using Parent = Assembly;      ///< Direct model owner.

        /// Creates the concrete constraint selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        std::shared_ptr<BaseConstraint> create_component() const { return this->clone()->_create_component(); }

        /// @return Independent snapshot of the concrete definition and all child inputs.
        virtual std::shared_ptr<const ConstraintDefinition> clone() const = 0;

        /// Registers one concrete constraint definition before model archives are read.
        /// @tparam D Concrete definition providing a stable type name and field reader.
        /// @return True for a new type name. Existing readers remain unchanged.
        template <class D> static bool register_type()
        {
            return !D::m_type.empty() && _registry().emplace(D::m_type, D::read_fields).second;
        }

        /// Reads the type name and the corresponding definition fields.
        /// @param[in,out] p_in Archive member positioned at the type name.
        /// @return Concrete definition, or an empty pointer for an unknown type.
        static std::shared_ptr<const ConstraintDefinition> deserialize(archive::Reader &p_in);

    private:
        /// @return Component sharing this already frozen definition.
        virtual std::shared_ptr<BaseConstraint> _create_component() const = 0;

        friend class Assembly;

        using Registry = std::map<std::string, std::function<std::shared_ptr<const ConstraintDefinition>(
                                                   archive::Reader &)>>; ///< Registered constraint readers.

        /// @return Readers owned by the constraint family.
        static Registry &_registry();
    };

    /// Constraint inputs preparing independent kinematic calculations.
    class BaseConstraint : public AssemblyMember, public std::enable_shared_from_this<BaseConstraint>
    {
    public:
        using Model = BaseConstraint;            ///< Heterogeneous model interface.
        using Definition = ConstraintDefinition; ///< Family topology.
        using Parameters = ConstraintParameters; ///< Family inputs.

        /// Creates a device-local component without copying immutable inputs.
        /// @param[in] p_device Target device.
        /// @return Concrete component for the selected device.
        virtual std::shared_ptr<BaseConstraint> shallow_copy(torch::Device p_device) const = 0;
        torch::Tensor m_input_indices;  ///< Flat device indices of all driving coordinates.
        torch::Tensor m_output_indices; ///< Flat device indices of all dependent coordinates.
        /// Reconstructs dependent displacements from the driving coordinates.
        ///
        /// @param[in,out] p_rgc Full coordinates with upstream relations applied, updated at dependent rows.
        virtual void modify_RGC(torch::Tensor &p_rgc) const = 0;

        /// Pulls residual and tangent contributions back to the driving coordinates.
        ///
        /// @param[in] p_rgc Current full coordinates.
        /// @param[in,out] p_force Full residual to pull back.
        /// @param[in,out] p_indices Full COO tangent indices, undefined for force only.
        /// @param[in,out] p_values Full COO tangent coefficients, undefined for force only.
        virtual void modify_R_K(const torch::Tensor &p_rgc, torch::Tensor &p_force, torch::Tensor &p_indices,
                                torch::Tensor &p_values) const = 0;

        /// @return Read-only model indices of the affected coordinates.
        const std::vector<int64_t> &get_output_dofs() const { return this->m_output_dofs; }

        /// @return Read-only model indices of the driving coordinates.
        const std::vector<int64_t> &get_input_dofs() const { return this->m_input_dofs; }

        /// Prepares the common driver and dependent coordinate indices.
        void prepare() override
        {
            this->m_input_indices = torch::tensor(this->m_input_dofs, torch::kLong);
            this->m_output_indices = torch::tensor(this->m_output_dofs, torch::kLong);
        }

        /// Removes dependent outputs from GC and activates the inputs that reconstruct them. Assembly calls
        /// constraints in reverse dependency order.
        ///
        /// @param[in,out] p_mask Activate the drivers and eliminate the dependent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override
        {
            for (const auto dof : this->m_output_dofs)
            {
                p_mask[dof] = 0;
            }
            for (const auto dof : this->m_input_dofs)
            {
                p_mask[dof] = 1;
            }
        }

        /// Allows destruction through the BaseConstraint interface.
        virtual ~BaseConstraint() = default;

        /// Borrows the persistent definition of this kinematic relation without copying component parameters.
        ///
        /// @return Definition of this constraint model.
        virtual const ConstraintDefinition &get_definition() const override = 0;

    protected:
        std::vector<int64_t> m_output_dofs; ///< Model indices of affected coordinates.
        std::vector<int64_t> m_input_dofs;  ///< Model indices of driving coordinates.

        /// Resolves the independent drivers and dependent outputs for constraint ordering.
        ///
        /// @post m_input_dofs and m_output_dofs hold CPU int64 indices.
        virtual void build_dofs() = 0;

        friend class Assembly;
    };
} // namespace torchfea
