#pragma once

#include "energy_provider.h"

#include <memory>

namespace torchfea
{
    class BaseConstraint;

    class BaseConstraintRuntime;

    /// Continuous inputs accepted by the BaseConstraint family.
    struct ConstraintParameters : EmptyParameters
    {
        using Model = BaseConstraint; ///< Model interface using these inputs.
    };

    /// Defines a kinematic relation and constructs its private runtime.
    struct ConstraintDefinition : ComponentDefinition
    {
        using Model = BaseConstraint; ///< Model interface created by this definition.
        using Parent = Assembly; ///< Direct model owner.

        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<BaseConstraint> create_component() const = 0;
    };

    /// Reconstructs dependent coordinates and pulls back force and tangent.
    class BaseConstraintRuntime : public ComponentRuntime
    {
    public:
        using Model = BaseConstraint; ///< Model interface preparing this runtime.

        /// Provides the full-coordinate indices read by the kinematic relation.
        ///
        /// @return Full indices read by the relation.
        virtual torch::Tensor get_input_dofs() const = 0;

        /// Provides the full-coordinate indices prescribed by this component.
        ///
        /// @return Full indices written by the relation.
        virtual torch::Tensor get_output_dofs() const = 0;

        /// Reconstructs dependent displacements from the driving coordinates.
        ///
        /// @param[in] p_rgc Full coordinates with upstream relations applied.
        /// @return Full coordinates with dependent values reconstructed.
        virtual torch::Tensor modify_RGC(const torch::Tensor &p_rgc) const = 0;

        /// Pulls residual and tangent contributions back to the driving coordinates.
        ///
        /// @param[in] p_rgc Current full coordinates.
        /// @param[in,out] p_force Full residual to pull back.
        /// @param[in,out] p_indices Full COO tangent indices, undefined for force only.
        /// @param[in,out] p_values Full COO tangent coefficients, undefined for force only.
        virtual void modify_R_K(const torch::Tensor &p_rgc, torch::Tensor &p_force, torch::Tensor &p_indices,
                                torch::Tensor &p_values) const = 0;
    };

    /// Constraint inputs preparing independent kinematic calculations.
    class BaseConstraint : public Component, public std::enable_shared_from_this<BaseConstraint>
    {
    public:
        using Model = BaseConstraint; ///< Heterogeneous model interface.
        using Definition = ConstraintDefinition; ///< Family topology.
        using Parameters = ConstraintParameters; ///< Family inputs.
        using Runtime = BaseConstraintRuntime; ///< Family runtime.

        virtual ~BaseConstraint() = default;

        /// @return Definition of this constraint model.
        virtual const ConstraintDefinition &get_definition() const override = 0;

        /// @return Direct owner of this model.
        std::weak_ptr<const Assembly> get_parent() const noexcept { return this->m_parent; }

        /// @param[in] p_parent Direct owner in the completed model tree.
        void bind_parent(std::weak_ptr<const Assembly> p_parent)
        {
            this->m_parent = std::move(p_parent);
            this->bind_parents();
        }

        /// Borrows the prepared kinematics for runtime ownership transfer.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Mutable runtime borrowed until the next build on this device or model destruction.
        virtual BaseConstraintRuntime &get_runtime(torch::Device p_device = torch::kCPU) override = 0;

        /// Borrows the prepared kinematics without accessing model inputs.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Read-only runtime borrowed until the next build on this device or model destruction.
        virtual const BaseConstraintRuntime &get_runtime(torch::Device p_device = torch::kCPU) const override = 0;

        /// Builds this component against the current assembly snapshot.
        /// @param[in] p_runtime Assembly geometry and numbering on the selected device.
        /// @return Prepared component runtime.
        virtual std::shared_ptr<BaseConstraintRuntime> build_runtimes(const AssemblyRuntime &p_runtime) = 0;

    private:
        std::weak_ptr<const Assembly> m_parent; ///< Direct model owner.
    };

}  // namespace torchfea
