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

        /// Creates the concrete constraint selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<BaseConstraint> create_component() const = 0;
    };

    /// Reconstructs dependent coordinates and pulls back force and tangent.
    class BaseConstraintRuntime : public ComponentRuntime
    {
    public:
        using Model = BaseConstraint; ///< Model interface preparing this runtime.

        /// Resolves the independent drivers and dependent outputs for constraint ordering.
        ///
        /// @param[in] p_runtime Assembly with all full-coordinate ranges assigned.
        /// @post m_input_dofs and m_output_dofs hold CPU int64 indices.
        virtual void build_dofs(const AssemblyRuntime &p_runtime) = 0;

        /// Lists the coordinates this relation reads, including any drivers owned by the constraint itself.
        ///
        /// @return CPU indices read by this kinematic relation.
        const torch::Tensor &get_input_dofs() const { return this->m_input_dofs; }

        /// Lists coordinates written by this constraint so Assembly can detect multiple writers and order
        /// dependent constraints.
        ///
        /// @return CPU indices reconstructed by this kinematic relation.
        const torch::Tensor &get_output_dofs() const { return this->m_output_dofs; }

        /// Removes dependent outputs from GC and activates the inputs that reconstruct them. Assembly calls
        /// constraints in reverse dependency order.
        ///
        /// @param[in] p_runtime Numbered assembly containing this constraint.
        /// @param[in,out] p_mask Activate the drivers and eliminate the dependent coordinates.
        void set_required_DoFs(const AssemblyRuntime &p_runtime, torch::Tensor &p_mask) const override
        {
            p_mask.index_fill_(0, this->m_output_dofs, false);
            p_mask.index_fill_(0, this->m_input_dofs, true);
        }

        /// Computes geometry-dependent data after the placed nodes and reference points are available.
        ///
        /// @param[in] p_runtime Numbered assembly with prepared geometry.
        virtual void prepare_geometry(const AssemblyRuntime &p_runtime) {}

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

    protected:
        torch::Tensor m_input_dofs;  ///< Flat CPU indices of all driving coordinates.
        torch::Tensor m_output_dofs; ///< Flat CPU indices of all dependent coordinates.
    };

    /// Constraint inputs preparing independent kinematic calculations.
    class BaseConstraint : public Component, public std::enable_shared_from_this<BaseConstraint>
    {
    public:
        using Model = BaseConstraint; ///< Heterogeneous model interface.
        using Definition = ConstraintDefinition; ///< Family topology.
        using Parameters = ConstraintParameters; ///< Family inputs.
        using Runtime = BaseConstraintRuntime; ///< Family runtime.

        /// Allows destruction through the BaseConstraint interface.
        virtual ~BaseConstraint() = default;

        /// Borrows the persistent definition of this kinematic relation without copying working parameters.
        ///
        /// @return Definition of this constraint model.
        virtual const ConstraintDefinition &get_definition() const override = 0;

        /// Locates the owning assembly without extending its lifetime.
        ///
        /// @return Weak parent reference, empty before binding or expired after the owner is released.
        std::weak_ptr<const Assembly> get_parent() const noexcept { return this->m_parent; }

        /// Records a weak link to the owning assembly after the model tree is complete.
        ///
        /// @param[in] p_parent Direct owner in the completed model tree.
        virtual void bind_parent(std::weak_ptr<const Assembly> p_parent)
        {
            this->m_parent = std::move(p_parent);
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

        /// Creates the constraint runtime before its drivers and dependent coordinates are numbered.
        ///
        /// @param[in] p_device Calculation device for the unnumbered snapshot.
        /// @return Lightweight runtime awaiting coordinate numbering.
        virtual std::shared_ptr<BaseConstraintRuntime> create_runtime(torch::Device p_device) = 0;

    private:
        std::weak_ptr<const Assembly> m_parent; ///< Direct model owner.
    };
}  // namespace torchfea
