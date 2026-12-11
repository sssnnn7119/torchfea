#pragma once

#include "energy_provider.h"

#include <memory>

namespace torchfea
{
    class BaseConstraint;
    class BaseConstraintRuntime;

    /// Defines a kinematic relation and constructs its private runtime.
    struct ConstraintDefinition : ComponentDefinition
    {
        /// Constructs the CPU model for this assembly definition.
        ///
        /// @param[in] p_parameters Input parameters for the concrete model.
        /// @return Model owned by the assembly across device preparations.
        virtual std::unique_ptr<BaseConstraint> create_component(const ComponentParameters &p_parameters) const = 0;
    };

    /// Reconstructs dependent coordinates and pulls back force and tangent.
    class BaseConstraintRuntime : public ComponentRuntime
    {
    public:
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
    class BaseConstraint : public AssemblyComponent<BaseConstraintRuntime>
    {
    public:
        /// Borrows the prepared kinematics for runtime ownership transfer.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Mutable runtime borrowed until the next build on this device or model destruction.
        virtual BaseConstraintRuntime &get_runtime(torch::Device p_device = torch::kCPU) = 0;

        /// Borrows the prepared kinematics without accessing model inputs.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Read-only runtime borrowed until the next build on this device or model destruction.
        virtual const BaseConstraintRuntime &get_runtime(torch::Device p_device = torch::kCPU) const = 0;
    };
}  // namespace torchfea
