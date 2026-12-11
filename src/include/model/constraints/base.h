#pragma once

#include "model/energy_provider.h"

#include <memory>

namespace torchfea
{
    class BaseConstraint;

    /// Defines a kinematic relation and constructs its private runtime.
    struct ConstraintDefinition : ComponentDefinition
    {
        /// Constructs a fresh unbound calculation component from this definition.
        ///
        /// @return A new unbound constraint.
        virtual std::unique_ptr<BaseConstraint> build() const = 0;
    };

    /// Reconstructs dependent coordinates and pulls back force and tangent.
    class BaseConstraint : public Component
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
}  // namespace torchfea
