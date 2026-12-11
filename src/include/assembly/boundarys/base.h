#pragma once

#include "component.h"

#include <memory>

namespace torchfea
{
    class BaseBoundary;
    struct BoundaryConditionDefinition;
    struct BoundaryConditionRpDefinition;

    /// Resolved prescribed-coordinate indices of one boundary calculation component.
    class BoundaryRuntime final : public ComponentRuntime
    {
    public:
        torch::Tensor m_indices;  ///< Flattened full-coordinate indices [n], int64.

        /// Copies the prescribed full-coordinate indices.
        ///
        /// @return Independent int64 indices [n] on the runtime device.
        torch::Tensor get_output_dofs() const;

        /// Resolves prescribed instance-node components into standalone coordinate indices.
        ///
        /// @param[in] p_definition Instance, node set and Cartesian component selection.
        /// @param[in] p_runtime Assembly providing topology selection and full-coordinate ranges.
        /// @param[in] p_parameters Empty input record for this definition.
        BoundaryRuntime(const BoundaryConditionDefinition &p_definition, const EmptyParameters &p_parameters, const AssemblyRuntime &p_runtime);

        /// Resolves prescribed reference-point components into standalone coordinate indices.
        ///
        /// @param[in] p_definition Reference point and local component selection.
        /// @param[in] p_runtime Assembly providing the reference point's coordinate range.
        /// @param[in] p_parameters Empty input record for this definition.
        BoundaryRuntime(const BoundaryConditionRpDefinition &p_definition, const EmptyParameters &p_parameters, const AssemblyRuntime &p_runtime);

        /// Removes prescribed coordinates from the independent-coordinate mask.
        ///
        /// @param[in,out] p_mask Boolean full-coordinate mask updated at prescribed indices.
        void set_required_DoFs(torch::Tensor &p_mask) const override;
    };

    /// Prescribed-coordinate definition with a factory for the runtime prescription.
    struct BoundaryDefinition : ComponentDefinition
    {
        /// Prepares standalone prescribed-coordinate calculations from model inputs.
        ///
        /// @param[in] p_parameters Continuous inputs required by the concrete boundary type.
        /// @param[in] p_runtime Assembly providing coordinate ranges and topology selection.
        /// @return Owned runtime containing resolved prescribed coordinates.
        virtual std::unique_ptr<BoundaryRuntime> build(const ComponentParameters &p_parameters,
                                                       const AssemblyRuntime &p_runtime) const = 0;
    };

    /// Selects full coordinates fixed at zero in this analysis.
    class BaseBoundary : public AssemblyComponent
    {
    public:
        /// Borrows the prepared boundary prescription for runtime ownership transfer.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Mutable runtime borrowed until model destruction.
        virtual BoundaryRuntime &get_runtime(torch::Device p_device = torch::kCPU) = 0;

        /// Borrows the prepared prescription without accessing model inputs.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Read-only runtime borrowed until model destruction.
        virtual const BoundaryRuntime &get_runtime(torch::Device p_device = torch::kCPU) const = 0;
    };
}  // namespace torchfea
