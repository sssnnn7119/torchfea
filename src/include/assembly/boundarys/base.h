#pragma once

#include "component.h"

#include <memory>

namespace torchfea
{
    class BaseBoundary;

    /// Continuous inputs accepted by the BaseBoundary family.
    struct BoundaryParameters : EmptyParameters
    {
        using Model = BaseBoundary; ///< Model interface using these inputs.
    };

    /// Prescribed-coordinate definition with a factory for the runtime prescription.
    struct BoundaryDefinition : ComponentDefinition
    {
        using Model = BaseBoundary; ///< Model interface created by this definition.
        using Parent = Assembly; ///< Direct model owner.

        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<BaseBoundary> create_component() const = 0;
    };

    /// Resolved prescribed-coordinate indices of one boundary calculation component.
    class BoundaryRuntime : public ComponentRuntime
    {
    public:
        using Model = BaseBoundary; ///< Model interface preparing this runtime.

        torch::Tensor m_indices;  ///< Flattened full-coordinate indices [n], int64.

        /// Copies the prescribed full-coordinate indices.
        ///
        /// @return Independent int64 indices [n] on the runtime device.
        torch::Tensor get_output_dofs() const;

        /// Removes prescribed coordinates from the independent-coordinate mask.
        ///
        /// @param[in,out] p_mask Boolean full-coordinate mask updated at prescribed indices.
        void set_required_DoFs(torch::Tensor &p_mask) const override;
    };

    /// Selects full coordinates fixed at zero in this analysis.
    class BaseBoundary : public Component, public std::enable_shared_from_this<BaseBoundary>
    {
    public:
        using Model = BaseBoundary; ///< Heterogeneous model interface.
        using Definition = BoundaryDefinition; ///< Family topology.
        using Parameters = BoundaryParameters; ///< Family inputs.
        using Runtime = BoundaryRuntime; ///< Family runtime.

        virtual ~BaseBoundary() = default;

        /// @return Definition of this boundary model.
        virtual const BoundaryDefinition &get_definition() const override = 0;

        /// @return Direct owner of this model.
        std::weak_ptr<const Assembly> get_parent() const noexcept { return this->m_parent; }

        /// @param[in] p_parent Direct owner in the completed model tree.
        void bind_parent(std::weak_ptr<const Assembly> p_parent)
        {
            this->m_parent = std::move(p_parent);
            this->bind_parents();
        }

        /// Borrows the prepared boundary prescription for runtime ownership transfer.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Mutable runtime borrowed until the next build on this device or model destruction.
        virtual BoundaryRuntime &get_runtime(torch::Device p_device = torch::kCPU) override = 0;

        /// Borrows the prepared prescription without accessing model inputs.
        ///
        /// @param[in] p_device Calculation device, CPU by default.
        /// @return Read-only runtime borrowed until the next build on this device or model destruction.
        virtual const BoundaryRuntime &get_runtime(torch::Device p_device = torch::kCPU) const override = 0;

        /// Builds this component against the current assembly snapshot.
        /// @param[in] p_runtime Assembly geometry and numbering on the selected device.
        /// @return Prepared component runtime.
        virtual std::shared_ptr<BoundaryRuntime> build_runtimes(const AssemblyRuntime &p_runtime) = 0;

    private:
        std::weak_ptr<const Assembly> m_parent; ///< Direct model owner.
    };

}  // namespace torchfea
