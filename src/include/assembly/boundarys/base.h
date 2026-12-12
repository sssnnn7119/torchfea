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

        /// Creates the concrete boundary selected by the dynamic type of this definition.
        ///
        /// @return Model selected by this definition in a heterogeneous collection.
        virtual std::shared_ptr<BaseBoundary> create_component() const = 0;
    };

    /// Resolved prescribed-coordinate indices of one boundary calculation component.
    class BoundaryRuntime : public ComponentRuntime
    {
    public:
        using Model = BaseBoundary; ///< Model interface preparing this runtime.

        /// Removes the prescribed coordinates after load activation and constraint elimination.
        ///
        /// @param[in] p_runtime Numbered assembly containing this boundary.
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(const AssemblyRuntime &p_runtime, torch::Tensor &p_mask) const override
        {
            p_mask.index_fill_(0, this->m_output_dofs, false);
        }

        /// Lists the prescribed coordinates used to construct the assembly's fixed mask.
        ///
        /// @return CPU int64 indices in the full displacement vector.
        const torch::Tensor &get_output_dofs() const { return this->m_output_dofs; }

        /// Resolves the prescribed coordinates on CPU so AssemblyRuntime can eliminate them.
        ///
        /// @param[in] p_runtime Assembly with all full-coordinate ranges assigned.
        virtual void build_dofs(const AssemblyRuntime &p_runtime) = 0;

    protected:
        torch::Tensor m_output_dofs; ///< Prescribed full-coordinate indices on CPU, shared by both masks.

        /// Selects the calculation device before the prescribed coordinates are numbered.
        ///
        /// @param[in] p_device Calculation device for the unnumbered snapshot.
        explicit BoundaryRuntime(torch::Device p_device);
    };

    /// Selects full coordinates fixed at zero in this analysis.
    class BaseBoundary : public Component, public std::enable_shared_from_this<BaseBoundary>
    {
    public:
        using Model = BaseBoundary; ///< Heterogeneous model interface.
        using Definition = BoundaryDefinition; ///< Family topology.
        using Parameters = BoundaryParameters; ///< Family inputs.
        using Runtime = BoundaryRuntime; ///< Family runtime.

        /// Allows destruction through the BaseBoundary interface.
        virtual ~BaseBoundary() = default;

        /// Reads the persistent definition independently of the model's working parameters.
        ///
        /// @return Definition of this boundary model.
        virtual const BoundaryDefinition &get_definition() const override = 0;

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

        /// Creates a boundary runtime before resolving its prescribed coordinates.
        ///
        /// @param[in] p_device Calculation device for the unnumbered snapshot.
        /// @return Lightweight runtime awaiting coordinate numbering.
        virtual std::shared_ptr<BoundaryRuntime> create_runtime(torch::Device p_device) = 0;

    private:
        std::weak_ptr<const Assembly> m_parent; ///< Direct model owner.
    };

}  // namespace torchfea
