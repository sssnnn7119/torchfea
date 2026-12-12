#pragma once

#include "component.h"
#include <unordered_map>

namespace torchfea
{
    class ReferencePoint;

    /// Undeformed position of a six-coordinate reference point.
    struct ReferencePointParameters final : ComponentParameters
    {
        using Model = ReferencePoint; ///< Model accepting these inputs.

        torch::Tensor m_node;  ///< Floating global reference position [3].

        /// Copies the reference point position into isolated storage.
        ///
        /// @param[in] p_node Floating global reference position [3].
        explicit ReferencePointParameters(const torch::Tensor &p_node) : m_node(_clone_tensor(p_node))
        {
        }

        /// @param[in] p_source Parameter fields to copy into independent storage.
        ReferencePointParameters(const ReferencePointParameters &p_source)
            : ReferencePointParameters(p_source.m_node)
        {
        }

        ReferencePointParameters(ReferencePointParameters &&) noexcept = default;

        ReferencePointParameters &operator=(ReferencePointParameters &&) noexcept = default;

        ReferencePointParameters &operator=(const ReferencePointParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// @return Independent initial values with no autograd history.
        ReferencePointParameters detached() const
        {
            return ReferencePointParameters(_detach_tensor(this->m_node));
        }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Independent position storage retaining its autograd graph.
        ReferencePointParameters clone() const
        {
            return ReferencePointParameters(this->m_node);
        }
    };

    /// Construction inputs for one ReferencePoint model.
    struct ReferencePointDefinition final : ComponentDefinition, std::enable_shared_from_this<ReferencePointDefinition>
    {
        using Model = ReferencePoint; ///< Model created by this definition.

        using Parent = Assembly; ///< Direct model owner.

        ReferencePointParameters m_parameters; ///< Initial parameters detached into the model.

        /// @param[in] p_parameters Initial reference position.
        explicit ReferencePointDefinition(ReferencePointParameters p_parameters)
            : m_parameters(std::move(p_parameters))
        {
        }

        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<ReferencePoint> create_component() const;
    };

    /// Standalone prepared reference-point geometry and its six-coordinate calculation layout.
    class ReferencePointRuntime final : public ComponentRuntime
    {
    public:
        using Model = ReferencePoint; ///< Model preparing this snapshot.

        torch::Tensor m_node;  ///< Independent float64 reference position [3], retaining its input graph.

        /// Copies a reference-point input position into independent calculation storage.
        ///
        /// @param[in] p_parameters Floating reference-position input [3], copied with its graph.
        /// @param[in] p_definition Reference point topology.
        /// @param[in] p_runtime Assembly supplying the calculation device.
        ReferencePointRuntime(const ReferencePointDefinition &p_definition, const ReferencePointParameters &p_parameters,
                    const AssemblyRuntime &p_runtime);

        /// Copies the prepared reference position used by calculations.
        ///
        /// @return Independent float64 position [3] on the runtime device, retaining the input graph.
        torch::Tensor get_node() const;

        /// Counts the full-coordinate degrees of freedom owned by this component.
        ///
        /// @return Number of full-coordinate degrees of freedom owned by this component.
        int get_num_rgc_dofs() const override
        {
            return 6;
        }
    };

    /// Reference-point position inputs preparing independent calculation geometry.
    class ReferencePoint final : public Component, public std::enable_shared_from_this<ReferencePoint>
    {
    public:
        using Model = ReferencePoint; ///< Concrete model.
        using Definition = ReferencePointDefinition; ///< Persistent inputs.
        using Parameters = ReferencePointParameters; ///< Working inputs.
        using Runtime = ReferencePointRuntime; ///< Prepared snapshot.

        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// @return Independent working inputs retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// @param[in] p_parameters Working inputs copied with their autograd history.
        void set_parameters(const Parameters &p_parameters) { this->m_parameters = p_parameters.clone(); }

        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable concrete snapshot.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only concrete snapshot.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

        /// @return Direct owner of this model.
        std::weak_ptr<const Assembly> get_parent() const noexcept { return this->m_parent; }

        /// @param[in] p_parent Direct owner in the completed model tree.
        void bind_parent(std::weak_ptr<const Assembly> p_parent)
        {
            this->m_parent = std::move(p_parent);
            this->bind_parents();
        }

        /// Builds and registers this component on the assembly device.
        /// @param[in] p_runtime Assembly snapshot resolving the component's targets.
        /// @return Snapshot shared with the assembly.
        std::shared_ptr<ReferencePointRuntime> build_runtimes(const AssemblyRuntime &p_runtime)
        {
            const auto runtime = std::make_shared<Runtime>(
                this->get_definition(), this->m_parameters, p_runtime);
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

    private:
        std::shared_ptr<const ReferencePointDefinition> m_definiition; ///< Retained topology.
        ReferencePointParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<ReferencePointRuntime>> m_runtimes; ///< Snapshots by device.
        std::weak_ptr<const Assembly> m_parent; ///< Direct model owner.

        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit ReferencePoint(std::shared_ptr<const ReferencePointDefinition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct ReferencePointDefinition;
    };
}  // namespace torchfea
