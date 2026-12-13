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

        /// Copies the reference point position into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        ReferencePointParameters(const ReferencePointParameters &p_source)
            : ReferencePointParameters(p_source.m_node)
        {
        }

        /// Takes ownership of the source tensor handles without copying their data.
        ReferencePointParameters(ReferencePointParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        ReferencePointParameters &operator=(ReferencePointParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        ReferencePointParameters &operator=(const ReferencePointParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Copies the reference point position fields for initialization without linking the model to the source
        /// graph.
        ///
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

        /// Records the initial position of a reference point independently of any loads or constraints.
        ///
        /// @param[in] p_parameters Initial reference position.
        explicit ReferencePointDefinition(ReferencePointParameters p_parameters)
            : m_parameters(std::move(p_parameters))
        {
        }

        /// Creates the reference point with an independent copy of its initial position.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<ReferencePoint> create_component() const;

        /// Writes the persistent fields of ReferencePointDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores ReferencePointDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const ReferencePointDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared reference-point geometry and its six-coordinate calculation layout.
    class ReferencePointRuntime final : public ComponentRuntime
    {
    public:
        using Model = ReferencePoint; ///< Model preparing this snapshot.

        torch::Tensor m_node;  ///< Independent float64 reference position [3], retaining its input graph.

        /// Reserves a full block even when only some components will be active.
        ///
        /// @return Three translations and three rotations.
        uint64_t get_num_rgc_dofs() const override { return 6; }

        /// Copies the prepared reference position used by calculations.
        ///
        /// @return Independent float64 position [3] on the runtime device, retaining the input graph.
        torch::Tensor get_node() const;

    private:
        ReferencePointParameters m_parameters; ///< Input position retained until geometry preparation.

        /// Captures the input position before the reference point is numbered.
        ///
        /// @param[in] p_device Calculation device.
        /// @param[in] p_parameters Reference point inputs copied with their design graph.
        ReferencePointRuntime(torch::Device p_device, const ReferencePointParameters &p_parameters)
            : m_parameters(p_parameters.clone())
        {
            this->m_device = p_device;
        }

        /// Places the captured reference position on the calculation device.
        void initialize() override;

        friend class AssemblyRuntime;
        friend class ReferencePoint;
    };

    /// Reference-point position inputs preparing independent calculation geometry.
    class ReferencePoint final : public Component, public std::enable_shared_from_this<ReferencePoint>
    {
    public:
        using Model = ReferencePoint; ///< Concrete model.
        using Definition = ReferencePointDefinition; ///< Persistent inputs.
        using Parameters = ReferencePointParameters; ///< Working inputs.
        using Runtime = ReferencePointRuntime; ///< Prepared snapshot.

        /// Reads the initial position recorded for this reference point.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// Copies the current working inputs so changes to the returned tensors do not alter the model.
        ///
        /// @return Independent working inputs retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// Copies the supplied parameters for the next runtime build. Existing runtimes keep their values.
        ///
        /// @param[in] p_parameters Working inputs copied with their autograd history.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// Accesses the existing reference point position runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared reference point position for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's reference point position runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

        /// Locates the owning assembly without extending its lifetime.
        ///
        /// @return Weak parent reference, empty before binding or expired after the owner is released.
        std::weak_ptr<const Assembly> get_parent() const noexcept { return this->m_parent; }

    private:
        std::shared_ptr<const ReferencePointDefinition> m_definiition; ///< Retained topology.
        ReferencePointParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<ReferencePointRuntime>> m_runtimes; ///< Snapshots by device.
        std::weak_ptr<const Assembly> m_parent; ///< Direct model owner.

        /// Retains the definition and initializes the reference point position from detached parameter copies.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit ReferencePoint(std::shared_ptr<const ReferencePointDefinition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// Records a weak link to the owning assembly after the model tree is complete.
        ///
        /// @param[in] p_parent Direct owner in the completed model tree.
        void bind_parent(std::weak_ptr<const Assembly> p_parent)
        {
            this->m_parent = std::move(p_parent);
        }

        /// Registers an unplaced point so its translations and rotations can be numbered.
        ///
        /// @param[in] p_device Calculation device.
        /// @return Lightweight reference point runtime.
        std::shared_ptr<ReferencePointRuntime> create_runtime(torch::Device p_device)
        {
            const auto runtime = std::shared_ptr<Runtime>(new Runtime(p_device, this->m_parameters));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        friend struct ReferencePointDefinition;
        friend class Assembly;
    };
}  // namespace torchfea
