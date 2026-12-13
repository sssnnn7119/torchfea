#pragma once

#include "part/part.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace torchfea
{
    class Instance;

    /// Continuous rigid placement inputs.
    struct InstanceParameters final : ComponentParameters
    {
        using Model = Instance; ///< Model accepting these inputs.

        torch::Tensor m_translation; ///< Translation [3], undefined for zero.
        torch::Tensor m_rotation;    ///< Rotation vector [3], undefined for identity.

        /// Copies optional translation and rotation inputs into isolated storage.
        ///
        /// @param[in] p_translation Floating translation [3], undefined for zero.
        /// @param[in] p_rotation Floating rotation vector [3] in radians, undefined for identity.
        explicit InstanceParameters(const torch::Tensor &p_translation = {},
                                    const torch::Tensor &p_rotation = {})
            : m_translation(_clone_tensor(p_translation)), m_rotation(_clone_tensor(p_rotation))
        {
        }

        /// Copies the part placement into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        InstanceParameters(const InstanceParameters &p_source)
            : InstanceParameters(p_source.m_translation, p_source.m_rotation)
        {
        }

        /// Takes ownership of the source tensor handles without copying their data.
        InstanceParameters(InstanceParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        InstanceParameters &operator=(InstanceParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        InstanceParameters &operator=(const InstanceParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Copies the part placement fields for initialization without linking the model to the source graph.
        ///
        /// @return Independent initial values with no autograd history.
        InstanceParameters detached() const
        {
            return InstanceParameters(_detach_tensor(this->m_translation), _detach_tensor(this->m_rotation));
        }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Independent placement inputs retaining their autograd graphs.
        InstanceParameters clone() const
        {
            return InstanceParameters(this->m_translation, this->m_rotation);
        }
    };

    /// Construction inputs for one Instance model.
    struct InstanceDefinition final : ComponentDefinition, std::enable_shared_from_this<InstanceDefinition>
    {
        using Model = Instance; ///< Model created by this definition.

        using Parent = Assembly; ///< Direct model owner.

        std::string m_part_name;         ///< Registered part name.
        InstanceParameters m_parameters; ///< Initial parameters detached into the model.

        /// Names the part to place and records its initial translation and rotation.
        ///
        /// @param[in] p_part Name of a part in the enclosing assembly.
        /// @param[in] p_parameters Initial rigid placement.
        explicit InstanceDefinition(std::string p_part, InstanceParameters p_parameters = InstanceParameters{})
            : m_part_name(std::move(p_part)), m_parameters(std::move(p_parameters)) {}

        /// Creates a placement from its definition. The assembly resolves the named part during runtime construction.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<Instance> create_component() const;

        /// Writes the persistent fields of InstanceDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores InstanceDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const InstanceDefinition> deserialize(archive::Reader &p_in);
    };

    /// Placement, coordinate mapping, strain energy, force and tangent of one part instance.
    class InstanceRuntime final : public EnergyProvider
    {
    public:
        using Model = Instance; ///< Model preparing this snapshot.

        torch::Tensor m_rotation_matrix;                   ///< Reference placement rotation [3,3].
        torch::Tensor m_translation;                       ///< Reference placement translation [3].

        /// Counts the translations of all prepared nodes, including midside nodes added by promotion.
        ///
        /// @return Three full coordinates per node in the shared part runtime.
        uint64_t get_num_rgc_dofs() const override;

        /// Lets each element activate its node components within this instance's slice of the assembly mask.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Restricts the global mask to this placement before activating the selected part surface.
        ///
        /// @param[in] p_name Part surface selected by a load.
        /// @param[in,out] p_mask Assembly coordinate mask.
        void set_surface_dofs(const std::string &p_name, torch::Tensor &p_mask) const;

        /// Locks the part referenced by this placement for the duration of a calculation.
        ///
        /// @return Read-only reference calculations.
        /// @throws c10::Error If the part snapshot has expired.
        std::shared_ptr<const PartRuntime> get_part_runtime() const;

        /// Computes placed reference coordinates from the shared part nodes and this placement.
        ///
        /// @return Fresh graph-connected coordinates [node,3], computed on demand on the runtime device.
        torch::Tensor get_nodes() const;

        /// Copies the initialized reference placement rotation.
        ///
        /// @return Independent rotation matrix [3,3], retaining the placement input graph.
        torch::Tensor get_rotation_matrix() const;

        /// Copies the initialized reference placement translation.
        ///
        /// @return Independent translation [3], retaining the placement input graph.
        torch::Tensor get_translation() const;

        /// Transforms displacements to the part frame and sums strain energy over all element blocks.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Scalar component potential energy retaining its design-input graph.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Rotates part-local internal forces into the assembly frame and offsets the rows for this placement.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Unassembled force indices and values in full coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Transforms each block's forces and tangent to global axes and applies this instance's RGC offset.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Force entries and COO tangent coefficients from the same configuration.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        std::weak_ptr<const PartRuntime> m_part_runtime; ///< Part owned by the same assembly snapshot.
        InstanceParameters m_parameters; ///< Initial placement retained until geometry preparation.

        /// Shares the complete node table used to size this placement before integration data exists.
        ///
        /// @param[in] p_part_runtime Source mesh on the selected device, including generated midside nodes.
        /// @param[in] p_parameters Initial placement copied with its design graph.
        InstanceRuntime(std::weak_ptr<const PartRuntime> p_part_runtime, const InstanceParameters &p_parameters);

        /// Maps this instance's full displacements into the shared part reference frame.
        ///
        /// @param[in] p_rgc Full displacement vector on the runtime device, float64.
        /// @return Flat part-local displacements retaining displacement and placement graphs.
        torch::Tensor _local_coordinates(const torch::Tensor &p_rgc) const;

        /// Evaluates force and the optional consistent tangent at one configuration.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent along with the force.
        /// @return Force entries and an optional consistent COO tangent.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;

        /// Computes the rotation and translation from the captured inputs after numbering.
        void initialize() override;

        friend class AssemblyRuntime;
        friend class Instance;
    };

    /// Placement inputs preparing independent calculations for one shared reference mesh.
    class Instance final : public Component, public std::enable_shared_from_this<Instance>
    {
    public:
        using Model = Instance;                ///< Concrete model.
        using Definition = InstanceDefinition; ///< Persistent inputs.
        using Parameters = InstanceParameters; ///< Working inputs.
        using Runtime = InstanceRuntime;       ///< Prepared snapshot.

        /// Reads the source part name and initial placement recorded for this instance.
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

        /// Accesses the existing part placement runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared part placement for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's part placement runtime alive across later rebuilds.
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

        /// Borrows the source part resolved by the assembly.
        ///
        /// @return Source model borrowed while the parent assembly is alive.
        /// @throws c10::Error If the assembly has expired or this instance is standalone.
        const Part &get_part() const;

    private:
        std::shared_ptr<const InstanceDefinition> m_definiition;                        ///< Retained topology.
        InstanceParameters m_parameters;                                                ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<InstanceRuntime>> m_runtimes; ///< Snapshots by device.
        std::weak_ptr<const Assembly> m_parent;                                         ///< Direct model owner.

        /// Copies the initial placement. Assembly resolves the part name during runtime construction.
        ///
        /// @param[in] p_definition Registered part name and initial placement.
        explicit Instance(std::shared_ptr<const InstanceDefinition> p_definition);

        /// Records a weak link to the owning assembly after the model tree is complete.
        ///
        /// @param[in] p_parent Direct owner in the completed model tree.
        void bind_parent(std::weak_ptr<const Assembly> p_parent)
        {
            this->m_parent = std::move(p_parent);
        }

        /// Shares the part node table before Assembly assigns this placement an RGC range.
        ///
        /// @param[in] p_part_runtime Source part snapshot including any midside nodes.
        /// @return Shared placement runtime on the parent device.
        std::shared_ptr<InstanceRuntime> create_runtime(std::weak_ptr<const PartRuntime> p_part_runtime);

        friend struct InstanceDefinition;
        friend class Assembly;
    };
} // namespace torchfea
