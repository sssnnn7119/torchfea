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

        torch::Tensor m_translation;  ///< Translation [3], undefined for zero.
        torch::Tensor m_rotation;     ///< Rotation vector [3], undefined for identity.

        /// Copies optional translation and rotation inputs into isolated storage.
        ///
        /// @param[in] p_translation Floating translation [3], undefined for zero.
        /// @param[in] p_rotation Floating rotation vector [3] in radians, undefined for identity.
        explicit InstanceParameters(const torch::Tensor &p_translation = {},
                                    const torch::Tensor &p_rotation = {})
            : m_translation(_clone_tensor(p_translation)), m_rotation(_clone_tensor(p_rotation))
        {
        }

        /// @param[in] p_source Parameter fields to copy into independent storage.
        InstanceParameters(const InstanceParameters &p_source)
            : InstanceParameters(p_source.m_translation, p_source.m_rotation)
        {
        }

        InstanceParameters(InstanceParameters &&) noexcept = default;

        InstanceParameters &operator=(InstanceParameters &&) noexcept = default;

        InstanceParameters &operator=(const InstanceParameters &p_source)
        {
            return *this = p_source.clone();
        }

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

        std::string m_part_name; ///< Registered part name.
        InstanceParameters m_parameters; ///< Initial parameters detached into the model.

        /// @param[in] p_part Name of a part in the enclosing assembly.
        /// @param[in] p_parameters Initial rigid placement.
        explicit InstanceDefinition(std::string p_part, InstanceParameters p_parameters = InstanceParameters{})
            : m_part_name(std::move(p_part)), m_parameters(std::move(p_parameters)) {}

        /// @param[in] p_name Registered instance name.
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<Instance> create_component(std::string p_name = {}) const;
    };

    /// Standalone placement, coordinate mapping, strain energy, force and tangent of one part instance.
    class InstanceRuntime final : public EnergyProvider
    {
    public:
        using Model = Instance; ///< Model preparing this snapshot.

        torch::Tensor m_rotation_matrix;            ///< Reference placement rotation [3,3].
        torch::Tensor m_translation;                ///< Reference placement translation [3].
        std::shared_ptr<const PartRuntime> m_part_runtime;  ///< Shared immutable part calculation snapshot.
        int64_t m_offset = 0; ///< First full coordinate.

        /// Prepares an independent placement using the selected part calculation snapshot.
        ///
        /// @param[in] p_parameters Translation and rotation inputs copied before preparing the placement.
        /// @param[in] p_name Instance key used to resolve its full-coordinate range.
        /// @param[in] p_runtime Assembly providing the device and coordinate range.
        /// @param[in] p_part_runtime Part geometry shared by placements on this device.
        InstanceRuntime(const InstanceParameters &p_parameters,
                    const std::string &p_name, const AssemblyRuntime &p_runtime,
                        std::shared_ptr<const PartRuntime> p_part_runtime);

        /// Counts the full-coordinate degrees of freedom owned by this component.
        ///
        /// @return Number of full-coordinate degrees of freedom owned by this component.
        int get_num_rgc_dofs() const override;

        /// Retains the part calculation snapshot used by this instance.
        ///
        /// @return Shared read-only reference calculations, or null before the first successful update.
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

        /// Updates the independent-coordinate requirements of this component.
        ///
        /// @param[in,out] p_mask Boolean independent-coordinate mask, modified at component-owned indices.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Evaluates the potential energy of this component.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Scalar component potential energy retaining its design-input graph.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Evaluates this component's force entries in full coordinates.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Unassembled force indices and values in full coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Evaluates force and its consistent full-coordinate tangent together.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Force entries and COO tangent coefficients from the same configuration.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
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
    };

    /// Placement inputs preparing independent calculations for one shared reference mesh.
    class Instance final : public Component, public std::enable_shared_from_this<Instance>
    {
    public:
        using Model = Instance; ///< Concrete model.
        using Definition = InstanceDefinition; ///< Persistent inputs.
        using Parameters = InstanceParameters; ///< Working inputs.
        using Runtime = InstanceRuntime; ///< Prepared snapshot.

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

        /// Borrows the source part resolved by the assembly.
        ///
        /// @return Source model borrowed while the parent assembly is alive.
        /// @throws c10::Error If the assembly has expired or this instance is standalone.
        const Part &get_part() const;

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Calculation runtime resolving geometry, named targets and global indices.
        /// @return Shared placement runtime on the parent device.
        std::shared_ptr<InstanceRuntime> build_runtimes(const AssemblyRuntime &p_runtime);

    private:
        std::shared_ptr<const InstanceDefinition> m_definiition; ///< Retained topology.
        InstanceParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<InstanceRuntime>> m_runtimes; ///< Snapshots by device.
        std::weak_ptr<const Assembly> m_parent; ///< Direct model owner.

        std::string m_name;  ///< Instance name in the assembly definition.

        /// Constructs a named calculation instance of a shared part.
        ///
        /// @param[in] p_definition Registered part name and initial placement.
        /// @param[in] p_name Registry key for this instance.
        Instance(std::shared_ptr<const InstanceDefinition> p_definition, std::string p_name = {});

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct InstanceDefinition;
    };
}  // namespace torchfea
