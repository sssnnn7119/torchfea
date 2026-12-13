#pragma once

#include "assembly/boundarys/base.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace torchfea
{
    class BoundaryCondition;

    /// Continuous inputs of BoundaryCondition, currently empty.
    struct BoundaryConditionParameters final : BoundaryParameters
    {
        using Model = BoundaryCondition; ///< Model accepting these inputs.

        /// Creates an empty record for a working parameter copy.
        ///
        /// @return Independent working parameters.
        BoundaryConditionParameters clone() const { return *this; }

        /// Creates an empty record for model initialization.
        ///
        /// @return Independent initial parameters.
        BoundaryConditionParameters detached() const { return *this; }
    };

    /// Zero prescribed displacements on selected local components of a node set.
    struct BoundaryConditionDefinition final : BoundaryDefinition, std::enable_shared_from_this<BoundaryConditionDefinition>
    {
        using Model = BoundaryCondition; ///< Model created by this definition.

        std::string m_instance_name; ///< Target instance.
        std::string m_node_set_name; ///< Target node set.
        std::vector<int64_t> m_components; ///< Zero-based Cartesian component numbers.
        BoundaryConditionParameters m_parameters; ///< Initial component inputs.

        /// Selects node-set displacement components fixed at zero.
        ///
        /// @param[in] p_instance_name Name of target instance.
        /// @param[in] p_node_set_name Name of local node set.
        /// @param[in] p_components Cartesian components to eliminate.
        BoundaryConditionDefinition(std::string p_instance_name, std::string p_node_set_name,
                                    std::vector<int64_t> p_components = {0, 1, 2})
            : m_instance_name(std::move(p_instance_name)), m_node_set_name(std::move(p_node_set_name)),
              m_components(std::move(p_components))
        {
        }

        /// Creates a boundary on the selected instance nodes for the prescribed translations.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseBoundary> create_component() const override;

        /// Writes the persistent fields of BoundaryConditionDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores BoundaryConditionDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const BoundaryDefinition> deserialize(archive::Reader &p_in);
    };

    /// Resolved full-coordinate indices for BoundaryCondition.
    class BoundaryConditionRuntime final : public BoundaryRuntime
    {
    public:
        using Model = BoundaryCondition; ///< Model preparing this snapshot.

    private:
        std::shared_ptr<const BoundaryConditionDefinition> m_boundary_def; ///< Immutable targets for numbering.

        /// Retains the prescribed target and components for numbering.
        ///
        /// @param[in] p_device Calculation device for the unnumbered snapshot.
        /// @param[in] p_definition Immutable boundary selection.
        BoundaryConditionRuntime(torch::Device p_device,
                                 std::shared_ptr<const BoundaryConditionDefinition> p_definition)
            : BoundaryRuntime(p_device), m_boundary_def(std::move(p_definition))
        {
            TORCH_CHECK(this->m_boundary_def, "Missing boundary definition.");
        }

        /// Expands the prescribed components into full-coordinate indices for the fixed mask.
        void build_dofs() override;

        friend class BoundaryCondition;
    };

    /// Node-set boundary inputs preparing independent prescribed-coordinate calculations.
    class BoundaryCondition final : public BaseBoundary
    {
    public:
        using Model = BoundaryCondition; ///< Concrete model.
        using Definition = BoundaryConditionDefinition; ///< Persistent inputs.
        using Parameters = BoundaryConditionParameters; ///< Working inputs.
        using Runtime = BoundaryConditionRuntime; ///< Prepared snapshot.

        /// Borrows the persistent definition of this nodal boundary without copying working parameters.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// Returns the empty parameter record used by this nodal boundary.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// Accepts the empty input record for this nodal boundary without changing its topology.
        ///
        /// @param[in] p_parameters Empty parameter record for this component type.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// Accesses the existing nodal boundary runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared nodal boundary for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's nodal boundary runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const BoundaryConditionDefinition> m_definiition; ///< Retained topology.
        BoundaryConditionParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<BoundaryConditionRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the nodal boundary definition and initializes its working inputs.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit BoundaryCondition(std::shared_ptr<const BoundaryConditionDefinition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// Registers the nodal boundary runtime before resolving its node set.
        ///
        /// @param[in] p_device Calculation device for the unnumbered snapshot.
        /// @return Snapshot shared with the assembly.
        std::shared_ptr<BoundaryRuntime> create_runtime(torch::Device p_device) override
        {
            const auto runtime = std::shared_ptr<Runtime>(new Runtime(p_device, this->m_definiition));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        friend struct BoundaryConditionDefinition;
    };
}  // namespace torchfea
