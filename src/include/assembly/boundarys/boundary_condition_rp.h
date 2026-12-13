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
    class BoundaryConditionRp;

    /// Continuous inputs of BoundaryConditionRp, currently empty.
    struct BoundaryConditionRpParameters final : BoundaryParameters
    {
        using Model = BoundaryConditionRp; ///< Model accepting these inputs.

        /// Creates an empty record for a working parameter copy.
        ///
        /// @return Independent working parameters.
        BoundaryConditionRpParameters clone() const { return *this; }

        /// Creates an empty record for model initialization.
        ///
        /// @return Independent initial parameters.
        BoundaryConditionRpParameters detached() const { return *this; }
    };

    /// Prescribed translation or rotation components of a reference point.
    struct BoundaryConditionRpDefinition final : BoundaryDefinition, std::enable_shared_from_this<BoundaryConditionRpDefinition>
    {
        using Model = BoundaryConditionRp; ///< Model created by this definition.

        std::string m_rp_name; ///< Registered reference point.
        std::vector<int64_t> m_components; ///< Selected local components.
        BoundaryConditionRpParameters m_parameters; ///< Initial component inputs.

        /// Selects reference-point components fixed at zero.
        ///
        /// @param[in] p_rp_name Reference point name.
        /// @param[in] p_components Components in [0,6), translations followed by rotations.
        BoundaryConditionRpDefinition(std::string p_rp_name, std::vector<int64_t> p_components = {0, 1, 2, 3, 4, 5})
            : m_rp_name(std::move(p_rp_name)), m_components(std::move(p_components))
        {
        }

        /// Creates a boundary on the selected translations and rotations of a reference point.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseBoundary> create_component() const override;

        /// Writes the persistent fields of BoundaryConditionRpDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores BoundaryConditionRpDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const BoundaryDefinition> deserialize(archive::Reader &p_in);
    };

    /// Resolved full-coordinate indices for BoundaryConditionRp.
    class BoundaryConditionRpRuntime final : public BoundaryRuntime
    {
    public:
        using Model = BoundaryConditionRp; ///< Model preparing this snapshot.

    private:
        std::shared_ptr<const BoundaryConditionRpDefinition> m_boundary_def; ///< Immutable targets for numbering.

        /// Retains the prescribed target and components for numbering.
        ///
        /// @param[in] p_device Calculation device for the unnumbered snapshot.
        /// @param[in] p_definition Immutable boundary selection.
        BoundaryConditionRpRuntime(torch::Device p_device,
                                   std::shared_ptr<const BoundaryConditionRpDefinition> p_definition)
            : BoundaryRuntime(p_device), m_boundary_def(std::move(p_definition))
        {
            TORCH_CHECK(this->m_boundary_def, "Missing boundary definition.");
        }

        /// Expands the prescribed components into full-coordinate indices for the fixed mask.
        void build_dofs() override;

        friend class BoundaryConditionRp;
    };

    /// Reference-point boundary inputs preparing independent prescribed-coordinate calculations.
    class BoundaryConditionRp final : public BaseBoundary
    {
    public:
        using Model = BoundaryConditionRp; ///< Concrete model.
        using Definition = BoundaryConditionRpDefinition; ///< Persistent inputs.
        using Parameters = BoundaryConditionRpParameters; ///< Working inputs.
        using Runtime = BoundaryConditionRpRuntime; ///< Prepared snapshot.

        /// Borrows the persistent definition of this reference point boundary without copying working parameters.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// Returns the empty parameter record used by this reference point boundary.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// Accepts the empty input record for this reference point boundary without changing its topology.
        ///
        /// @param[in] p_parameters Empty parameter record for this component type.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// Accesses the existing reference point boundary runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared reference point boundary for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's reference point boundary runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const BoundaryConditionRpDefinition> m_definiition; ///< Retained topology.
        BoundaryConditionRpParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<BoundaryConditionRpRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the reference point boundary definition and initializes its working inputs.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit BoundaryConditionRp(std::shared_ptr<const BoundaryConditionRpDefinition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// Registers the reference point boundary runtime before resolving its components.
        ///
        /// @param[in] p_device Calculation device for the unnumbered snapshot.
        /// @return Snapshot shared with the assembly.
        std::shared_ptr<BoundaryRuntime> create_runtime(torch::Device p_device) override
        {
            const auto runtime = std::shared_ptr<Runtime>(new Runtime(p_device, this->m_definiition));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        friend struct BoundaryConditionRpDefinition;
    };
}  // namespace torchfea
