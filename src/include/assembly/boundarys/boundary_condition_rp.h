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

        /// @return Independent working parameters.
        BoundaryConditionRpParameters clone() const { return *this; }

        /// @return Independent initial parameters.
        BoundaryConditionRpParameters detached() const { return *this; }
    };

    /// Prescribed translation or rotation components of a reference point.
    struct BoundaryConditionRpDefinition final : BoundaryDefinition, std::enable_shared_from_this<BoundaryConditionRpDefinition>
    {
        using Model = BoundaryConditionRp; ///< Model created by this definition.

        std::string m_rp;                   ///< Registered reference point.
        std::vector<int64_t> m_components;  ///< Selected local components.
        BoundaryConditionRpParameters m_parameters; ///< Initial component inputs.

        /// Selects reference-point components fixed at zero.
        ///
        /// @param[in] p_rp Reference point name.
        /// @param[in] p_components Components in [0,6), translations followed by rotations.
        BoundaryConditionRpDefinition(std::string p_rp, std::vector<int64_t> p_components = {0, 1, 2, 3, 4, 5})
            : m_rp(std::move(p_rp)), m_components(std::move(p_components))
        {
        }

        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseBoundary> create_component() const override;
    };

    /// Resolved full-coordinate indices for BoundaryConditionRp.
    class BoundaryConditionRpRuntime final : public BoundaryRuntime
    {
    public:
        using Model = BoundaryConditionRp; ///< Model preparing this snapshot.

        /// @param[in] p_definition Target and component selection.
        /// @param[in] p_parameters Working boundary inputs.
        /// @param[in] p_runtime Assembly providing the coordinate numbering.
        BoundaryConditionRpRuntime(const BoundaryConditionRpDefinition &p_definition,
                                 const BoundaryConditionRpParameters &p_parameters, const AssemblyRuntime &p_runtime);
    };

    /// Reference-point boundary inputs preparing independent prescribed-coordinate calculations.
    class BoundaryConditionRp final : public BaseBoundary
    {
    public:
        using Model = BoundaryConditionRp; ///< Concrete model.
        using Definition = BoundaryConditionRpDefinition; ///< Persistent inputs.
        using Parameters = BoundaryConditionRpParameters; ///< Working inputs.
        using Runtime = BoundaryConditionRpRuntime; ///< Prepared snapshot.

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

        /// Builds and registers this component on the assembly device.
        /// @param[in] p_runtime Assembly snapshot resolving the component's targets.
        /// @return Snapshot shared with the assembly.
        std::shared_ptr<BoundaryRuntime> build_runtimes(const AssemblyRuntime &p_runtime) override
        {
            const auto runtime = std::make_shared<Runtime>(
                this->get_definition(), this->m_parameters, p_runtime);
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

    private:
        std::shared_ptr<const BoundaryConditionRpDefinition> m_definiition; ///< Retained topology.
        BoundaryConditionRpParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<BoundaryConditionRpRuntime>> m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit BoundaryConditionRp(std::shared_ptr<const BoundaryConditionRpDefinition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct BoundaryConditionRpDefinition;
    };
}  // namespace torchfea
