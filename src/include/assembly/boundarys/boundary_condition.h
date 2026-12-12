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

        /// @return Independent working parameters.
        BoundaryConditionParameters clone() const { return *this; }

        /// @return Independent initial parameters.
        BoundaryConditionParameters detached() const { return *this; }
    };

    /// Zero prescribed displacements on selected local components of a node set.
    struct BoundaryConditionDefinition final : BoundaryDefinition, std::enable_shared_from_this<BoundaryConditionDefinition>
    {
        using Model = BoundaryCondition; ///< Model created by this definition.

        BoundaryConditionParameters m_parameters; ///< Initial component inputs.
        std::string m_instance;             ///< Target instance.
        std::string m_set;                  ///< Target node set.
        std::vector<int64_t> m_components;  ///< Zero-based Cartesian component numbers.

        /// Selects node-set displacement components fixed at zero.
        ///
        /// @param[in] p_instance Name of target instance.
        /// @param[in] p_set Name of local node set.
        /// @param[in] p_components Cartesian components to eliminate.
        BoundaryConditionDefinition(std::string p_instance, std::string p_set,
                                    std::vector<int64_t> p_components = {0, 1, 2})
            : m_instance(std::move(p_instance)), m_set(std::move(p_set)),
              m_components(std::move(p_components))
        {
        }

        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseBoundary> create_component() const override;
    };

    /// Resolved full-coordinate indices for BoundaryCondition.
    class BoundaryConditionRuntime final : public BoundaryRuntime
    {
    public:
        using Model = BoundaryCondition; ///< Model preparing this snapshot.

        /// @param[in] p_definition Target and component selection.
        /// @param[in] p_parameters Working boundary inputs.
        /// @param[in] p_runtime Assembly providing the coordinate numbering.
        BoundaryConditionRuntime(const BoundaryConditionDefinition &p_definition,
                                 const BoundaryConditionParameters &p_parameters, const AssemblyRuntime &p_runtime);
    };

    /// Node-set boundary inputs preparing independent prescribed-coordinate calculations.
    class BoundaryCondition final : public BaseBoundary
    {
    public:
        using Model = BoundaryCondition; ///< Concrete model.
        using Definition = BoundaryConditionDefinition; ///< Persistent inputs.
        using Parameters = BoundaryConditionParameters; ///< Working inputs.
        using Runtime = BoundaryConditionRuntime; ///< Prepared snapshot.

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
        std::shared_ptr<const BoundaryConditionDefinition> m_definiition; ///< Retained topology.
        BoundaryConditionParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<BoundaryConditionRuntime>> m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit BoundaryCondition(std::shared_ptr<const BoundaryConditionDefinition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct BoundaryConditionDefinition;
    };
}  // namespace torchfea
