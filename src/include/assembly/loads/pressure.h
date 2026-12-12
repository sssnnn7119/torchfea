#pragma once

#include "assembly/loads/base.h"
#include "part/elements/dimension3/surfaces/base_surface.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace torchfea
{
    class Pressure;

    struct PressureParameters;

    /// Uniform follower pressure.
    struct PressureParameters final : LoadParameters
    {
        using Model = Pressure; ///< Model accepting these inputs.

        torch::Tensor m_pressure;  ///< Positive inward pressure.

        /// Copies the optional pressure magnitude into isolated storage.
        ///
        /// @param[in] p_pressure Scalar pressure tensor.
        explicit PressureParameters(const torch::Tensor &p_pressure = {})
            : m_pressure(_clone_tensor(p_pressure))
        {
        }

        /// @return Independent pressure target without a computation graph.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<PressureParameters>(_detach_tensor(this->m_pressure));
        }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Independent pressure magnitude retaining its autograd graph.
        PressureParameters clone() const
        {
            return PressureParameters(this->m_pressure);
        }
    };

    /// Selects an oriented surface of an instance.
    struct PressureDefinition final : LoadDefinition, std::enable_shared_from_this<PressureDefinition>
    {
        using Model = Pressure; ///< Model created by this definition.

        std::string m_instance_name;  ///< Target instance.
        std::string m_surface_name;   ///< Face set on its part.

        /// Selects an element-based surface for a pressure load.
        ///
        /// @param[in] p_instance_name Registered instance.
        /// @param[in] p_surface_name Registered element-label groups and Abaqus face numbers.
        PressureDefinition(std::string p_instance_name, std::string p_surface_name)
            : m_instance_name(std::move(p_instance_name)), m_surface_name(std::move(p_surface_name))
        {
        }

        using LoadDefinition::create_component;

        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseLoad> create_component() const override;
    };

    /// Standalone follower-pressure calculations with shared reference surfaces and independent load state.
    class PressureRuntime final : public BaseLoadRuntime
    {
    public:
        using Model = Pressure; ///< Model preparing this snapshot.

        std::vector<std::shared_ptr<const SurfaceRuntime>>
            m_surfaces_runtime;                   ///< Part-owned reference surface calculations.
        torch::Tensor m_rotation_matrix;  ///< Instance reference rotation [3,3], retaining placement graphs.
        torch::Tensor m_translation;      ///< Instance reference translation [3], retaining placement graphs.
        int64_t m_offset = 0;             ///< Instance start in the full displacement vector.
        torch::Tensor m_force_indices;          ///< Full coordinates of distinct loaded nodes.
        torch::Tensor m_index_force_coalesce;   ///< Local [face,a] to loaded node across all face groups.
        torch::Tensor m_tangent_indices;        ///< One 3x3 COO block per loaded node pair.
        torch::Tensor m_index_matrix_coalesce;  ///< Local [face,a,b] to unique node-pair block.
        torch::Tensor m_pressure;  ///< Independent float64 scalar pressure on the runtime device, with graph.

        /// Prepares standalone pressure geometry and optional initial pressure inputs.
        ///
        /// @param[in] p_definition Instance and part-surface selection read during preparation.
        /// @param[in] p_parameters Initial pressure input, optionally undefined until a work condition.
        /// @param[in] p_runtime Assembly providing independent placement and surface snapshots.
        PressureRuntime(const PressureDefinition &p_definition, const PressureParameters &p_parameters,
                    const AssemblyRuntime &p_runtime);

        /// Retains the shared part surface blocks selected by this pressure component.
        ///
        /// @return Read-only T3, T6, Q4 or Q8 blocks; empty before the first successful update.
        std::vector<std::shared_ptr<const SurfaceRuntime>> get_surfaces() const;

        /// Shares placement and surface data while isolating pressure updates.
        ///
        /// @return Worker-owned pressure runtime.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<PressureRuntime>(*this);
        }

        /// Copies the current pressure into prepared runtime storage without changing model parameters.
        ///
        /// @param[in] p_parameters Scalar floating pressure inputs; prepare geometry before applying them.
        void set_work_condition(const LoadParameters &p_parameters) override;

        /// @return One independent pressure variable for this work condition's Jacobian.
        torch::Tensor enable_parameter_gradients() override
        {
            const auto pressure = this->m_pressure.detach().clone().reshape({1}).requires_grad_(true);
            this->m_pressure = pressure.reshape({});
            return pressure;
        }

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

        /// Interpolates absolute load parameters from the parent to the target condition.
        ///
        /// @param[in] p_start Parent load parameters, null for a root loading step.
        /// @param[in] p_target Absolute target load parameters of the same concrete load type.
        /// @param[in] p_alpha Absolute parent-to-target continuation fraction in [0,1].
        /// @return Graph-connected current load parameters in an independently owned record.
        std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     double p_alpha) const override;

    private:
        /// Reconstructs the current nodal positions of one pressure surface group.
        ///
        /// @param[in] p_surface Part-reference face geometry and part-local displacement indices.
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Current face coordinates [face,node,3], retaining input graphs.
        torch::Tensor _positions(const SurfaceRuntime &p_surface, const torch::Tensor &p_rgc) const;

        /// Integrates the original surface-volume derivatives for all selected face groups.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @param[in] p_tangent Whether to include the consistent tangent coefficients.
        /// @return Unassembled force and optional tangent in full coordinates, retaining input graphs.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;
    };

    /// Pressure model inputs preparing standalone oriented-surface calculations.
    class Pressure final : public BaseLoad
    {
    public:
        using Model = Pressure; ///< Concrete model.
        using Definition = PressureDefinition; ///< Persistent inputs.
        using Parameters = PressureParameters; ///< Working inputs.
        using Runtime = PressureRuntime; ///< Prepared snapshot.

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
        std::shared_ptr<BaseLoadRuntime> build_runtimes(const AssemblyRuntime &p_runtime) override
        {
            const auto runtime = std::make_shared<Runtime>(
                this->get_definition(), this->m_parameters, p_runtime);
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

    private:
        std::shared_ptr<const PressureDefinition> m_definiition; ///< Retained topology.
        PressureParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<PressureRuntime>> m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Pressure(std::shared_ptr<const PressureDefinition> p_definition)
            : m_definiition(std::move(p_definition)) {}

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct PressureDefinition;
    };
}  // namespace torchfea
