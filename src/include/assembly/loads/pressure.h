#pragma once

#include "assembly/loads/base.h"
#include "part/surface/base_surface.h"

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

        /// Copies each field into independent CPU storage while preserving its graph.
        ///
        /// @param[in] p_source Load inputs to copy.
        PressureParameters(const PressureParameters &p_source)
            : PressureParameters(p_source.clone()) {}

        /// Transfers the source tensor handles without copying data.
        PressureParameters(PressureParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this record.
        ///
        /// @return This updated parameter record.
        PressureParameters &operator=(PressureParameters &&) noexcept = default;

        /// Replaces the fields with independent copies retaining their autograd history.
        ///
        /// @param[in] p_source Load inputs to copy.
        /// @return This updated parameter record.
        PressureParameters &operator=(const PressureParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Freezes the follower pressure targets for a saved work condition without retaining the analysis graph.
        ///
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

        /// Writes the persistent fields of PressureParameters in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores PressureParameters from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadParameters> deserialize(archive::Reader &p_in);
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

        /// Creates the follower pressure model for this selection. Work conditions supply the load values.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<BaseLoad> create_component() const override;

        /// Writes the persistent fields of PressureDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores PressureDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadDefinition> deserialize(archive::Reader &p_in);
    };

    /// Follower-pressure calculations with shared reference surfaces and independent load state.
    class PressureRuntime final : public BaseLoadRuntime
    {
    public:
        using Model = Pressure; ///< Model preparing this snapshot.

        std::vector<std::weak_ptr<const BaseSurfaceRuntime>>
            m_surfaces_runtime;                   ///< Part-owned reference surface calculations.
        torch::Tensor m_rotation_matrix;  ///< Instance reference rotation [3,3], retaining placement graphs.
        torch::Tensor m_translation;      ///< Instance reference translation [3], retaining placement graphs.
        int64_t m_offset = 0;             ///< Instance start in the full displacement vector.
        torch::Tensor m_force_indices;          ///< Full coordinates of distinct loaded nodes.
        torch::Tensor m_index_force_coalesce;   ///< Local [face,a] to loaded node across all face groups.
        torch::Tensor m_tangent_indices;        ///< One 3x3 COO block per loaded node pair.
        torch::Tensor m_index_matrix_coalesce;  ///< Local [face,a,b] to unique node-pair block.

        /// Activates the three translations of every node on the loaded instance surface.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Retains the shared part surface blocks selected by this pressure component.
        ///
        /// @return Read-only T3, T6, Q4 or Q8 blocks; empty before the first successful update.
        std::vector<std::shared_ptr<const BaseSurfaceRuntime>> get_surfaces() const;

        /// Copies the current pressure into prepared runtime storage without changing model parameters.
        ///
        /// @param[in] p_parameters Scalar floating pressure inputs; prepare geometry before applying them.
        void set_work_condition(const LoadParameters &p_parameters) override;

        /// Multiplies the oriented volume integral of the deformed surface by negative pressure.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Scalar component potential energy retaining its design-input graph.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Integrates follower pressure on the current surface and sums contributions at shared nodes.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Unassembled force indices and values in full coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Differentiates the pressure forces with respect to the current surface coordinates.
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
        std::shared_ptr<const PressureDefinition> m_load_def; ///< Target selection shared by numbering and geometry.
        PressureParameters m_parameters; ///< Initial inputs consumed during geometry preparation.

        /// Retains the load targets for coordinate activation before geometry preparation.
        ///
        /// @param[in] p_device Calculation device.
        /// @param[in] p_definition Immutable selection shared with the model.
        /// @param[in] p_parameters Initial inputs copied with their design graph.
        PressureRuntime(torch::Device p_device, std::shared_ptr<const PressureDefinition> p_definition,
                        const PressureParameters &p_parameters)
            : BaseLoadRuntime(p_device), m_load_def(std::move(p_definition)),
              m_parameters(p_parameters.clone())
        {
            TORCH_CHECK(this->m_load_def, "Missing Pressure definition.");
        }

        /// Reconstructs the current nodal positions of one pressure surface group.
        ///
        /// @param[in] p_surface Part-reference face geometry and part-local displacement indices.
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Current face coordinates [face,node,3], retaining input graphs.
        torch::Tensor _positions(const BaseSurfaceRuntime &p_surface, const torch::Tensor &p_rgc) const;

        /// Integrates the original surface-volume derivatives for all selected face groups.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @param[in] p_tangent Whether to include the consistent tangent coefficients.
        /// @return Unassembled force and optional tangent in full coordinates, retaining input graphs.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;

        /// Resolves the numbered instance surface and applies the initial pressure.
        void initialize() override;

        /// Shares placement and surface data while isolating pressure updates.
        ///
        /// @return Worker-owned pressure runtime.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<PressureRuntime>(*this);
        }

        friend class Pressure;
    };

    /// Pressure applied to an oriented instance surface during assembly.
    class Pressure final : public BaseLoad
    {
    public:
        using Model = Pressure; ///< Concrete model.
        using Definition = PressureDefinition; ///< Persistent inputs.
        using Parameters = PressureParameters; ///< Working inputs.
        using Runtime = PressureRuntime; ///< Prepared snapshot.

        /// Reads the follower pressure target selection independently of the active work condition.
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

        /// Accesses the existing follower pressure runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared follower pressure for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's follower pressure runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const PressureDefinition> m_definiition; ///< Retained topology.
        PressureParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<PressureRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the follower pressure selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Pressure(std::shared_ptr<const PressureDefinition> p_definition)
            : m_definiition(std::move(p_definition)) {}

        /// Registers the load on this device before any global coordinates are assigned.
        ///
        /// @param[in] p_device Calculation device.
        /// @return Lightweight load runtime.
        std::shared_ptr<BaseLoadRuntime> create_runtime(torch::Device p_device) override
        {
            const auto runtime = std::shared_ptr<Runtime>(
                new Runtime(p_device, this->m_definiition, this->m_parameters));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        friend struct PressureDefinition;
    };
}  // namespace torchfea
