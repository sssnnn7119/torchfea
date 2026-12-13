#pragma once

#include "assembly/loads/base.h"

#include <string>
#include <unordered_map>

namespace torchfea
{
    class PenaltyDof;

    /// Scalar penalty on one local full coordinate. Fields follow Jacobian column order.
    struct PenaltyDofParameters final : LoadParameters
    {
        using Model = PenaltyDof; ///< Model accepting these targets.

        torch::Tensor m_k; ///< Scalar stiffness.
        torch::Tensor m_target; ///< Prescribed scalar coordinate.

        /// Pairs a scalar stiffness with the displacement or rotation it penalizes.
        ///
        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_target Prescribed scalar coordinate.
        explicit PenaltyDofParameters(const torch::Tensor &p_k = {}, const torch::Tensor &p_target = {})
        {
            this->m_k = _clone_tensor(p_k);
            this->m_target = _clone_tensor(p_target);
        }

        /// Copies each field into independent CPU storage while preserving its graph.
        ///
        /// @param[in] p_source Load inputs to copy.
        PenaltyDofParameters(const PenaltyDofParameters &p_source)
            : PenaltyDofParameters(p_source.clone()) {}

        /// Transfers the source tensor handles without copying data.
        PenaltyDofParameters(PenaltyDofParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this record.
        ///
        /// @return This updated parameter record.
        PenaltyDofParameters &operator=(PenaltyDofParameters &&) noexcept = default;

        /// Replaces the fields with independent copies retaining their autograd history.
        ///
        /// @param[in] p_source Load inputs to copy.
        /// @return This updated parameter record.
        PenaltyDofParameters &operator=(const PenaltyDofParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Freezes the coordinate penalty targets for a saved work condition without retaining the analysis graph.
        ///
        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<PenaltyDofParameters>(_detach_tensor(this->m_k),
                                                          _detach_tensor(this->m_target));
        }

        /// Copies the coordinate penalty fields into independent storage while preserving their gradient history.
        ///
        /// @return Independent working inputs retaining the source graph.
        PenaltyDofParameters clone() const { return PenaltyDofParameters(this->m_k, this->m_target); }

        /// Writes the persistent fields of PenaltyDofParameters in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores PenaltyDofParameters from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadParameters> deserialize(archive::Reader &p_in);
    };

    /// Scalar penalty on one local full coordinate.
    struct PenaltyDofDefinition final : LoadDefinition, std::enable_shared_from_this<PenaltyDofDefinition>
    {
        using Model = PenaltyDof; ///< Model created by this definition.

        std::string m_obj_name; ///< Instance or reference point name.
        int64_t m_local_dof; ///< Zero-based local full coordinate.
        std::string m_obj_type; ///< Target kind: auto, instance or rp.

        /// Selects one local displacement or rotation for a scalar penalty.
        ///
        /// @param[in] p_obj_name Instance or reference point name.
        /// @param[in] p_local_dof Zero-based local full coordinate.
        /// @param[in] p_obj_type Target kind: auto, instance or rp.
        explicit PenaltyDofDefinition(std::string p_obj_name, int64_t p_local_dof, std::string p_obj_type = "auto")
        {
            this->m_obj_name = std::move(p_obj_name);
            this->m_local_dof = p_local_dof;
            this->m_obj_type = std::move(p_obj_type);
        }

        /// Creates the coordinate penalty model for this selection. Work conditions supply the load values.
        ///
        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;

        /// Writes the persistent fields of PenaltyDofDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores PenaltyDofDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared geometry and per-worker inputs for PenaltyDof.
    class PenaltyDofRuntime final : public BaseLoadRuntime
    {
    public:
        using Model = PenaltyDof; ///< Owner of this runtime.

        /// Activates the single local component selected by the penalty after mapping it to the assembly mask.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Stores the current stiffness and target in load-Jacobian column order.
        ///
        /// @param[in] p_parameters Load values for the current trial, after any interpolation.
        void set_work_condition(const LoadParameters &p_parameters) override;

        /// Ramps stiffness from zero at the root while keeping its target fixed. Later steps interpolate both
        /// fields.
        ///
        /// @param[in] p_start Parent inputs, null at the root.
        /// @param[in] p_target Requested inputs.
        /// @param[in] p_alpha Absolute trial fraction in [0,1] for this step.
        /// @return Current load inputs.
        std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     double p_alpha) const override;

        /// Returns the negative quadratic penalty for deviation from the prescribed scalar target.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Scalar load contribution subtracted from the internal energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Evaluates the restoring force or moment that drives the selected coordinate toward its target.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Pairs the scalar restoring force with its single diagonal derivative.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Full force entries and their COO derivative with respect to RGC.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        std::shared_ptr<const PenaltyDofDefinition> m_load_def; ///< Target selection shared by numbering and geometry.
        PenaltyDofParameters m_parameters; ///< Initial inputs consumed during geometry preparation.

        /// Retains the load targets for coordinate activation before geometry preparation.
        ///
        /// @param[in] p_device Calculation device.
        /// @param[in] p_definition Immutable selection shared with the model.
        /// @param[in] p_parameters Initial inputs copied with their design graph.
        PenaltyDofRuntime(torch::Device p_device, std::shared_ptr<const PenaltyDofDefinition> p_definition,
                          const PenaltyDofParameters &p_parameters)
            : BaseLoadRuntime(p_device), m_load_def(std::move(p_definition)),
              m_parameters(p_parameters.clone())
        {
            TORCH_CHECK(this->m_load_def, "Missing PenaltyDof definition.");
        }

        /// Resolves the selected local coordinate in the owning assembly.
        ///
        /// @return Validated full-coordinate index of the penalty target.
        int64_t _get_index() const;
        torch::Tensor m_force_indices; ///< Active full coordinates.

        /// Resolves the target into a full displacement index and a diagonal tangent entry.
        void initialize() override;

        /// Shares the prepared coordinate penalty geometry while isolating subsequent work-condition updates.
        ///
        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<PenaltyDofRuntime>(*this);
        }

        friend class PenaltyDof;
    };

    /// Scalar penalty on one local full coordinate.
    class PenaltyDof final : public BaseLoad
    {
    public:
        using Model = PenaltyDof; ///< Concrete model.
        using Definition = PenaltyDofDefinition; ///< Persistent inputs.
        using Parameters = PenaltyDofParameters; ///< Working inputs.
        using Runtime = PenaltyDofRuntime; ///< Prepared snapshot.

        /// Reads the coordinate penalty target selection independently of the active work condition.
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

        /// Accesses the existing coordinate penalty runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared coordinate penalty for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's coordinate penalty runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const PenaltyDofDefinition> m_definiition; ///< Retained topology.
        PenaltyDofParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<PenaltyDofRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the coordinate penalty selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit PenaltyDof(std::shared_ptr<const PenaltyDofDefinition> p_definition)
            : m_definiition(std::move(p_definition))
        {
        }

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

        friend struct PenaltyDofDefinition;
    };
} // namespace torchfea
