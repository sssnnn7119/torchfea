#pragma once

#include "assembly/loads/base.h"

#include <string>
#include <unordered_map>

namespace torchfea
{
    class ConcentrateForce;

    /// Concentrated force on a reference point. Fields follow Jacobian column order.
    struct ConcentrateForceParameters final : LoadParameters
    {
        using Model = ConcentrateForce; ///< Model accepting these targets.

        torch::Tensor m_force; ///< Global force [3].

        /// Copies the three global force components for one work condition.
        ///
        /// @param[in] p_force Global force [3].
        explicit ConcentrateForceParameters(const torch::Tensor &p_force = {})
        {
            this->m_force = _clone_tensor(p_force);
        }

        /// Copies each field into independent CPU storage while preserving its graph.
        ///
        /// @param[in] p_source Load inputs to copy.
        ConcentrateForceParameters(const ConcentrateForceParameters &p_source)
            : ConcentrateForceParameters(p_source.clone()) {}

        /// Transfers the source tensor handles without copying data.
        ConcentrateForceParameters(ConcentrateForceParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this record.
        ///
        /// @return This updated parameter record.
        ConcentrateForceParameters &operator=(ConcentrateForceParameters &&) noexcept = default;

        /// Replaces the fields with independent copies retaining their autograd history.
        ///
        /// @param[in] p_source Load inputs to copy.
        /// @return This updated parameter record.
        ConcentrateForceParameters &operator=(const ConcentrateForceParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Freezes the concentrated force targets for a saved work condition without retaining the analysis graph.
        ///
        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<ConcentrateForceParameters>(_detach_tensor(this->m_force));
        }

        /// Copies the concentrated force fields into independent storage while preserving their gradient history.
        ///
        /// @return Independent working inputs retaining the source graph.
        ConcentrateForceParameters clone() const { return ConcentrateForceParameters(this->m_force); }

        /// Writes the persistent fields of ConcentrateForceParameters in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores ConcentrateForceParameters from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadParameters> deserialize(archive::Reader &p_in);
    };

    /// Concentrated force on a reference point.
    struct ConcentrateForceDefinition final : LoadDefinition,
                                              std::enable_shared_from_this<ConcentrateForceDefinition>
    {
        using Model = ConcentrateForce; ///< Model created by this definition.

        std::string m_rp_name; ///< Reference point name.

        /// Selects the reference point that receives a force in global coordinates.
        ///
        /// @param[in] p_rp_name Reference point name.
        explicit ConcentrateForceDefinition(std::string p_rp_name) { this->m_rp_name = std::move(p_rp_name); }

        /// Creates the concentrated force model for this selection. Work conditions supply the load values.
        ///
        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;

        /// Writes the persistent fields of ConcentrateForceDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores ConcentrateForceDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared geometry and per-worker inputs for ConcentrateForce.
    class ConcentrateForceRuntime final : public BaseLoadRuntime
    {
    public:
        using Model = ConcentrateForce; ///< Owner of this runtime.

        /// Activates all three translations of the loaded reference point, including axes with zero force.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Sets the three global force components on the reference point for the current trial.
        ///
        /// @param[in] p_parameters Load values for the current trial, after any interpolation.
        void set_work_condition(const LoadParameters &p_parameters) override;

        /// Interpolates the concentrated force from the parent value, starting at zero for a root step.
        ///
        /// @param[in] p_start Parent inputs, null at the root.
        /// @param[in] p_target Requested inputs.
        /// @param[in] p_alpha Absolute trial fraction in [0,1] for this step.
        /// @return Current load inputs.
        std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     double p_alpha) const override;

        /// Computes the work of the applied force through the reference point translation.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Scalar load contribution subtracted from the internal energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Places the applied force on the reference point's three translation rows.
        ///
        /// @param[in] p_rgc Unused because the applied load is independent of displacement.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Returns the prescribed force and an empty tangent because the force is displacement independent.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Full force entries and their COO derivative with respect to RGC.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        std::shared_ptr<const ConcentrateForceDefinition> m_load_def; ///< Target selection shared by numbering and geometry.
        ConcentrateForceParameters m_parameters; ///< Initial inputs consumed during geometry preparation.
        torch::Tensor m_force_indices; ///< Active full coordinates.

        /// Retains the load targets for coordinate activation before geometry preparation.
        ///
        /// @param[in] p_device Calculation device.
        /// @param[in] p_definition Immutable selection shared with the model.
        /// @param[in] p_parameters Initial inputs copied with their design graph.
        ConcentrateForceRuntime(torch::Device p_device, std::shared_ptr<const ConcentrateForceDefinition> p_definition,
                                const ConcentrateForceParameters &p_parameters)
            : BaseLoadRuntime(p_device), m_load_def(std::move(p_definition)),
              m_parameters(p_parameters.clone())
        {
            TORCH_CHECK(this->m_load_def, "Missing ConcentrateForce definition.");
        }

        /// Locates the three translation rows that receive the force.
        void initialize() override;

        /// Shares the prepared concentrated force geometry while isolating subsequent work-condition updates.
        ///
        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<ConcentrateForceRuntime>(*this);
        }

        friend class ConcentrateForce;
    };

    /// Concentrated force on a reference point.
    class ConcentrateForce final : public BaseLoad
    {
    public:
        using Model = ConcentrateForce; ///< Concrete model.
        using Definition = ConcentrateForceDefinition; ///< Persistent inputs.
        using Parameters = ConcentrateForceParameters; ///< Working inputs.
        using Runtime = ConcentrateForceRuntime; ///< Prepared snapshot.

        /// Reads the concentrated force target selection independently of the active work condition.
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

        /// Accesses the existing concentrated force runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared concentrated force for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's concentrated force runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const ConcentrateForceDefinition> m_definiition; ///< Retained topology.
        ConcentrateForceParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<ConcentrateForceRuntime>>
            m_runtimes; ///< Snapshots by device.

        /// Retains the concentrated force selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit ConcentrateForce(std::shared_ptr<const ConcentrateForceDefinition> p_definition)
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

        friend struct ConcentrateForceDefinition;
    };
} // namespace torchfea
