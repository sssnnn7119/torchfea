#pragma once

#include "assembly/loads/base.h"

#include <string>
#include <unordered_map>

namespace torchfea
{
    class BodyForce;

    /// Uniform volume force in global coordinates. Fields follow Jacobian column order.
    struct BodyForceParameters final : LoadParameters
    {
        using Model = BodyForce; ///< Model accepting these targets.

        torch::Tensor m_force_density; ///< Force per reference volume [3].

        /// Copies the global force per unit reference volume for one work condition.
        ///
        /// @param[in] p_force_density Force per reference volume [3].
        explicit BodyForceParameters(const torch::Tensor &p_force_density = torch::tensor({0., 0., -9.81e-6},
                                                                                          torch::kDouble))
        {
            this->m_force_density = _clone_tensor(p_force_density);
        }

        /// Copies each field into independent CPU storage while preserving its graph.
        ///
        /// @param[in] p_source Load inputs to copy.
        BodyForceParameters(const BodyForceParameters &p_source)
            : BodyForceParameters(p_source.clone()) {}

        /// Transfers the source tensor handles without copying data.
        BodyForceParameters(BodyForceParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this record.
        ///
        /// @return This updated parameter record.
        BodyForceParameters &operator=(BodyForceParameters &&) noexcept = default;

        /// Replaces the fields with independent copies retaining their autograd history.
        ///
        /// @param[in] p_source Load inputs to copy.
        /// @return This updated parameter record.
        BodyForceParameters &operator=(const BodyForceParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Freezes the body force targets for a saved work condition without retaining the analysis graph.
        ///
        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<BodyForceParameters>(_detach_tensor(this->m_force_density));
        }

        /// Copies the body force fields into independent storage while preserving their gradient history.
        ///
        /// @return Independent working inputs retaining the source graph.
        BodyForceParameters clone() const { return BodyForceParameters(this->m_force_density); }

        /// Writes the persistent fields of BodyForceParameters in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores BodyForceParameters from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadParameters> deserialize(archive::Reader &p_in);
    };

    /// Uniform volume force in global coordinates.
    struct BodyForceDefinition final : LoadDefinition, std::enable_shared_from_this<BodyForceDefinition>
    {
        using Model = BodyForce; ///< Model created by this definition.

        std::string m_instance_name; ///< Instance name.
        std::string m_element_name; ///< Solid block name.

        /// Selects the volume element block of one instance to receive the body force.
        ///
        /// @param[in] p_instance_name Instance name.
        /// @param[in] p_element_name Solid block name.
        explicit BodyForceDefinition(std::string p_instance_name, std::string p_element_name)
        {
            this->m_instance_name = std::move(p_instance_name);
            this->m_element_name = std::move(p_element_name);
        }

        /// Creates the body force model for this selection. Work conditions supply the load values.
        ///
        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;

        /// Writes the persistent fields of BodyForceDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores BodyForceDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared geometry and per-worker inputs for BodyForce.
    class BodyForceRuntime final : public BaseLoadRuntime
    {
    public:
        using Model = BodyForce; ///< Owner of this runtime.

        /// Activates the translations used by the selected volume element block on its target instance.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Sets the global force density used with the cached reference-volume weights.
        ///
        /// @param[in] p_parameters Load values for the current trial, after any interpolation.
        void set_work_condition(const LoadParameters &p_parameters) override;

        /// Interpolates the body force from the parent value, starting at zero for a root step.
        ///
        /// @param[in] p_start Parent inputs, null at the root.
        /// @param[in] p_target Requested inputs.
        /// @param[in] p_alpha Absolute trial fraction in [0,1] for this step.
        /// @return Current load inputs.
        std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     double p_alpha) const override;

        /// Computes the work of the integrated body forces at the current nodal positions.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Scalar load contribution subtracted from the internal energy.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Distributes the current force density to nodes using the integrated reference volume.
        ///
        /// @param[in] p_rgc Unused because the applied load is independent of displacement.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Returns the integrated body force and an empty tangent because the reference volumes are fixed.
        ///
        /// @param[in] p_rgc Flat float64 displacements in assembly RGC order on the runtime device.
        /// @return Full force entries and their COO derivative with respect to RGC.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        std::shared_ptr<const BodyForceDefinition> m_load_def; ///< Target selection shared by numbering and geometry.
        BodyForceParameters m_parameters; ///< Initial inputs consumed during geometry preparation.
        torch::Tensor m_force_indices; ///< Active full coordinates.
        torch::Tensor m_volume; ///< Integrated shape function for each distinct loaded node.
        torch::Tensor m_reference; ///< Global reference positions in force order.

        /// Retains the load targets for coordinate activation before geometry preparation.
        ///
        /// @param[in] p_device Calculation device.
        /// @param[in] p_definition Immutable selection shared with the model.
        /// @param[in] p_parameters Initial inputs copied with their design graph.
        BodyForceRuntime(torch::Device p_device, std::shared_ptr<const BodyForceDefinition> p_definition,
                         const BodyForceParameters &p_parameters)
            : BaseLoadRuntime(p_device), m_load_def(std::move(p_definition)),
              m_parameters(p_parameters.clone())
        {
            TORCH_CHECK(this->m_load_def, "Missing BodyForce definition.");
        }

        /// Integrates shape functions over the reference volume and combines the weights at shared nodes.
        void initialize() override;

        /// Shares the prepared body force geometry while isolating subsequent work-condition updates.
        ///
        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<BodyForceRuntime>(*this);
        }

        friend class BodyForce;
    };

    /// Uniform volume force in global coordinates.
    class BodyForce final : public BaseLoad
    {
    public:
        using Model = BodyForce; ///< Concrete model.
        using Definition = BodyForceDefinition; ///< Persistent inputs.
        using Parameters = BodyForceParameters; ///< Working inputs.
        using Runtime = BodyForceRuntime; ///< Prepared snapshot.

        /// Reads the body force target selection independently of the active work condition.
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

        /// Accesses the existing body force runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared body force for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's body force runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const BodyForceDefinition> m_definiition; ///< Retained topology.
        BodyForceParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<BodyForceRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the body force selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit BodyForce(std::shared_ptr<const BodyForceDefinition> p_definition)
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

        friend struct BodyForceDefinition;
    };
} // namespace torchfea
