#pragma once

#include "assembly/loads/penalty_joint.h"

#include <string>
#include <unordered_map>

namespace torchfea
{
    class SphericalJoint;

    /// Spherical joint with free relative rotation. Fields follow Jacobian column order.
    struct SphericalJointParameters final : PenaltyJointParameters
    {
        using Model = SphericalJoint; ///< Model accepting these targets.

        /// Sets the point and stiffness used to penalize relative translation.
        ///
        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_connection_point Global connection position [3].
        explicit SphericalJointParameters(const torch::Tensor &p_k = {},
                                          const torch::Tensor &p_connection_point = {})
        {
            this->m_k = _clone_tensor(p_k);
            this->m_connection_point = _clone_tensor(p_connection_point);
        }

        /// Copies each field into independent CPU storage while preserving its graph.
        ///
        /// @param[in] p_source Load inputs to copy.
        SphericalJointParameters(const SphericalJointParameters &p_source)
            : SphericalJointParameters(p_source.clone()) {}

        /// Transfers the source tensor handles without copying data.
        SphericalJointParameters(SphericalJointParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this record.
        ///
        /// @return This updated parameter record.
        SphericalJointParameters &operator=(SphericalJointParameters &&) noexcept = default;

        /// Replaces the fields with independent copies retaining their autograd history.
        ///
        /// @param[in] p_source Load inputs to copy.
        /// @return This updated parameter record.
        SphericalJointParameters &operator=(const SphericalJointParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Freezes the spherical joint targets for a saved work condition without retaining the analysis graph.
        ///
        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<SphericalJointParameters>(_detach_tensor(this->m_k),
                                                              _detach_tensor(this->m_connection_point));
        }

        /// Copies the spherical joint fields into independent storage while preserving their gradient history.
        ///
        /// @return Independent working inputs retaining the source graph.
        SphericalJointParameters clone() const
        {
            return SphericalJointParameters(this->m_k, this->m_connection_point);
        }

        /// Writes the persistent fields of SphericalJointParameters in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores SphericalJointParameters from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadParameters> deserialize(archive::Reader &p_in);
    };

    /// Spherical joint with free relative rotation.
    struct SphericalJointDefinition final : PenaltyJointDefinition,
                                            std::enable_shared_from_this<SphericalJointDefinition>
    {
        using Model = SphericalJoint; ///< Model created by this definition.

        /// Links two reference points at a common center while allowing relative rotation.
        ///
        /// @param[in] p_rp_name1 First reference point.
        /// @param[in] p_rp_name2 Second reference point.
        explicit SphericalJointDefinition(std::string p_rp_name1, std::string p_rp_name2)
        {
            this->m_rp_name1 = std::move(p_rp_name1);
            this->m_rp_name2 = std::move(p_rp_name2);
        }

        /// Creates the spherical joint model for this selection. Work conditions supply the load values.
        ///
        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;

        /// Writes the persistent fields of SphericalJointDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores SphericalJointDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared geometry and per-worker inputs for SphericalJoint.
    class SphericalJointRuntime final : public PenaltyJointRuntime
    {
    public:
        using Model = SphericalJoint; ///< Owner of this runtime.

        /// Sets the penalty stiffness and the global point at which the two endpoint translations must agree.
        ///
        /// @param[in] p_parameters Load values for the current trial, after any interpolation.
        void set_work_condition(const LoadParameters &p_parameters) override;

        /// Uses the full spherical joint target throughout the step, independently of the parent and trial
        /// fraction.
        ///
        /// @param[in] p_start Ignored for this passive interaction.
        /// @param[in] p_target Absolute parameters for the entire step.
        /// @param[in] p_alpha Trial fraction, ignored for this interaction.
        /// @return A parameter record with the full target values.
        std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     double p_alpha) const override;

    private:
        SphericalJointParameters m_parameters; ///< Initial inputs consumed during geometry preparation.

        /// Captures the joint endpoints and initial inputs before numbering.
        ///
        /// @param[in] p_device Calculation device.
        /// @param[in] p_definition Joint endpoint selection.
        /// @param[in] p_parameters Initial inputs copied with their design graph.
        SphericalJointRuntime(torch::Device p_device, std::shared_ptr<const SphericalJointDefinition> p_definition,
                              const SphericalJointParameters &p_parameters)
            : PenaltyJointRuntime(p_device, std::move(p_definition)), m_parameters(p_parameters.clone())
        {
        }

        /// Selects the three translations at the joint center and leaves all relative rotations free.
        ///
        /// @return Projection onto constrained relative motions.
        torch::Tensor _projector() const override;

        /// Prepares the endpoint kinematics for a translation-only penalty at the joint center.
        void initialize() override;

        /// Shares the prepared spherical joint geometry while isolating subsequent work-condition updates.
        ///
        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<SphericalJointRuntime>(*this);
        }

        friend class SphericalJoint;
    };

    /// Spherical joint with free relative rotation.
    class SphericalJoint final : public PenaltyJoint
    {
    public:
        using Model = SphericalJoint; ///< Concrete model.
        using Definition = SphericalJointDefinition; ///< Persistent inputs.
        using Parameters = SphericalJointParameters; ///< Working inputs.
        using Runtime = SphericalJointRuntime; ///< Prepared snapshot.

        /// Reads the spherical joint target selection independently of the active work condition.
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

        /// Accesses the existing spherical joint runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared spherical joint for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's spherical joint runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const SphericalJointDefinition> m_definiition; ///< Retained topology.
        SphericalJointParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<SphericalJointRuntime>>
            m_runtimes; ///< Snapshots by device.

        /// Retains the spherical joint selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit SphericalJoint(std::shared_ptr<const SphericalJointDefinition> p_definition)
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

        friend struct SphericalJointDefinition;
    };
} // namespace torchfea
