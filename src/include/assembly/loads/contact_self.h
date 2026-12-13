#pragma once

#include "assembly/loads/contact_base.h"

#include <string>
#include <unordered_map>

namespace torchfea
{
    class ContactSelf;

    /// Self-contact excluding initially adjacent faces. Fields follow Jacobian column order.
    struct ContactSelfParameters final : ContactBaseParameters
    {
        using Model = ContactSelf; ///< Model accepting these targets.

        /// Sets the repulsion and cutoff laws for pairs on the same surface.
        ///
        /// @param[in] p_penalty_distance_f Distance scale of repulsion.
        /// @param[in] p_penalty_factor_f Exponent of repulsion.
        /// @param[in] p_penalty_start_g Normal alignment transition start.
        /// @param[in] p_penalty_end_g Normal alignment transition end.
        /// @param[in] p_penalty_threshold_h Interaction cutoff distance.
        /// @param[in] p_penalty_ratio_h Relative distance transition width.
        explicit ContactSelfParameters(
            const torch::Tensor &p_penalty_distance_f = torch::tensor(1e-5, torch::kDouble),
            const torch::Tensor &p_penalty_factor_f = torch::tensor(40., torch::kDouble),
            const torch::Tensor &p_penalty_start_g = torch::tensor(-.8, torch::kDouble),
            const torch::Tensor &p_penalty_end_g = torch::tensor(-.85, torch::kDouble),
            const torch::Tensor &p_penalty_threshold_h = torch::tensor(1.5, torch::kDouble),
            const torch::Tensor &p_penalty_ratio_h = torch::tensor(.9, torch::kDouble))
        {
            this->m_penalty_distance_f = _clone_tensor(p_penalty_distance_f);
            this->m_penalty_factor_f = _clone_tensor(p_penalty_factor_f);
            this->m_penalty_start_g = _clone_tensor(p_penalty_start_g);
            this->m_penalty_end_g = _clone_tensor(p_penalty_end_g);
            this->m_penalty_threshold_h = _clone_tensor(p_penalty_threshold_h);
            this->m_penalty_ratio_h = _clone_tensor(p_penalty_ratio_h);
        }

        /// Copies each field into independent CPU storage while preserving its graph.
        ///
        /// @param[in] p_source Load inputs to copy.
        ContactSelfParameters(const ContactSelfParameters &p_source)
            : ContactSelfParameters(p_source.clone()) {}

        /// Transfers the source tensor handles without copying data.
        ContactSelfParameters(ContactSelfParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this record.
        ///
        /// @return This updated parameter record.
        ContactSelfParameters &operator=(ContactSelfParameters &&) noexcept = default;

        /// Replaces the fields with independent copies retaining their autograd history.
        ///
        /// @param[in] p_source Load inputs to copy.
        /// @return This updated parameter record.
        ContactSelfParameters &operator=(const ContactSelfParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Freezes the self-contact targets for a saved work condition without retaining the analysis graph.
        ///
        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<ContactSelfParameters>(
                _detach_tensor(this->m_penalty_distance_f), _detach_tensor(this->m_penalty_factor_f),
                _detach_tensor(this->m_penalty_start_g), _detach_tensor(this->m_penalty_end_g),
                _detach_tensor(this->m_penalty_threshold_h), _detach_tensor(this->m_penalty_ratio_h));
        }

        /// Copies the self-contact fields into independent storage while preserving their gradient history.
        ///
        /// @return Independent working inputs retaining the source graph.
        ContactSelfParameters clone() const
        {
            return ContactSelfParameters(this->m_penalty_distance_f, this->m_penalty_factor_f,
                                         this->m_penalty_start_g, this->m_penalty_end_g,
                                         this->m_penalty_threshold_h, this->m_penalty_ratio_h);
        }

        /// Writes the persistent fields of ContactSelfParameters in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores ContactSelfParameters from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadParameters> deserialize(archive::Reader &p_in);
    };

    /// Self-contact excluding initially adjacent faces.
    struct ContactSelfDefinition final : ContactBaseDefinition, std::enable_shared_from_this<ContactSelfDefinition>
    {
        using Model = ContactSelf; ///< Model created by this definition.

        std::string m_instance_name; ///< Instance name.
        std::string m_surface_name; ///< Named part surface.
        double m_ignore_min_normal; ///< Lower initial normal separation cutoff.
        double m_ignore_max_normal; ///< Upper initial normal separation cutoff.
        double m_initial_detect_ratio; ///< Self-contact search distance multiplier.

        /// Selects one surface and the rules for excluding initially adjacent faces.
        ///
        /// @param[in] p_instance_name Instance name.
        /// @param[in] p_surface_name Named part surface.
        /// @param[in] p_ignore_min_normal Lower initial normal separation cutoff.
        /// @param[in] p_ignore_max_normal Upper initial normal separation cutoff.
        /// @param[in] p_initial_detect_ratio Self-contact search distance multiplier.
        /// @param[in] p_mesh_size Search radius padding.
        /// @param[in] p_pair_batch_size Maximum active pairs per batch.
        explicit ContactSelfDefinition(std::string p_instance_name, std::string p_surface_name,
                                       double p_ignore_min_normal = .5, double p_ignore_max_normal = 1.5,
                                       double p_initial_detect_ratio = 1.5, double p_mesh_size = 1.,
                                       int64_t p_pair_batch_size = 256)
        {
            this->m_instance_name = std::move(p_instance_name);
            this->m_surface_name = std::move(p_surface_name);
            this->m_ignore_min_normal = p_ignore_min_normal;
            this->m_ignore_max_normal = p_ignore_max_normal;
            this->m_initial_detect_ratio = p_initial_detect_ratio;
            this->m_mesh_size = p_mesh_size;
            this->m_pair_batch_size = p_pair_batch_size;
        }

        /// Creates the self-contact model for this selection. Work conditions supply the load values.
        ///
        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;

        /// Writes the persistent fields of ContactSelfDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores ContactSelfDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const LoadDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared geometry and per-worker inputs for ContactSelf.
    class ContactSelfRuntime final : public ContactBaseRuntime
    {
    public:
        using Model = ContactSelf; ///< Owner of this runtime.

        /// Activates translations on the entire self-contact surface, independently of the current contact pairs.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Installs the penalty parameters used to evaluate admissible pairs on the same surface.
        ///
        /// @param[in] p_parameters Load values for the current trial, after any interpolation.
        void set_work_condition(const LoadParameters &p_parameters) override;

        /// Uses the full self-contact target throughout the step, independently of the parent and trial fraction.
        ///
        /// @param[in] p_start Ignored for this passive interaction.
        /// @param[in] p_target Absolute parameters for the entire step.
        /// @param[in] p_alpha Trial fraction, ignored for this interaction.
        /// @return A parameter record with the full target values.
        std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     double p_alpha) const override;

    private:
        std::shared_ptr<const ContactSelfDefinition> m_load_def; ///< Target selection shared by numbering and geometry.
        ContactSelfParameters m_parameters; ///< Initial inputs consumed during geometry preparation.

        /// Retains the load targets for coordinate activation before geometry preparation.
        ///
        /// @param[in] p_device Calculation device.
        /// @param[in] p_definition Immutable selection shared with the model.
        /// @param[in] p_parameters Initial inputs copied with their design graph.
        ContactSelfRuntime(torch::Device p_device, std::shared_ptr<const ContactSelfDefinition> p_definition,
                           const ContactSelfParameters &p_parameters)
            : ContactBaseRuntime(p_device, p_definition), m_load_def(std::move(p_definition)),
              m_parameters(p_parameters.clone())
        {
        }

        /// Prepares both sides of the same surface and the initial proximity filter.
        void initialize() override;

        /// Shares the prepared self-contact geometry while isolating subsequent work-condition updates.
        ///
        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<ContactSelfRuntime>(*this);
        }

        friend class ContactSelf;
    };

    /// Self-contact excluding initially adjacent faces.
    class ContactSelf final : public ContactBase
    {
    public:
        using Model = ContactSelf; ///< Concrete model.
        using Definition = ContactSelfDefinition; ///< Persistent inputs.
        using Parameters = ContactSelfParameters; ///< Working inputs.
        using Runtime = ContactSelfRuntime; ///< Prepared snapshot.

        /// Reads the self-contact target selection independently of the active work condition.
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

        /// Accesses the existing self-contact runtime for updates on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads the prepared self-contact for the requested device without rebuilding it.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Keeps this device's self-contact runtime alive across later rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const ContactSelfDefinition> m_definiition; ///< Retained topology.
        ContactSelfParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<ContactSelfRuntime>>
            m_runtimes; ///< Snapshots by device.

        /// Retains the self-contact selection until work conditions provide the numerical targets.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit ContactSelf(std::shared_ptr<const ContactSelfDefinition> p_definition)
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

        friend struct ContactSelfDefinition;
    };
} // namespace torchfea
