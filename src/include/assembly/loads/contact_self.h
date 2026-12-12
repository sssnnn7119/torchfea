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

        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<ContactSelfParameters>(
                _detach_tensor(this->m_penalty_distance_f), _detach_tensor(this->m_penalty_factor_f),
                _detach_tensor(this->m_penalty_start_g), _detach_tensor(this->m_penalty_end_g),
                _detach_tensor(this->m_penalty_threshold_h), _detach_tensor(this->m_penalty_ratio_h));
        }

        /// @return Independent working inputs retaining the source graph.
        ContactSelfParameters clone() const
        {
            return ContactSelfParameters(this->m_penalty_distance_f, this->m_penalty_factor_f,
                                         this->m_penalty_start_g, this->m_penalty_end_g,
                                         this->m_penalty_threshold_h, this->m_penalty_ratio_h);
        }
    };

    /// Self-contact excluding initially adjacent faces.
    struct ContactSelfDefinition final : ContactBaseDefinition, std::enable_shared_from_this<ContactSelfDefinition>
    {
        using Model = ContactSelf; ///< Model created by this definition.

        std::string m_instance_name; ///< Instance name.
        std::string m_surface_name; ///< Named part surface.
        double m_ignore_min_normal; ///< Lower initial normal separation cutoff.
        double m_ignore_max_normal; ///< Upper initial normal separation cutoff.
        double m_initial_detact_ratio; ///< Self-contact search distance multiplier.

        /// @param[in] p_instance_name Instance name.
        /// @param[in] p_surface_name Named part surface.
        /// @param[in] p_ignore_min_normal Lower initial normal separation cutoff.
        /// @param[in] p_ignore_max_normal Upper initial normal separation cutoff.
        /// @param[in] p_initial_detact_ratio Self-contact search distance multiplier.
        /// @param[in] p_mesh_size Search radius padding.
        /// @param[in] p_pair_batch_size Maximum active pairs per batch.
        explicit ContactSelfDefinition(std::string p_instance_name, std::string p_surface_name,
                                       double p_ignore_min_normal = .5, double p_ignore_max_normal = 1.5,
                                       double p_initial_detact_ratio = 1.5, double p_mesh_size = 1.,
                                       int64_t p_pair_batch_size = 256)
        {
            this->m_instance_name = std::move(p_instance_name);
            this->m_surface_name = std::move(p_surface_name);
            this->m_ignore_min_normal = p_ignore_min_normal;
            this->m_ignore_max_normal = p_ignore_max_normal;
            this->m_initial_detact_ratio = p_initial_detact_ratio;
            this->m_mesh_size = p_mesh_size;
            this->m_pair_batch_size = p_pair_batch_size;
        }

        using LoadDefinition::create_component;

        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;
    };

    /// Prepared geometry and per-worker inputs for ContactSelf.
    class ContactSelfRuntime final : public ContactBaseRuntime
    {
    public:
        using Model = ContactSelf; ///< Owner of this runtime.

        /// @param[in] p_definition Target selection.
        /// @param[in] p_parameters Initial inputs before application of a work condition.
        /// @param[in] p_runtime Prepared assembly and coordinate numbering.
        ContactSelfRuntime(const ContactSelfDefinition &p_definition, const ContactSelfParameters &p_parameters,
                           const AssemblyRuntime &p_runtime);

        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<ContactSelfRuntime>(*this);
        }

        /// @param[in] p_parameters Absolute target inputs for this worker.
        void set_work_condition(const LoadParameters &p_parameters) override;

        /// @param[in] p_start Parent inputs, null at the root.
        /// @param[in] p_target Requested inputs.
        /// @param[in] p_alpha Accepted fraction of the load increment.
        /// @return Current load inputs.
        std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     double p_alpha) const override;
    };

    /// Self-contact excluding initially adjacent faces.
    class ContactSelf final : public ContactBase
    {
    public:
        using Model = ContactSelf; ///< Concrete model.
        using Definition = ContactSelfDefinition; ///< Persistent inputs.
        using Parameters = ContactSelfParameters; ///< Working inputs.
        using Runtime = ContactSelfRuntime; ///< Prepared snapshot.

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
            const auto runtime = std::make_shared<Runtime>(this->get_definition(), this->m_parameters, p_runtime);
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

    private:
        std::shared_ptr<const ContactSelfDefinition> m_definiition; ///< Retained topology.
        ContactSelfParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<ContactSelfRuntime>>
            m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit ContactSelf(std::shared_ptr<const ContactSelfDefinition> p_definition)
            : m_definiition(std::move(p_definition))
        {
        }

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct ContactSelfDefinition;
    };
} // namespace torchfea
