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

        /// @param[in] p_force_density Force per reference volume [3].
        explicit BodyForceParameters(const torch::Tensor &p_force_density = torch::tensor({0., 0., -9.81e-6},
                                                                                          torch::kDouble))
        {
            this->m_force_density = _clone_tensor(p_force_density);
        }

        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<BodyForceParameters>(_detach_tensor(this->m_force_density));
        }

        /// @return Independent working inputs retaining the source graph.
        BodyForceParameters clone() const { return BodyForceParameters(this->m_force_density); }
    };

    /// Uniform volume force in global coordinates.
    struct BodyForceDefinition final : LoadDefinition, std::enable_shared_from_this<BodyForceDefinition>
    {
        using Model = BodyForce; ///< Model created by this definition.

        std::string m_instance_name; ///< Instance name.
        std::string m_element_name; ///< Solid block name.

        /// @param[in] p_instance_name Instance name.
        /// @param[in] p_element_name Solid block name.
        explicit BodyForceDefinition(std::string p_instance_name, std::string p_element_name)
        {
            this->m_instance_name = std::move(p_instance_name);
            this->m_element_name = std::move(p_element_name);
        }

        using LoadDefinition::create_component;

        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;
    };

    /// Prepared geometry and per-worker inputs for BodyForce.
    class BodyForceRuntime final : public BaseLoadRuntime
    {
    public:
        using Model = BodyForce; ///< Owner of this runtime.

        /// @param[in] p_definition Target selection.
        /// @param[in] p_parameters Initial inputs before application of a work condition.
        /// @param[in] p_runtime Prepared assembly and coordinate numbering.
        BodyForceRuntime(const BodyForceDefinition &p_definition, const BodyForceParameters &p_parameters,
                         const AssemblyRuntime &p_runtime);

        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<BodyForceRuntime>(*this);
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

        /// @param[in,out] p_mask Full-coordinate activation mask.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// @param[in] p_rgc Full displacement vector.
        /// @return External potential contribution.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// @param[in] p_rgc Full displacement vector.
        /// @return External force on the selected coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// @param[in] p_rgc Full displacement vector.
        /// @return Force and its coordinate derivative in COO form.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

    private:
        torch::Tensor m_indices; ///< Active full coordinates.
        torch::Tensor m_volume; ///< Integrated shape function for each distinct loaded node.
        torch::Tensor m_reference; ///< Global reference positions in force order.
    };

    /// Uniform volume force in global coordinates.
    class BodyForce final : public BaseLoad
    {
    public:
        using Model = BodyForce; ///< Concrete model.
        using Definition = BodyForceDefinition; ///< Persistent inputs.
        using Parameters = BodyForceParameters; ///< Working inputs.
        using Runtime = BodyForceRuntime; ///< Prepared snapshot.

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
        std::shared_ptr<const BodyForceDefinition> m_definiition; ///< Retained topology.
        BodyForceParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<BodyForceRuntime>> m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit BodyForce(std::shared_ptr<const BodyForceDefinition> p_definition)
            : m_definiition(std::move(p_definition))
        {
        }

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct BodyForceDefinition;
    };
} // namespace torchfea
