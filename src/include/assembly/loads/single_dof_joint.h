#pragma once

#include "assembly/loads/penalty_joint.h"

#include <string>
#include <unordered_map>

namespace torchfea
{
    class SingleDoFJoint;

    /// Joint with one free relative screw direction. Fields follow Jacobian column order.
    struct SingleDoFJointParameters final : PenaltyJointParameters
    {
        using Model = SingleDoFJoint; ///< Model accepting these targets.

        torch::Tensor m_free_direction; ///< Nonzero local motion direction [6].

        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_connection_point Global connection position [3].
        /// @param[in] p_free_direction Nonzero local motion direction [6].
        explicit SingleDoFJointParameters(const torch::Tensor &p_k = {},
                                          const torch::Tensor &p_connection_point = {},
                                          const torch::Tensor &p_free_direction = {})
        {
            this->m_k = _clone_tensor(p_k);
            this->m_connection_point = _clone_tensor(p_connection_point);
            this->m_free_direction = _clone_tensor(p_free_direction);
        }

        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<SingleDoFJointParameters>(_detach_tensor(this->m_k),
                                                              _detach_tensor(this->m_connection_point),
                                                              _detach_tensor(this->m_free_direction));
        }

        /// @return Independent working inputs retaining the source graph.
        SingleDoFJointParameters clone() const
        {
            return SingleDoFJointParameters(this->m_k, this->m_connection_point, this->m_free_direction);
        }
    };

    /// Joint with one free relative screw direction.
    struct SingleDoFJointDefinition final : PenaltyJointDefinition,
                                            std::enable_shared_from_this<SingleDoFJointDefinition>
    {
        using Model = SingleDoFJoint; ///< Model created by this definition.

        /// @param[in] p_rp_name1 First reference point.
        /// @param[in] p_rp_name2 Second reference point.
        explicit SingleDoFJointDefinition(std::string p_rp_name1, std::string p_rp_name2)
        {
            this->m_rp_name1 = std::move(p_rp_name1);
            this->m_rp_name2 = std::move(p_rp_name2);
        }

        using LoadDefinition::create_component;

        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;
    };

    /// Prepared geometry and per-worker inputs for SingleDoFJoint.
    class SingleDoFJointRuntime final : public PenaltyJointRuntime
    {
    public:
        using Model = SingleDoFJoint; ///< Owner of this runtime.

        /// @param[in] p_definition Target selection.
        /// @param[in] p_parameters Initial inputs before application of a work condition.
        /// @param[in] p_runtime Prepared assembly and coordinate numbering.
        SingleDoFJointRuntime(const SingleDoFJointDefinition &p_definition,
                              const SingleDoFJointParameters &p_parameters, const AssemblyRuntime &p_runtime);

        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<SingleDoFJointRuntime>(*this);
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

    private:
        /// @return Projection onto constrained relative motions.
        torch::Tensor _projector() const override;
    };

    /// Joint with one free relative screw direction.
    class SingleDoFJoint final : public PenaltyJoint
    {
    public:
        using Model = SingleDoFJoint; ///< Concrete model.
        using Definition = SingleDoFJointDefinition; ///< Persistent inputs.
        using Parameters = SingleDoFJointParameters; ///< Working inputs.
        using Runtime = SingleDoFJointRuntime; ///< Prepared snapshot.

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
        std::shared_ptr<const SingleDoFJointDefinition> m_definiition; ///< Retained topology.
        SingleDoFJointParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<SingleDoFJointRuntime>>
            m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit SingleDoFJoint(std::shared_ptr<const SingleDoFJointDefinition> p_definition)
            : m_definiition(std::move(p_definition))
        {
        }

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct SingleDoFJointDefinition;
    };
} // namespace torchfea
