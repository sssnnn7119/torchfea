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

        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_target Prescribed scalar coordinate.
        explicit PenaltyDofParameters(const torch::Tensor &p_k = {}, const torch::Tensor &p_target = {})
        {
            this->m_k = _clone_tensor(p_k);
            this->m_target = _clone_tensor(p_target);
        }

        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<PenaltyDofParameters>(_detach_tensor(this->m_k),
                                                          _detach_tensor(this->m_target));
        }

        /// @return Independent working inputs retaining the source graph.
        PenaltyDofParameters clone() const { return PenaltyDofParameters(this->m_k, this->m_target); }
    };

    /// Scalar penalty on one local full coordinate.
    struct PenaltyDofDefinition final : LoadDefinition, std::enable_shared_from_this<PenaltyDofDefinition>
    {
        using Model = PenaltyDof; ///< Model created by this definition.

        std::string m_obj_name; ///< Instance or reference point name.
        int64_t m_s; ///< Zero-based local full coordinate.
        std::string m_obj_type; ///< Target kind: auto, instance or rp.

        /// @param[in] p_obj_name Instance or reference point name.
        /// @param[in] p_s Zero-based local full coordinate.
        /// @param[in] p_obj_type Target kind: auto, instance or rp.
        explicit PenaltyDofDefinition(std::string p_obj_name, int64_t p_s, std::string p_obj_type = "auto")
        {
            this->m_obj_name = std::move(p_obj_name);
            this->m_s = p_s;
            this->m_obj_type = std::move(p_obj_type);
        }

        using LoadDefinition::create_component;

        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;
    };

    /// Prepared geometry and per-worker inputs for PenaltyDof.
    class PenaltyDofRuntime final : public BaseLoadRuntime
    {
    public:
        using Model = PenaltyDof; ///< Owner of this runtime.

        /// @param[in] p_definition Target selection.
        /// @param[in] p_parameters Initial inputs before application of a work condition.
        /// @param[in] p_runtime Prepared assembly and coordinate numbering.
        PenaltyDofRuntime(const PenaltyDofDefinition &p_definition, const PenaltyDofParameters &p_parameters,
                          const AssemblyRuntime &p_runtime);

        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<PenaltyDofRuntime>(*this);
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
    };

    /// Scalar penalty on one local full coordinate.
    class PenaltyDof final : public BaseLoad
    {
    public:
        using Model = PenaltyDof; ///< Concrete model.
        using Definition = PenaltyDofDefinition; ///< Persistent inputs.
        using Parameters = PenaltyDofParameters; ///< Working inputs.
        using Runtime = PenaltyDofRuntime; ///< Prepared snapshot.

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
        std::shared_ptr<const PenaltyDofDefinition> m_definiition; ///< Retained topology.
        PenaltyDofParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<PenaltyDofRuntime>> m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit PenaltyDof(std::shared_ptr<const PenaltyDofDefinition> p_definition)
            : m_definiition(std::move(p_definition))
        {
        }

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct PenaltyDofDefinition;
    };
} // namespace torchfea
