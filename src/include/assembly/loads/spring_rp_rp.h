#pragma once

#include "assembly/loads/base.h"

#include <string>
#include <unordered_map>

namespace torchfea
{
    class SpringRpRp;

    /// Axial spring between two reference points. Fields follow Jacobian column order.
    struct SpringRpRpParameters final : LoadParameters
    {
        using Model = SpringRpRp; ///< Model accepting these targets.

        torch::Tensor m_k; ///< Scalar stiffness.
        torch::Tensor m_rest_length; ///< Optional relaxed length, inferred from reference positions when omitted.

        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_rest_length Optional relaxed length, inferred from reference positions when omitted.
        explicit SpringRpRpParameters(const torch::Tensor &p_k = {}, const torch::Tensor &p_rest_length = {})
        {
            this->m_k = _clone_tensor(p_k);
            this->m_rest_length = _clone_tensor(p_rest_length);
        }

        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<SpringRpRpParameters>(_detach_tensor(this->m_k),
                                                          _detach_tensor(this->m_rest_length));
        }

        /// @return Independent working inputs retaining the source graph.
        SpringRpRpParameters clone() const { return SpringRpRpParameters(this->m_k, this->m_rest_length); }
    };

    /// Axial spring between two reference points.
    struct SpringRpRpDefinition final : LoadDefinition, std::enable_shared_from_this<SpringRpRpDefinition>
    {
        using Model = SpringRpRp; ///< Model created by this definition.

        std::string m_rp_name1; ///< First reference point.
        std::string m_rp_name2; ///< Second reference point.

        /// @param[in] p_rp_name1 First reference point.
        /// @param[in] p_rp_name2 Second reference point.
        explicit SpringRpRpDefinition(std::string p_rp_name1, std::string p_rp_name2)
        {
            this->m_rp_name1 = std::move(p_rp_name1);
            this->m_rp_name2 = std::move(p_rp_name2);
        }

        using LoadDefinition::create_component;

        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;
    };

    /// Prepared geometry and per-worker inputs for SpringRpRp.
    class SpringRpRpRuntime final : public BaseLoadRuntime
    {
    public:
        using Model = SpringRpRp; ///< Owner of this runtime.

        /// @param[in] p_definition Target selection.
        /// @param[in] p_parameters Initial inputs before application of a work condition.
        /// @param[in] p_runtime Prepared assembly and coordinate numbering.
        SpringRpRpRuntime(const SpringRpRpDefinition &p_definition, const SpringRpRpParameters &p_parameters,
                          const AssemblyRuntime &p_runtime);

        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<SpringRpRpRuntime>(*this);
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
        torch::Tensor m_reference; ///< Reference separation.
        torch::Tensor m_tangent_indices; ///< Cartesian product of active coordinates.

        /// @param[in] p_rgc Full displacement vector.
        /// @return Current vector from the first endpoint to the second.
        torch::Tensor _separation(const torch::Tensor &p_rgc) const;

        /// @param[in] p_rgc Full displacement vector.
        /// @param[in] p_tangent Whether to assemble the consistent derivative.
        /// @return Axial force and optional geometric stiffness.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;
    };

    /// Axial spring between two reference points.
    class SpringRpRp final : public BaseLoad
    {
    public:
        using Model = SpringRpRp; ///< Concrete model.
        using Definition = SpringRpRpDefinition; ///< Persistent inputs.
        using Parameters = SpringRpRpParameters; ///< Working inputs.
        using Runtime = SpringRpRpRuntime; ///< Prepared snapshot.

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
        std::shared_ptr<const SpringRpRpDefinition> m_definiition; ///< Retained topology.
        SpringRpRpParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<SpringRpRpRuntime>> m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit SpringRpRp(std::shared_ptr<const SpringRpRpDefinition> p_definition)
            : m_definiition(std::move(p_definition))
        {
        }

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct SpringRpRpDefinition;
    };
} // namespace torchfea
