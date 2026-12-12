#pragma once

#include "assembly/loads/base.h"

#include <string>
#include <unordered_map>

namespace torchfea
{
    class SpringRpPoint;

    /// Axial spring from a reference point to a fixed position. Fields follow Jacobian column order.
    struct SpringRpPointParameters final : LoadParameters
    {
        using Model = SpringRpPoint; ///< Model accepting these targets.

        torch::Tensor m_k; ///< Scalar stiffness.
        torch::Tensor m_point; ///< Fixed global position [3].
        torch::Tensor m_rest_length; ///< Optional relaxed length, inferred from reference positions when omitted.

        /// @param[in] p_k Scalar stiffness.
        /// @param[in] p_point Fixed global position [3].
        /// @param[in] p_rest_length Optional relaxed length, inferred from reference positions when omitted.
        explicit SpringRpPointParameters(const torch::Tensor &p_k = {}, const torch::Tensor &p_point = {},
                                         const torch::Tensor &p_rest_length = {})
        {
            this->m_k = _clone_tensor(p_k);
            this->m_point = _clone_tensor(p_point);
            this->m_rest_length = _clone_tensor(p_rest_length);
        }

        /// @return Independent CPU targets for a result snapshot.
        std::shared_ptr<const LoadParameters> detached_copy() const override
        {
            return std::make_shared<SpringRpPointParameters>(
                _detach_tensor(this->m_k), _detach_tensor(this->m_point), _detach_tensor(this->m_rest_length));
        }

        /// @return Independent working inputs retaining the source graph.
        SpringRpPointParameters clone() const
        {
            return SpringRpPointParameters(this->m_k, this->m_point, this->m_rest_length);
        }
    };

    /// Axial spring from a reference point to a fixed position.
    struct SpringRpPointDefinition final : LoadDefinition, std::enable_shared_from_this<SpringRpPointDefinition>
    {
        using Model = SpringRpPoint; ///< Model created by this definition.

        std::string m_rp_name; ///< Reference point name.

        /// @param[in] p_rp_name Reference point name.
        explicit SpringRpPointDefinition(std::string p_rp_name) { this->m_rp_name = std::move(p_rp_name); }

        using LoadDefinition::create_component;

        /// @return Model retaining this definition or an independent copy.
        std::shared_ptr<BaseLoad> create_component() const override;
    };

    /// Prepared geometry and per-worker inputs for SpringRpPoint.
    class SpringRpPointRuntime final : public BaseLoadRuntime
    {
    public:
        using Model = SpringRpPoint; ///< Owner of this runtime.

        /// @param[in] p_definition Target selection.
        /// @param[in] p_parameters Initial inputs before application of a work condition.
        /// @param[in] p_runtime Prepared assembly and coordinate numbering.
        SpringRpPointRuntime(const SpringRpPointDefinition &p_definition,
                             const SpringRpPointParameters &p_parameters, const AssemblyRuntime &p_runtime);

        /// @return Worker snapshot sharing immutable geometry.
        std::unique_ptr<BaseLoadRuntime> create_worker_runtime() const override
        {
            return std::make_unique<SpringRpPointRuntime>(*this);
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
        torch::Tensor m_reference; ///< Reference point location.
        torch::Tensor m_tangent_indices; ///< Cartesian product of active coordinates.

        /// @param[in] p_rgc Full displacement vector.
        /// @return Current vector from the first endpoint to the second.
        torch::Tensor _separation(const torch::Tensor &p_rgc) const;

        /// @param[in] p_rgc Full displacement vector.
        /// @param[in] p_tangent Whether to assemble the consistent derivative.
        /// @return Axial force and optional geometric stiffness.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;
    };

    /// Axial spring from a reference point to a fixed position.
    class SpringRpPoint final : public BaseLoad
    {
    public:
        using Model = SpringRpPoint; ///< Concrete model.
        using Definition = SpringRpPointDefinition; ///< Persistent inputs.
        using Parameters = SpringRpPointParameters; ///< Working inputs.
        using Runtime = SpringRpPointRuntime; ///< Prepared snapshot.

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
        std::shared_ptr<const SpringRpPointDefinition> m_definiition; ///< Retained topology.
        SpringRpPointParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<SpringRpPointRuntime>>
            m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit SpringRpPoint(std::shared_ptr<const SpringRpPointDefinition> p_definition)
            : m_definiition(std::move(p_definition))
        {
        }

        /// @param[in] p_parameters Inputs supplied through a component reference.
        void set_parameters(const ComponentParameters &p_parameters) override;

        friend struct SpringRpPointDefinition;
    };
} // namespace torchfea
