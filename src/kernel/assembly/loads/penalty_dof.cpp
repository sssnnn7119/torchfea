#include "assembly/loads/penalty_dof.h"

#include "assembly/assembly.h"

namespace torchfea
{
    int64_t PenaltyDofDefinition::get_index(const AssemblyRuntime &p_runtime) const
    {
        if (this->m_obj_type == "rp")
        {
            p_runtime.get_reference_point(this->m_obj_name);
        }
        else if (this->m_obj_type == "instance")
        {
            p_runtime.get_instance(this->m_obj_name);
        }
        else
        {
            TORCH_CHECK(this->m_obj_type == "auto", "Expected an instance or reference point.");
        }
        const auto [start, end] = p_runtime.get_rgc_slice(this->m_obj_name);
        TORCH_CHECK(this->m_s >= 0 && this->m_s < end - start, "Penalty coordinate out of range.");
        return start + this->m_s;
    }

    std::shared_ptr<BaseLoad> PenaltyDofDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<PenaltyDofDefinition>(*this);
        }
        return std::shared_ptr<PenaltyDof>(new PenaltyDof(std::move(definition)));
    }

    void PenaltyDofRuntime::set_required_DoFs(const AssemblyRuntime &p_runtime, torch::Tensor &p_mask) const
    {
        const auto &def = *this->m_load_def;
        p_mask[def.get_index(p_runtime)].fill_(true);
    }

    void PenaltyDofRuntime::prepare_geometry(const AssemblyRuntime &p_runtime)
    {
        const auto parameters = std::move(this->m_parameters);
        this->m_indices = torch::tensor({this->m_load_def->get_index(p_runtime)},
                                        torch::TensorOptions().device(this->m_device).dtype(torch::kLong));
        if (parameters.m_k.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    void PenaltyDofRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto &values = dynamic_cast<const PenaltyDofParameters &>(p_parameters);
        this->m_parameter_values = torch::cat({this->_field(values.m_k, 1), this->_field(values.m_target, 1)});
    }

    std::shared_ptr<const LoadParameters> PenaltyDofRuntime::interpolate_parameters(const LoadParameters *p_start,
                                                                                    const LoadParameters &p_target,
                                                                                    const double p_alpha) const
    {
        const auto &target = dynamic_cast<const PenaltyDofParameters &>(p_target);
        const auto end = target.m_k.reshape({1});
        const auto start = p_start
                               ? dynamic_cast<const PenaltyDofParameters &>(*p_start).m_k.to(end).reshape_as(end)
                               : torch::zeros_like(end);
        const auto current = torch::lerp(start, end, p_alpha);
        const auto value =
            p_start
                ? torch::lerp(dynamic_cast<const PenaltyDofParameters &>(*p_start).m_target.to(end).reshape({}),
                              target.m_target.to(end).reshape({}), p_alpha)
                : target.m_target;
        return std::make_shared<PenaltyDofParameters>(current.reshape({}), value);
    }

    torch::Tensor PenaltyDofRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto &values = this->m_parameter_values;
        return -.5 * values[0] * (p_rgc.index_select(0, this->m_indices).squeeze(0) - values[1]).square();
    }

    ForceContribution PenaltyDofRuntime::get_force(const torch::Tensor &p_rgc) const
    {
        const auto &values = this->m_parameter_values;
        return {this->m_indices, values[0] * (values[1] - p_rgc.index_select(0, this->m_indices))};
    }

    ForceAndTangent PenaltyDofRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return {this->get_force(p_rgc), torch::stack({this->m_indices, this->m_indices}),
                -this->m_parameter_values.slice(0, 0, 1)};
    }

    void PenaltyDof::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected PenaltyDofParameters.");
        this->m_parameters = parameters->clone();
    }

    PenaltyDofRuntime &PenaltyDof::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const PenaltyDofRuntime &PenaltyDof::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const PenaltyDofRuntime> PenaltyDof::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
} // namespace torchfea
