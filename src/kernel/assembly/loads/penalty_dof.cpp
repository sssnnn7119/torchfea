#include "assembly/loads/penalty_dof.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    void PenaltyDofParameters::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_k);
        p_out.tensor(this->m_target);
    }

    std::shared_ptr<const LoadParameters> PenaltyDofParameters::deserialize(archive::Reader &p_in)
    {
        const auto k = p_in.tensor();
        const auto target = p_in.tensor();
        return std::make_shared<PenaltyDofParameters>(k, target);
    }

    void PenaltyDofDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.text(this->m_obj_name);
        p_out.integer(this->m_local_dof);
        p_out.text(this->m_obj_type);
    }

    std::shared_ptr<const LoadDefinition> PenaltyDofDefinition::deserialize(archive::Reader &p_in)
    {
        const auto obj_name = p_in.text();
        const auto local_dof = p_in.integer();
        const auto obj_type = p_in.text();
        return std::make_shared<PenaltyDofDefinition>(obj_name, local_dof, obj_type);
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

    void PenaltyDofRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        p_mask[this->_get_index()].fill_(true);
    }

    void PenaltyDofRuntime::initialize()
    {
        const auto parameters = std::move(this->m_parameters);
        this->m_force_indices = torch::tensor(
            {this->_get_index()}, torch::TensorOptions().device(this->m_device).dtype(torch::kLong));
        if (parameters.m_k.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    void PenaltyDofRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const PenaltyDofParameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected PenaltyDofParameters.");
        this->m_parameter_values =
            torch::cat({this->_field(parameters->m_k, 1), this->_field(parameters->m_target, 1)});
    }

    std::shared_ptr<const LoadParameters> PenaltyDofRuntime::interpolate_parameters(const LoadParameters *p_start,
                                                                                    const LoadParameters &p_target,
                                                                                    const double p_alpha) const
    {
        const auto *target = dynamic_cast<const PenaltyDofParameters *>(&p_target);
        const auto *start = dynamic_cast<const PenaltyDofParameters *>(p_start);
        TORCH_CHECK(target && (!p_start || start), "Expected PenaltyDofParameters.");
        const auto end = target->m_k.reshape({1});
        const auto begin = start ? start->m_k.to(end).reshape_as(end) : torch::zeros_like(end);
        const auto current = torch::lerp(begin, end, p_alpha);
        const auto value = start ? torch::lerp(start->m_target.to(end).reshape({}),
                                               target->m_target.to(end).reshape({}), p_alpha)
                                 : target->m_target;
        return std::make_shared<PenaltyDofParameters>(current.reshape({}), value);
    }

    torch::Tensor PenaltyDofRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto &values = this->m_parameter_values;
        return -.5 * values[0] * (p_rgc.index_select(0, this->m_force_indices).squeeze(0) - values[1]).square();
    }

    ForceContribution PenaltyDofRuntime::get_force(const torch::Tensor &p_rgc) const
    {
        const auto &values = this->m_parameter_values;
        return {this->m_force_indices, values[0] * (values[1] - p_rgc.index_select(0, this->m_force_indices))};
    }

    ForceAndTangent PenaltyDofRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return {this->get_force(p_rgc), torch::stack({this->m_force_indices, this->m_force_indices}),
                -this->m_parameter_values.slice(0, 0, 1)};
    }

    int64_t PenaltyDofRuntime::_get_index() const
    {
        const auto assembly = this->get_assembly_runtime();
        const auto &def = *this->m_load_def;
        std::pair<int64_t, int64_t> slice;
        if (def.m_obj_type == "rp")
        {
            slice = assembly->get_reference_point(def.m_obj_name).get_rgc_slice();
        }
        else if (def.m_obj_type == "instance")
        {
            slice = assembly->get_instance(def.m_obj_name).get_rgc_slice();
        }
        else
        {
            TORCH_CHECK(def.m_obj_type == "auto", "Expected an instance or reference point.");
            slice = assembly->get_rgc_slice(def.m_obj_name);
        }
        const auto [start, end] = slice;
        TORCH_CHECK(def.m_local_dof >= 0 && def.m_local_dof < end - start, "Penalty coordinate out of range.");
        return start + def.m_local_dof;
    }

    void PenaltyDof::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected PenaltyDofParameters.");
        this->m_parameters = parameters->clone();
    }

    PenaltyDofRuntime &PenaltyDof::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const PenaltyDofRuntime &PenaltyDof::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const PenaltyDofRuntime> PenaltyDof::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
} // namespace torchfea
