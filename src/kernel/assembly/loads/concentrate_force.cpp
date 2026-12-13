#include "assembly/loads/concentrate_force.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    void ConcentrateForceParameters::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_force);
    }

    std::shared_ptr<const LoadParameters> ConcentrateForceParameters::deserialize(archive::Reader &p_in)
    {
        const auto force = p_in.tensor();
        return std::make_shared<ConcentrateForceParameters>(force);
    }

    void ConcentrateForceDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.text(this->m_rp_name);
    }

    std::shared_ptr<const LoadDefinition> ConcentrateForceDefinition::deserialize(archive::Reader &p_in)
    {
        const auto rp_name = p_in.text();
        return std::make_shared<ConcentrateForceDefinition>(rp_name);
    }

    std::shared_ptr<BaseLoad> ConcentrateForceDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<ConcentrateForceDefinition>(*this);
        }
        return std::shared_ptr<ConcentrateForce>(new ConcentrateForce(std::move(definition)));
    }

    void ConcentrateForceRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        const auto assembly = this->get_assembly_runtime();
        const auto &def = *this->m_load_def;
        const auto [start, end] = assembly->get_reference_point(def.m_rp_name).get_rgc_slice();
        p_mask.slice(0, start, end - 3).fill_(true);
    }

    void ConcentrateForceRuntime::initialize()
    {
        const auto assembly = this->get_assembly_runtime();
        const auto parameters = std::move(this->m_parameters);
        const auto &point = assembly->get_reference_point(this->m_load_def->m_rp_name);
        const auto start = point.get_rgc_slice().first;
        this->m_force_indices =
            torch::arange(start, start + 3, torch::TensorOptions().device(this->m_device).dtype(torch::kLong));
        if (parameters.m_force.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    void ConcentrateForceRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const ConcentrateForceParameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ConcentrateForceParameters.");
        this->m_parameter_values = this->_field(parameters->m_force, 3).clone();
    }

    std::shared_ptr<const LoadParameters> ConcentrateForceRuntime::interpolate_parameters(
        const LoadParameters *p_start, const LoadParameters &p_target, const double p_alpha) const
    {
        const auto *target = dynamic_cast<const ConcentrateForceParameters *>(&p_target);
        const auto *start = dynamic_cast<const ConcentrateForceParameters *>(p_start);
        TORCH_CHECK(target && (!p_start || start), "Expected ConcentrateForceParameters.");
        const auto end = target->m_force.reshape({3});
        const auto begin = start ? start->m_force.to(end).reshape_as(end) : torch::zeros_like(end);
        const auto current = torch::lerp(begin, end, p_alpha);
        return std::make_shared<ConcentrateForceParameters>(current);
    }

    torch::Tensor ConcentrateForceRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto force = this->get_force(p_rgc);
        return force.m_values.dot(p_rgc.index_select(0, this->m_force_indices));
    }

    ForceContribution ConcentrateForceRuntime::get_force(const torch::Tensor &) const
    {
        TORCH_CHECK(this->m_parameter_values.defined(), "Apply the load before assembly.");
        return {this->m_force_indices, this->m_parameter_values};
    }

    ForceAndTangent ConcentrateForceRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return {this->get_force(p_rgc), this->m_force_indices.new_empty({2, 0}), p_rgc.new_empty({0})};
    }

    void ConcentrateForce::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ConcentrateForceParameters.");
        this->m_parameters = parameters->clone();
    }

    ConcentrateForceRuntime &ConcentrateForce::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const ConcentrateForceRuntime &ConcentrateForce::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const ConcentrateForceRuntime> ConcentrateForce::get_shared_runtime(
        const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
} // namespace torchfea
