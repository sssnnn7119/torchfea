#include "assembly/loads/concentrate_force.h"

#include "assembly/assembly.h"

namespace torchfea
{
    std::shared_ptr<BaseLoad> ConcentrateForceDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<ConcentrateForceDefinition>(*this);
        }
        return std::shared_ptr<ConcentrateForce>(new ConcentrateForce(std::move(definition)));
    }

    ConcentrateForceRuntime::ConcentrateForceRuntime(const ConcentrateForceDefinition &p_definition,
                                                     const ConcentrateForceParameters &p_parameters,
                                                     const AssemblyRuntime &p_runtime)
    {
        this->m_device = p_runtime.get_device();
        p_runtime.get_reference_point(p_definition.m_rp_name);
        const auto start = p_runtime.get_rgc_slice(p_definition.m_rp_name).first;
        this->m_indices =
            torch::arange(start, start + 3, torch::TensorOptions().device(this->m_device).dtype(torch::kLong));
        if (p_parameters.m_force.defined())
        {
            this->set_work_condition(p_parameters);
        }
    }

    void ConcentrateForceRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto &values = dynamic_cast<const ConcentrateForceParameters &>(p_parameters);
        this->m_parameter_values = this->_field(values.m_force, 3).clone();
    }

    std::shared_ptr<const LoadParameters> ConcentrateForceRuntime::interpolate_parameters(
        const LoadParameters *p_start, const LoadParameters &p_target, const double p_alpha) const
    {
        const auto &target = dynamic_cast<const ConcentrateForceParameters &>(p_target);
        const auto end = target.m_force.reshape({3});
        const auto start =
            p_start ? dynamic_cast<const ConcentrateForceParameters &>(*p_start).m_force.to(end).reshape_as(end)
                    : torch::zeros_like(end);
        const auto current = torch::lerp(start, end, p_alpha);
        return std::make_shared<ConcentrateForceParameters>(current);
    }

    void ConcentrateForceRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        p_mask.index_fill_(0, this->m_indices, true);
    }

    torch::Tensor ConcentrateForceRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto force = this->get_force(p_rgc);
        return force.m_values.dot(p_rgc.index_select(0, this->m_indices));
    }

    ForceContribution ConcentrateForceRuntime::get_force(const torch::Tensor &) const
    {
        TORCH_CHECK(this->m_parameter_values.defined(), "Apply the load before assembly.");
        return {this->m_indices, this->m_parameter_values};
    }

    ForceAndTangent ConcentrateForceRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return {this->get_force(p_rgc), this->m_indices.new_empty({2, 0}), p_rgc.new_empty({0})};
    }

    ConcentrateForceRuntime &ConcentrateForce::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const ConcentrateForceRuntime &ConcentrateForce::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const ConcentrateForceRuntime> ConcentrateForce::get_shared_runtime(
        torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    void ConcentrateForce::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ConcentrateForceParameters.");
        this->set_parameters(*parameters);
    }
} // namespace torchfea
