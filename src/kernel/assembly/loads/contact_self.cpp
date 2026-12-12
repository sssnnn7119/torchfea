#include "assembly/loads/contact_self.h"

#include "assembly/assembly.h"

namespace torchfea
{
    std::shared_ptr<BaseLoad> ContactSelfDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<ContactSelfDefinition>(*this);
        }
        return std::shared_ptr<ContactSelf>(new ContactSelf(std::move(definition)));
    }

    ContactSelfRuntime::ContactSelfRuntime(const ContactSelfDefinition &p_definition,
                                           const ContactSelfParameters &p_parameters,
                                           const AssemblyRuntime &p_runtime)
        : ContactBaseRuntime(p_definition, p_runtime)
    {
        this->m_first = _side(p_runtime, p_definition.m_instance_name, p_definition.m_surface_name);
        this->m_second = this->m_first;
        this->m_self = true;
        this->m_min_normal = p_definition.m_ignore_min_normal;
        this->m_max_normal = p_definition.m_ignore_max_normal;
        this->m_ratio = p_definition.m_initial_detact_ratio;
        TORCH_CHECK(this->m_min_normal < this->m_max_normal && this->m_ratio > 0.,
                    "Invalid self-contact search parameters.");
        if (p_parameters.m_penalty_distance_f.defined())
        {
            this->set_work_condition(p_parameters);
        }
    }

    void ContactSelfRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto &values = dynamic_cast<const ContactSelfParameters &>(p_parameters);
        this->m_parameter_values =
            torch::cat({this->_field(values.m_penalty_distance_f, 1), this->_field(values.m_penalty_factor_f, 1),
                        this->_field(values.m_penalty_start_g, 1), this->_field(values.m_penalty_end_g, 1),
                        this->_field(values.m_penalty_threshold_h, 1), this->_field(values.m_penalty_ratio_h, 1)});
        const auto &v = this->m_parameter_values;
        TORCH_CHECK((v.isfinite().all() & (v[2] > v[3]) & (v[4] > 0.) & (v[5] > 0.)).item<bool>(),
                    "Invalid contact angle interval or cutoff distance.");
    }

    std::shared_ptr<const LoadParameters> ContactSelfRuntime::interpolate_parameters(
        const LoadParameters *, const LoadParameters &p_target, const double) const
    {
        const auto &target = dynamic_cast<const ContactSelfParameters &>(p_target);
        // Passive interactions are fully active throughout each step, as in Python BaseLoad.
        return std::make_shared<ContactSelfParameters>(target);
    }

    ContactSelfRuntime &ContactSelf::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const ContactSelfRuntime &ContactSelf::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const ContactSelfRuntime> ContactSelf::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    void ContactSelf::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ContactSelfParameters.");
        this->set_parameters(*parameters);
    }
} // namespace torchfea
