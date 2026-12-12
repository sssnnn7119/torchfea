#include "assembly/loads/contact.h"

#include "assembly/assembly.h"

namespace torchfea
{
    std::shared_ptr<BaseLoad> ContactDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<ContactDefinition>(*this);
        }
        return std::shared_ptr<Contact>(new Contact(std::move(definition)));
    }

    ContactRuntime::ContactRuntime(const ContactDefinition &p_definition, const ContactParameters &p_parameters,
                                   const AssemblyRuntime &p_runtime)
        : ContactBaseRuntime(p_definition, p_runtime)
    {
        this->m_first = _side(p_runtime, p_definition.m_instance_name1, p_definition.m_surface_name1);
        this->m_second = _side(p_runtime, p_definition.m_instance_name2, p_definition.m_surface_name2);
        if (p_parameters.m_penalty_distance_f.defined())
        {
            this->set_work_condition(p_parameters);
        }
    }

    void ContactRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto &values = dynamic_cast<const ContactParameters &>(p_parameters);
        this->m_parameter_values =
            torch::cat({this->_field(values.m_penalty_distance_f, 1), this->_field(values.m_penalty_factor_f, 1),
                        this->_field(values.m_penalty_start_g, 1), this->_field(values.m_penalty_end_g, 1),
                        this->_field(values.m_penalty_threshold_h, 1), this->_field(values.m_penalty_ratio_h, 1)});
        const auto &v = this->m_parameter_values;
        TORCH_CHECK((v.isfinite().all() & (v[2] > v[3]) & (v[4] > 0.) & (v[5] > 0.)).item<bool>(),
                    "Invalid contact angle interval or cutoff distance.");
    }

    std::shared_ptr<const LoadParameters> ContactRuntime::interpolate_parameters(const LoadParameters *,
                                                                                 const LoadParameters &p_target,
                                                                                 const double) const
    {
        const auto &target = dynamic_cast<const ContactParameters &>(p_target);
        // Passive interactions are fully active throughout each step, as in Python BaseLoad.
        return std::make_shared<ContactParameters>(target);
    }

    ContactRuntime &Contact::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const ContactRuntime &Contact::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const ContactRuntime> Contact::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    void Contact::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ContactParameters.");
        this->set_parameters(*parameters);
    }
} // namespace torchfea
