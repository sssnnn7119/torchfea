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

    void ContactSelfRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        const auto assembly = this->get_assembly_runtime();
        const auto &def = *this->m_load_def;
        assembly->get_instance(def.m_instance_name).set_surface_dofs(def.m_surface_name, p_mask);
    }

    void ContactSelfRuntime::initialize()
    {
        const auto parameters = std::move(this->m_parameters);
        this->m_first = this->_side(this->m_load_def->m_instance_name, this->m_load_def->m_surface_name);
        this->m_second = this->m_first;
        this->m_self = true;
        this->m_ignore_min_normal = this->m_load_def->m_ignore_min_normal;
        this->m_ignore_max_normal = this->m_load_def->m_ignore_max_normal;
        this->m_initial_detect_ratio = this->m_load_def->m_initial_detect_ratio;
        TORCH_CHECK(this->m_ignore_min_normal < this->m_ignore_max_normal && this->m_initial_detect_ratio > 0.,
                    "Invalid self-contact search parameters.");
        if (parameters.m_penalty_distance_f.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    void ContactSelfRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const ContactSelfParameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ContactSelfParameters.");
        this->_set_contact_parameters(*parameters);
    }

    std::shared_ptr<const LoadParameters> ContactSelfRuntime::interpolate_parameters(
        const LoadParameters *, const LoadParameters &p_target, const double) const
    {
        const auto *target = dynamic_cast<const ContactSelfParameters *>(&p_target);
        TORCH_CHECK(target, "Expected ContactSelfParameters.");
        // Passive interactions are fully active throughout each step, as in Python BaseLoad.
        return std::make_shared<ContactSelfParameters>(*target);
    }

    void ContactSelf::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ContactSelfParameters.");
        this->m_parameters = parameters->clone();
    }

    ContactSelfRuntime &ContactSelf::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const ContactSelfRuntime &ContactSelf::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const ContactSelfRuntime> ContactSelf::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
} // namespace torchfea
