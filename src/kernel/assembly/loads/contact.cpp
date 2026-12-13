#include "assembly/loads/contact.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    void ContactParameters::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_penalty_distance_f);
        p_out.tensor(this->m_penalty_factor_f);
        p_out.tensor(this->m_penalty_start_g);
        p_out.tensor(this->m_penalty_end_g);
        p_out.tensor(this->m_penalty_threshold_h);
        p_out.tensor(this->m_penalty_ratio_h);
    }

    std::shared_ptr<const LoadParameters> ContactParameters::deserialize(archive::Reader &p_in)
    {
        const auto penalty_distance_f = p_in.tensor();
        const auto penalty_factor_f = p_in.tensor();
        const auto penalty_start_g = p_in.tensor();
        const auto penalty_end_g = p_in.tensor();
        const auto penalty_threshold_h = p_in.tensor();
        const auto penalty_ratio_h = p_in.tensor();
        return std::make_shared<ContactParameters>(penalty_distance_f, penalty_factor_f, penalty_start_g,
                                                   penalty_end_g, penalty_threshold_h, penalty_ratio_h);
    }

    void ContactDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.text(this->m_instance_name1);
        p_out.text(this->m_instance_name2);
        p_out.text(this->m_surface_name1);
        p_out.text(this->m_surface_name2);
        p_out.real(this->m_mesh_size);
        p_out.integer(this->m_pair_batch_size);
    }

    std::shared_ptr<const LoadDefinition> ContactDefinition::deserialize(archive::Reader &p_in)
    {
        const auto instance_name1 = p_in.text();
        const auto instance_name2 = p_in.text();
        const auto surface_name1 = p_in.text();
        const auto surface_name2 = p_in.text();
        const auto mesh_size = p_in.real();
        const auto pair_batch_size = p_in.integer();
        return std::make_shared<ContactDefinition>(instance_name1, instance_name2, surface_name1,
                                                   surface_name2, mesh_size, pair_batch_size);
    }

    std::shared_ptr<BaseLoad> ContactDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<ContactDefinition>(*this);
        }
        return std::shared_ptr<Contact>(new Contact(std::move(definition)));
    }

    void ContactRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        const auto assembly = this->get_assembly_runtime();
        const auto &def = *this->m_load_def;
        assembly->get_instance(def.m_instance_name1).set_surface_dofs(def.m_surface_name1, p_mask);
        assembly->get_instance(def.m_instance_name2).set_surface_dofs(def.m_surface_name2, p_mask);
    }

    void ContactRuntime::initialize()
    {
        const auto parameters = std::move(this->m_parameters);
        this->m_first = this->_side(this->m_load_def->m_instance_name1, this->m_load_def->m_surface_name1);
        this->m_second = this->_side(this->m_load_def->m_instance_name2, this->m_load_def->m_surface_name2);
        if (parameters.m_penalty_distance_f.defined())
        {
            this->set_work_condition(parameters);
        }
    }

    void ContactRuntime::set_work_condition(const LoadParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const ContactParameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ContactParameters.");
        this->_set_contact_parameters(*parameters);
    }

    std::shared_ptr<const LoadParameters> ContactRuntime::interpolate_parameters(const LoadParameters *,
                                                                                 const LoadParameters &p_target,
                                                                                 const double) const
    {
        const auto *target = dynamic_cast<const ContactParameters *>(&p_target);
        TORCH_CHECK(target, "Expected ContactParameters.");
        // Passive interactions are fully active throughout each step, as in Python BaseLoad.
        return std::make_shared<ContactParameters>(*target);
    }

    void Contact::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected ContactParameters.");
        this->m_parameters = parameters->clone();
    }

    ContactRuntime &Contact::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const ContactRuntime &Contact::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const ContactRuntime> Contact::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }
} // namespace torchfea
