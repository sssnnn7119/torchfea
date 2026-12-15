#include "assembly/loads/contact.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = LoadDefinition::register_type<ContactDefinition>();
    } // namespace

    void ContactDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_instance_name1);
        p_out.text(this->m_instance_name2);
        p_out.text(this->m_surface_name1);
        p_out.text(this->m_surface_name2);
        p_out.real(this->m_mesh_size);
        p_out.integer(this->m_pair_batch_size);
    }

    std::shared_ptr<const LoadDefinition> ContactDefinition::read_fields(archive::Reader &p_in)
    {
        const auto instance_name1 = p_in.text();
        const auto instance_name2 = p_in.text();
        const auto surface_name1 = p_in.text();
        const auto surface_name2 = p_in.text();
        const auto mesh_size = p_in.real();
        const auto pair_batch_size = p_in.integer();
        return std::make_shared<ContactDefinition>(instance_name1, instance_name2, surface_name1, surface_name2,
                                                   mesh_size, pair_batch_size);
    }

    std::shared_ptr<BaseLoad> ContactDefinition::create_component() const
    {
        TORCH_CHECK(this->m_pair_batch_size > 0 && this->m_mesh_size >= 0., "Invalid contact search controls.");
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<ContactDefinition>(*this);
        }
        return std::shared_ptr<Contact>(new Contact(std::move(definition)));
    }

    void Contact::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Component has no assembly.");
        const auto &def = this->get_definition();
        assembly->get_instance(def.m_instance_name1).set_surface_dofs(def.m_surface_name1, p_mask);
        assembly->get_instance(def.m_instance_name2).set_surface_dofs(def.m_surface_name2, p_mask);
    }

    void Contact::bind_parent(std::weak_ptr<const Assembly> p_parent)
    {
        AssemblyMember::bind_parent(std::move(p_parent));
        const auto &def = this->get_definition();
        this->_bind_side(this->m_first, def.m_instance_name1, def.m_surface_name1);
        this->_bind_side(this->m_second, def.m_instance_name2, def.m_surface_name2);
    }

    void Contact::prepare()
    {
        const auto assembly = this->get_parent().lock();
        const auto &def = this->get_definition();
        this->m_first.prepare(assembly->get_instance(def.m_instance_name1));
        this->m_second.prepare(assembly->get_instance(def.m_instance_name2));
    }

    std::shared_ptr<LoadParameters> Contact::interpolate_parameters(const LoadParameters *,
                                                                    const LoadParameters &p_target, const double) const
    {
        const auto *target = dynamic_cast<const ContactParameters *>(&p_target);
        TORCH_CHECK(target, "Expected ContactParameters.");
        target->validate();
        return std::make_shared<ContactParameters>(*target);
    }

    std::shared_ptr<BaseLoad> Contact::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<Contact>(new Contact(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;
        copy->m_first.m_offset = this->m_first.m_offset;
        if (this->m_first.m_nodes.defined())
        {
            copy->m_first.m_nodes = this->m_first.m_nodes.to(p_device);
        }
        copy->m_second.m_offset = this->m_second.m_offset;
        if (this->m_second.m_nodes.defined())
        {
            copy->m_second.m_nodes = this->m_second.m_nodes.to(p_device);
        }

        return copy;
    }
} // namespace torchfea
