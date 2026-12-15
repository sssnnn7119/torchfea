#include "assembly/loads/contact_self.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = LoadDefinition::register_type<ContactSelfDefinition>();
    } // namespace

    void ContactSelfDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_instance_name);
        p_out.text(this->m_surface_name);
        p_out.real(this->m_ignore_min_normal);
        p_out.real(this->m_ignore_max_normal);
        p_out.real(this->m_initial_detect_ratio);
        p_out.real(this->m_mesh_size);
        p_out.integer(this->m_pair_batch_size);
    }

    std::shared_ptr<const LoadDefinition> ContactSelfDefinition::read_fields(archive::Reader &p_in)
    {
        const auto instance_name = p_in.text();
        const auto surface_name = p_in.text();
        const auto ignore_min_normal = p_in.real();
        const auto ignore_max_normal = p_in.real();
        const auto initial_detect_ratio = p_in.real();
        const auto mesh_size = p_in.real();
        const auto pair_batch_size = p_in.integer();
        return std::make_shared<ContactSelfDefinition>(instance_name, surface_name, ignore_min_normal,
                                                       ignore_max_normal, initial_detect_ratio, mesh_size,
                                                       pair_batch_size);
    }

    std::shared_ptr<BaseLoad> ContactSelfDefinition::create_component() const
    {
        TORCH_CHECK(this->m_pair_batch_size > 0 && this->m_mesh_size >= 0., "Invalid contact search controls.");
        TORCH_CHECK(this->m_ignore_min_normal < this->m_ignore_max_normal && this->m_initial_detect_ratio > 0.,
                    "Invalid self-contact search parameters.");
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<ContactSelfDefinition>(*this);
        }
        return std::shared_ptr<ContactSelf>(new ContactSelf(std::move(definition)));
    }

    void ContactSelf::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Component has no assembly.");
        const auto &def = this->get_definition();
        assembly->get_instance(def.m_instance_name).set_surface_dofs(def.m_surface_name, p_mask);
    }

    void ContactSelf::bind_parent(std::weak_ptr<const Assembly> p_parent)
    {
        AssemblyMember::bind_parent(std::move(p_parent));
        const auto &def = this->get_definition();
        this->_bind_side(this->m_first, def.m_instance_name, def.m_surface_name);
        this->m_self = true;
        this->m_ignore_min_normal = def.m_ignore_min_normal;
        this->m_ignore_max_normal = def.m_ignore_max_normal;
        this->m_initial_detect_ratio = def.m_initial_detect_ratio;
    }

    void ContactSelf::prepare()
    {
        const auto assembly = this->get_parent().lock();
        this->m_first.prepare(assembly->get_instance(this->get_definition().m_instance_name));
    }

    std::shared_ptr<LoadParameters> ContactSelf::interpolate_parameters(const LoadParameters *,
                                                                        const LoadParameters &p_target,
                                                                        const double) const
    {
        const auto *target = dynamic_cast<const ContactSelfParameters *>(&p_target);
        TORCH_CHECK(target, "Expected ContactSelfParameters.");
        target->validate();
        return std::make_shared<ContactSelfParameters>(*target);
    }

    std::shared_ptr<BaseLoad> ContactSelf::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<ContactSelf>(new ContactSelf(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;
        copy->m_first.m_offset = this->m_first.m_offset;
        if (this->m_first.m_nodes.defined())
        {
            copy->m_first.m_nodes = this->m_first.m_nodes.to(p_device);
        }

        return copy;
    }
} // namespace torchfea
