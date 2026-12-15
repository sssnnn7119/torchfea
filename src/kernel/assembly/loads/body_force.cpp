#include "assembly/loads/body_force.h"

#include "assembly/assembly.h"
#include "part/elements/dimension3/element_3d.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = LoadDefinition::register_type<BodyForceDefinition>();
    } // namespace

    void BodyForceDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_instance_name);
        p_out.text(this->m_element_name);
    }

    std::shared_ptr<const LoadDefinition> BodyForceDefinition::read_fields(archive::Reader &p_in)
    {
        const auto instance_name = p_in.text();
        const auto element_name = p_in.text();
        return std::make_shared<BodyForceDefinition>(instance_name, element_name);
    }

    std::shared_ptr<BaseLoad> BodyForceDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<BodyForceDefinition>(*this);
        }
        return std::shared_ptr<BodyForce>(new BodyForce(std::move(definition)));
    }

    void BodyForce::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Component has no assembly.");
        const auto &def = this->get_definition();
        const auto &instance = assembly->get_instance(def.m_instance_name);
        const auto [start, end] = instance.get_rgc_slice();
        auto local = p_mask.subspan(start, end - start);
        instance.get_part().get_element(def.m_element_name).set_required_DoFs(local);
    }

    void BodyForce::prepare()
    {
        const auto &def = this->get_definition();
        const auto assembly = this->get_parent().lock();
        const auto &instance = assembly->get_instance(def.m_instance_name);
        const auto &solid = dynamic_cast<const Element3D &>(instance.get_part().get_element(def.m_element_name));
        const auto [loaded, volumes] = solid.get_nodal_volumes();
        this->m_volume = volumes;
        this->m_reference = instance.get_nodes(loaded).flatten();
        this->m_force_indices = instance.get_node_rgc_indices(loaded);
    }

    std::shared_ptr<LoadParameters> BodyForce::interpolate_parameters(const LoadParameters *p_start,
                                                                      const LoadParameters &p_target,
                                                                      const double p_alpha) const
    {
        const auto *target = dynamic_cast<const BodyForceParameters *>(&p_target);
        const auto *start = dynamic_cast<const BodyForceParameters *>(p_start);
        TORCH_CHECK(target && target->m_values.defined() && (!p_start || start), "Expected BodyForceParameters.");
        const auto &end = target->m_values;
        const auto begin = start ? start->m_values : torch::zeros_like(end);
        return std::make_shared<BodyForceParameters>(torch::lerp(begin, end, p_alpha));
    }

    torch::Tensor BodyForce::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto force = this->get_force(p_rgc);
        return force.m_values.dot(p_rgc.index_select(0, this->m_force_indices) + this->m_reference);
    }

    ForceContribution BodyForce::get_force(const torch::Tensor &) const
    {
        return {this->m_force_indices, (this->m_volume.unsqueeze(1) * this->_get_values()).flatten()};
    }

    ForceAndTangent BodyForce::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return {this->get_force(p_rgc), this->m_force_indices.new_empty({2, 0}), p_rgc.new_empty({0})};
    }

    std::shared_ptr<BaseLoad> BodyForce::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<BodyForce>(new BodyForce(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;

        if (this->m_force_indices.defined())
        {
            copy->m_force_indices = this->m_force_indices.to(p_device);
            copy->m_volume = this->m_volume.to(p_device);
            copy->m_reference = this->m_reference.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
