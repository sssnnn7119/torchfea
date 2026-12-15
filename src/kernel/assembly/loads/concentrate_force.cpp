#include "assembly/loads/concentrate_force.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = LoadDefinition::register_type<ConcentrateForceDefinition>();
    } // namespace

    void ConcentrateForceDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_rp_name);
    }

    std::shared_ptr<const LoadDefinition> ConcentrateForceDefinition::read_fields(archive::Reader &p_in)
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

    void ConcentrateForce::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Component has no assembly.");
        const auto &def = this->get_definition();
        const auto [start, end] = assembly->get_reference_point(def.m_rp_name).get_rgc_slice();
        std::fill(p_mask.begin() + start, p_mask.begin() + end - 3, 1);
    }

    void ConcentrateForce::prepare()
    {
        const auto assembly = this->get_parent().lock();
        const auto &point = assembly->get_reference_point(this->get_definition().m_rp_name);
        this->m_force_indices = point.get_translation_indices();
    }

    std::shared_ptr<LoadParameters> ConcentrateForce::interpolate_parameters(const LoadParameters *p_start,
                                                                             const LoadParameters &p_target,
                                                                             const double p_alpha) const
    {
        const auto *target = dynamic_cast<const ConcentrateForceParameters *>(&p_target);
        const auto *start = dynamic_cast<const ConcentrateForceParameters *>(p_start);
        TORCH_CHECK(target && target->m_values.defined() && (!p_start || start),
                    "Expected ConcentrateForceParameters.");
        const auto &end = target->m_values;
        const auto begin = start ? start->m_values : torch::zeros_like(end);
        return std::make_shared<ConcentrateForceParameters>(torch::lerp(begin, end, p_alpha));
    }

    torch::Tensor ConcentrateForce::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto force = this->get_force(p_rgc);
        return force.m_values.dot(p_rgc.index_select(0, this->m_force_indices));
    }

    ForceContribution ConcentrateForce::get_force(const torch::Tensor &) const
    {
        return {this->m_force_indices, this->_get_values()};
    }

    ForceAndTangent ConcentrateForce::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return {this->get_force(p_rgc), this->m_force_indices.new_empty({2, 0}), p_rgc.new_empty({0})};
    }

    std::shared_ptr<BaseLoad> ConcentrateForce::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<ConcentrateForce>(new ConcentrateForce(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;
        if (this->m_force_indices.defined())
        {
            copy->m_force_indices = this->m_force_indices.to(p_device);
        }

        return copy;
    }
} // namespace torchfea
