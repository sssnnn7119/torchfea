#include "assembly/loads/moment.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = LoadDefinition::register_type<MomentDefinition>();
    } // namespace

    void MomentDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_rp_name);
    }

    std::shared_ptr<const LoadDefinition> MomentDefinition::read_fields(archive::Reader &p_in)
    {
        const auto rp_name = p_in.text();
        return std::make_shared<MomentDefinition>(rp_name);
    }

    std::shared_ptr<BaseLoad> MomentDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<MomentDefinition>(*this);
        }
        return std::shared_ptr<Moment>(new Moment(std::move(definition)));
    }

    void Moment::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Component has no assembly.");
        const auto &def = this->get_definition();
        const auto [start, end] = assembly->get_reference_point(def.m_rp_name).get_rgc_slice();
        std::fill(p_mask.begin() + start + 3, p_mask.begin() + end, 1);
    }

    void Moment::prepare()
    {
        const auto assembly = this->get_parent().lock();
        const auto &point = assembly->get_reference_point(this->get_definition().m_rp_name);
        const auto start = point.get_rgc_slice().first + 3;
        this->m_force_indices =
            torch::arange(start, start + 3, torch::TensorOptions().device(this->m_device).dtype(torch::kLong));
    }

    std::shared_ptr<LoadParameters> Moment::interpolate_parameters(const LoadParameters *p_start,
                                                                   const LoadParameters &p_target,
                                                                   const double p_alpha) const
    {
        const auto *target = dynamic_cast<const MomentParameters *>(&p_target);
        const auto *start = dynamic_cast<const MomentParameters *>(p_start);
        TORCH_CHECK(target && target->m_values.defined() && (!p_start || start), "Expected MomentParameters.");
        const auto &end = target->m_values;
        const auto begin = start ? start->m_values : torch::zeros_like(end);
        return std::make_shared<MomentParameters>(torch::lerp(begin, end, p_alpha));
    }

    torch::Tensor Moment::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto force = this->get_force(p_rgc);
        return force.m_values.dot(p_rgc.index_select(0, this->m_force_indices));
    }

    ForceContribution Moment::get_force(const torch::Tensor &) const
    {
        return {this->m_force_indices, this->_get_values()};
    }

    ForceAndTangent Moment::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return {this->get_force(p_rgc), this->m_force_indices.new_empty({2, 0}), p_rgc.new_empty({0})};
    }

    std::shared_ptr<BaseLoad> Moment::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<Moment>(new Moment(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;
        if (this->m_force_indices.defined())
        {
            copy->m_force_indices = this->m_force_indices.to(p_device);
        }

        return copy;
    }
} // namespace torchfea
