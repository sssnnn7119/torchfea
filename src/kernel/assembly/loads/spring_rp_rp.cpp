#include "assembly/loads/spring_rp_rp.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = LoadDefinition::register_type<SpringRpRpDefinition>();
    } // namespace

    void SpringRpRpDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_rp_name1);
        p_out.text(this->m_rp_name2);
    }

    std::shared_ptr<const LoadDefinition> SpringRpRpDefinition::read_fields(archive::Reader &p_in)
    {
        const auto rp_name1 = p_in.text();
        const auto rp_name2 = p_in.text();
        return std::make_shared<SpringRpRpDefinition>(rp_name1, rp_name2);
    }

    std::shared_ptr<BaseLoad> SpringRpRpDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<SpringRpRpDefinition>(*this);
        }
        return std::shared_ptr<SpringRpRp>(new SpringRpRp(std::move(definition)));
    }

    void SpringRpRp::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Component has no assembly.");
        const auto &def = this->get_definition();
        for (const auto *name : {&def.m_rp_name1, &def.m_rp_name2})
        {
            const auto [start, end] = assembly->get_reference_point(*name).get_rgc_slice();
            std::fill(p_mask.begin() + start, p_mask.begin() + end - 3, 1);
        }
    }

    void SpringRpRp::prepare()
    {
        const auto &def = this->get_definition();
        const auto assembly = this->get_parent().lock();
        const auto &first = assembly->get_reference_point(def.m_rp_name1);
        const auto &second = assembly->get_reference_point(def.m_rp_name2);
        this->m_reference = second.get_node() - first.get_node();
        this->m_force_indices = torch::cat({first.get_translation_indices(), second.get_translation_indices()});
        this->m_tangent_indices = ForceAndTangent::dense_coo_indices(this->m_force_indices);
    }

    std::shared_ptr<LoadParameters> SpringRpRp::interpolate_parameters(const LoadParameters *,
                                                                       const LoadParameters &p_target,
                                                                       const double) const
    {
        const auto *target = dynamic_cast<const SpringRpRpParameters *>(&p_target);
        TORCH_CHECK(target && target->m_values.defined(), "Expected SpringRpRpParameters.");

        auto current = std::make_shared<SpringRpRpParameters>(*target);
        auto &values = current->m_values;
        values = values.to(this->m_device);
        const auto initial = this->m_reference.norm().reshape({1});
        const auto supplied = values.slice(0, 1);
        const auto length = supplied.numel() ? torch::where(supplied < 0., initial, supplied) : initial;
        values = torch::cat({values.slice(0, 0, 1), length});
        return current;
    }

    torch::Tensor SpringRpRp::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto values = this->_get_values();
        return -.5 * values[0] * (this->_separation(p_rgc).norm() - values[-1]).square();
    }

    torch::Tensor SpringRpRp::_separation(const torch::Tensor &p_rgc) const
    {
        const auto u = p_rgc.index_select(0, this->m_force_indices);
        return this->m_reference + u.slice(0, 3) - u.slice(0, 0, 3);
    }

    ForceAndTangent SpringRpRp::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto values = this->_get_values();
        const auto d = this->_separation(p_rgc);
        const auto length = d.norm();
        if (length.item<double>() < 1e-16)
        {
            return {{this->m_force_indices, p_rgc.new_zeros({this->m_force_indices.numel()}) + values.sum() * 0.},
                    this->m_force_indices.new_empty({2, 0}),
                    p_rgc.new_empty({0})};
        }
        const auto n = d / length;
        const auto extension = length - values[-1];
        const auto f = values[0] * extension * n;
        const ForceContribution force{this->m_force_indices, torch::cat({f, -f})};
        if (!p_tangent)
        {
            return {force, {}, {}};
        }
        const auto nn = torch::outer(n, n);
        const auto k = values[0] * (nn + extension / length * (torch::eye(3, p_rgc.options()) - nn));
        return {force, this->m_tangent_indices, torch::cat({torch::cat({-k, k}, 1), torch::cat({k, -k}, 1)}).flatten()};
    }

    std::shared_ptr<BaseLoad> SpringRpRp::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<SpringRpRp>(new SpringRpRp(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;

        if (this->m_force_indices.defined())
        {
            copy->m_force_indices = this->m_force_indices.to(p_device);
            copy->m_reference = this->m_reference.to(p_device);
            copy->m_tangent_indices = this->m_tangent_indices.to(p_device);
        }
        return copy;
    }
} // namespace torchfea
